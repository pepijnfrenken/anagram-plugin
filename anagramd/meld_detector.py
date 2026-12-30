"""Native ONNX host for anagram-detector/2 (ARGOS Qwen3 + MELD v2 binary head).

Format 2 (MELD releases) is a versioned branch of the detector-release format:
unlike the legacy six-file CRF layout it carries

    config.json                  release metadata (format anagram-detector/2,
                                 classes human,ai_generated, heads [meld_v2],
                                 decoder meld_v2, window, stride)
    backbone/config.json         vanilla Qwen3 config (model_type qwen3)
    onnx/backbone/model.onnx     merged fp32 backbone (weights in model.onnx.data),
                                 inputs input_ids:int64[B,W], attention_mask:int64[B,W],
                                 output last_hidden_state:fp32[B,W,1024]
    onnx/meld_head.onnx          MELD v2 head, inputs
                                 hidden_states:fp32[B,W,1024], pool_mask:fp32[B,W],
                                 output p_machine:fp32[B] (per-WINDOW machine prob)
    tokenizer/tokenizer.json     byte-level BPE, no special tokens added
    human_quantiles.json         optional provenance quantiles (not thresholds)

Document score = sigmoid(mean of window logits), windowing identical to the
Torch reference (repeat2): win_len = window, stride = window/2, each chunk is
doubled (chunk + chunk) and truncated to 2*window before the backbone pass.
pool_mask marks the REAL tokens of the first copy only:
positions min(chunk_len, L-1) .. L-1 where L is the doubled length.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

QWEN3_06B = {
    "model_type": "qwen3",
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "rope_theta": 1e6,
    "tie_word_embeddings": True,
}


def check_meld_config(cfg: dict, meta: dict) -> None:
    """Vanilla Qwen3-0.6B backbone validation for format-2 releases."""
    for key, want in QWEN3_06B.items():
        got = cfg.get(key)
        if isinstance(want, float):
            ok = isinstance(got, (int, float)) and math.isclose(float(got), want)
        else:
            ok = got == want
        if not ok:
            raise ValueError(f"Unsupported detector configuration: {key}={got!r}")
    if (meta.get("format") != "anagram-detector/2" or meta.get("decoder") != "meld_v2"
            or meta.get("classes") != ["human", "ai_generated"]):
        raise ValueError("Unsupported detector release")
    window, stride = meta.get("window"), meta.get("stride")
    if not (isinstance(window, int) and isinstance(stride, int)
            and 1 <= stride <= window <= 2048):
        raise ValueError("Unsupported detector release: bad window/stride")


class MeldDetectorSession:
    """ONNX Runtime scoring session for a format-2 MELD release."""

    def __init__(self, root: Path, cfg: dict, meta: dict, ort):
        check_meld_config(cfg, meta)
        root = Path(root)
        self.meta = meta
        self.window = int(meta["window"])
        self.maxlen = 2 * self.window
        self.stride = max(1, self.window // 2)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 6
        so.inter_op_num_threads = 1
        self.backbone = ort.InferenceSession(
            str(root / "onnx/backbone/model.onnx"), sess_options=so,
            providers=["CPUExecutionProvider"])
        self.head = ort.InferenceSession(
            str(root / "onnx/meld_head.onnx"), sess_options=so,
            providers=["CPUExecutionProvider"])
        names = {i.name for i in self.backbone.get_inputs()}
        if names != {"input_ids", "attention_mask"}:
            raise ValueError(f"Unexpected backbone inputs {sorted(names)}")
        if {i.name for i in self.head.get_inputs()} != {"hidden_states", "pool_mask"}:
            raise ValueError("Unexpected MELD head inputs")
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(root / "tokenizer/tokenizer.json"))

    # -- windowing (mirrors argos inference.score_texts, attn_mode="repeat2") --

    def _windows(self, text: str):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        nt = len(ids)
        if nt == 0:
            return [], 0
        wins = []
        win_len, stride, maxlen = self.window, self.stride, self.maxlen
        if nt <= win_len:
            # repeat2 doubles even short docs: pool then covers the 2nd copy
            wins.append(((ids + ids)[:maxlen], nt))
        else:
            st = 0
            while True:
                chunk = ids[st:st + win_len]
                seq = (chunk + chunk)[:maxlen]
                wins.append((seq, len(chunk)))
                if st + win_len >= nt:
                    break
                st += stride
        return wins, nt

    def _run_batch(self, batch):
        """batch: list of (seq, chunk_len). Returns per-window p_machine."""
        width = max(len(seq) for seq, _ in batch)
        B = len(batch)
        ids = np.zeros((B, width), dtype=np.int64)
        att = np.zeros((B, width), dtype=np.int64)
        pool = np.zeros((B, width), dtype=np.float32)
        for j, (seq, clen) in enumerate(batch):
            L = len(seq)
            ids[j, :L] = seq
            att[j, :L] = 1
            if clen:
                pool[j, min(clen, L - 1):L] = 1.0
        h = self.backbone.run(["last_hidden_state"],
                              {"input_ids": ids, "attention_mask": att})[0]
        p = self.head.run(["p_machine"],
                          {"hidden_states": h, "pool_mask": pool})[0]
        return np.asarray(p, dtype=np.float64).reshape(B)

    # -- public scoring --

    def score_texts(self, texts, infer_bs: int = 4):
        """Returns one machine-probability in [0,1] per text (doc level)."""
        per_doc = []
        for text in texts:
            wins, _nt = self._windows(text)
            per_doc.append(wins)
        flat = [(seq, clen, di, wi)
                for di, wins in enumerate(per_doc)
                for wi, (seq, clen) in enumerate(wins)]
        # sort by padded length for batching efficiency, keep original order
        order = sorted(range(len(flat)), key=lambda i: len(flat[i][0]))
        p_flat = [None] * len(flat)
        for i in range(0, len(order), infer_bs):
            sel = order[i:i + infer_bs]
            batch = [flat[j][:2] for j in sel]
            probs = self._run_batch(batch)
            for j, p in zip(sel, probs):
                p_flat[j] = p
        out = []
        cursor = 0
        for wins in per_doc:
            if not wins:
                out.append(None)  # empty doc: abstain
                continue
            logits = []
            for p in p_flat[cursor:cursor + len(wins)]:
                pc = min(max(float(p), 1e-12), 1 - 1e-12)
                logits.append(math.log(pc / (1 - pc)))
            cursor += len(wins)
            z = sum(logits) / len(logits)
            out.append(1 / (1 + math.exp(-z)))
        return out
