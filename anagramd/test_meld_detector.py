"""Parity test: anagramd/meld_detector.py vs the argos spike's Torch reference.

Builds a test release tree (format-2 layout), scores the three parity docs
(rows 3, 295, 856 of eval_raid_v4, canonicalised), and compares against the
recorded Torch reference scores.

Run: cd ~/projects/argos && publish/onnx-spike/.venv/bin/python \
       ~/projects/anagram-plugin-hf/anagramd/test_meld_detector.py
"""
import json
import math
import shutil
import sys
from pathlib import Path

ARGOS = Path("/home/pino/projects/argos")
CAND = ARGOS / "publish/release-candidate-06b"
BB32 = ARGOS / "publish/onnx-spike/backbone_fp32/model.onnx"
TREE = Path("/tmp/meld-test-release")

REFERENCE = {  # from publish/onnx-spike/parity_onnx_result.json (torch column)
    3: 0.092567905783,
    295: 0.038660082694,
    856: 0.997285246849,
}

META = {
    "format": "anagram-detector/2",
    "classes": ["human", "ai_generated"],
    "heads": ["mixed"],
    "decoder": "meld_v2",
    "language": "en",
    "window": 1024,
    "stride": 512,
    "min_words": 1,
}

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ARGOS / "publish/argos-v53-06b"))


def build_tree():
    if TREE.exists():
        shutil.rmtree(TREE)
    (TREE / "backbone").mkdir(parents=True)
    (TREE / "onnx/backbone").mkdir(parents=True)
    (TREE / "tokenizer").mkdir(parents=True)
    shutil.copy(CAND / "backbone/config.json", TREE / "backbone/config.json")
    shutil.copy(CAND / "onnx/meld_head.onnx", TREE / "onnx/meld_head.onnx")
    shutil.copy(CAND / "tokenizer/tokenizer.json", TREE / "tokenizer/tokenizer.json")
    shutil.copy(CAND / "human_quantiles.json", TREE / "human_quantiles.json")
    shutil.copy(BB32, TREE / "onnx/backbone/model.onnx")
    if BB32.with_name(BB32.name + ".data").exists():
        shutil.copy(BB32.with_name(BB32.name + ".data"), TREE / "onnx/backbone/model.onnx.data")
    (TREE / "config.json").write_text(json.dumps(META, indent=2))


def main():
    build_tree()
    import onnxruntime as ort
    from meld_detector import MeldDetectorSession
    from canonicalise_v2 import canonicalise

    cfg = json.loads((TREE / "backbone/config.json").read_text())
    sess = MeldDetectorSession(TREE, cfg, META, ort)

    rows = [json.loads(l) for l in open(ARGOS / "data/eval_raid_v4.jsonl")]
    texts = []
    for idx in sorted(REFERENCE):
        texts.append(canonicalise(rows[idx]["text"]))

    scores = sess.score_texts(texts, infer_bs=3)
    ok = True
    for idx, got in zip(sorted(REFERENCE), scores):
        want = REFERENCE[idx]
        delta = abs(got - want)
        status = "PASS" if delta < 1e-4 else "FAIL"
        ok &= delta < 1e-4
        print(f"row {idx}: meld_detector={got:.12f} torch_ref={want:.12f} "
              f"delta={delta:.3e} {status}")
    print("PARITY", "OK" if ok else "BROKEN")


if __name__ == "__main__":
    main()
