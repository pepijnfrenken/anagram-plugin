"""Parity test: anagramd/meld_detector.py vs the argos spike's Torch reference.

Scores three eval_raid_v4 rows (3, 295, 856), canonicalised, with a published
format-2 release tree and compares them against the recorded Torch scores.

Run (paths from the environment):
  hf download PinoCookie/argos-v53-06b-meld --revision 2026-12-24-0.6b-hnr2 --local-dir meld
  MELD_RELEASE=$PWD/meld MELD_ARGOS=~/projects/argos \
    uv run --project anagramd python anagramd/test_meld_detector.py
MELD_ARGOS is an argos checkout: data/eval_raid_v4.jsonl and scripts/canonicalise_v2.py.
"""
import json
import os
import sys
from pathlib import Path

RELEASE = Path(os.environ["MELD_RELEASE"])
ARGOS = Path(os.environ["MELD_ARGOS"])

REFERENCE = {  # from publish/onnx-spike/parity_onnx_result.json (torch column)
    3: 0.092567905783,
    295: 0.038660082694,
    856: 0.997285246849,
}

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ARGOS / "scripts"))


def main():
    import onnxruntime as ort
    from meld_detector import MeldDetectorSession
    from canonicalise_v2 import canonicalise

    meta = json.loads((RELEASE / "config.json").read_text())
    cfg = json.loads((RELEASE / "backbone/config.json").read_text())
    sess = MeldDetectorSession(RELEASE, cfg, meta, ort)

    rows = [json.loads(line) for line in open(ARGOS / "data/eval_raid_v4.jsonl")]
    texts = [canonicalise(rows[idx]["text"]) for idx in sorted(REFERENCE)]

    scores = sess.score_texts(texts, infer_bs=3)
    ok = True
    for idx, got in zip(sorted(REFERENCE), scores):
        want = REFERENCE[idx]
        delta = abs(got - want)
        ok &= delta < 1e-4
        print(f"row {idx}: meld_detector={got:.12f} torch_ref={want:.12f} "
              f"delta={delta:.3e} {'PASS' if delta < 1e-4 else 'FAIL'}")
    print("PARITY", "OK" if ok else "BROKEN")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
