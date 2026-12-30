// test/node/meld.test.ts — format-2 (MELD) releases in the in-browser engine: which manifests
// are one, the reference windowing and document score (anagramd/meld_detector.py), and the
// input transform the release was trained on (argos canonicalise_v2.py).
import { describe, expect, it } from "vitest";
import { defaultRelease, isMeldRelease, validRelease } from "../../lib/detectorReleases";
import { checkMeldDetector, type MeldMeta } from "../../lib/detectorFormat";
import { canonicalise, unescapeHtml } from "../../lib/webengine/canonicalise";
import { meldScore } from "../../lib/webengine/meld";

const sha = "a".repeat(64);
const meld = {
  ...defaultRelease, repository: "owner/meld", release: "2026-12-24-0.6b-hnr2", revision: "b".repeat(40),
  files: [
    ["config.json", 428], ["backbone/config.json", 727], ["tokenizer/tokenizer.json", 7_031_645],
    ["onnx/backbone/model.onnx", 1_308_782], ["onnx/backbone/model.onnx.data", 2_384_171_008], ["onnx/meld_head.onnx", 1_075_383],
  ].map(([path, size_bytes]) => ({ path: path as string, size_bytes: size_bytes as number, sha256: sha })),
};
const meta: MeldMeta = {
  format: "anagram-detector/2", decoder: "meld_v2", architecture: "qwen3", classes: ["human", "ai_generated"], heads: ["meld_v2"],
  release_id: "2026-12-24-0.6b-hnr2", language: "en", release_date: "2026-12-24", size: "0.6b", window: 1024, stride: 512, min_words: 60,
};

describe("format-2 releases", () => {
  it("accepts the MELD file set, and only as a whole", () => {
    expect(validRelease(meld) && isMeldRelease(meld)).toBe(true);
    expect(validRelease(defaultRelease) && !isMeldRelease(defaultRelease)).toBe(true);
    expect(validRelease({ ...meld, files: meld.files.filter(f => f.path !== "onnx/backbone/model.onnx.data") })).toBe(false);
    expect(validRelease({ ...meld, files: [...meld.files, { path: "crf.json", size_bytes: 10, sha256: sha }] })).toBe(false);
    // A graph file is metadata-sized; only the external weights may be large.
    expect(validRelease({ ...meld, files: meld.files.map(f => f.path === "onnx/meld_head.onnx" ? { ...f, size_bytes: 2 ** 30 } : f) })).toBe(false);
  });

  it("requires format-2 metadata naming the release, with the reference's half-window stride", () => {
    expect(() => checkMeldDetector(meta, meta.release_id)).not.toThrow();
    expect(() => checkMeldDetector({ ...meta, format: "anagram-detector/1" } as unknown as MeldMeta, meta.release_id)).toThrow();
    expect(() => checkMeldDetector({ ...meta, stride: 1024 }, meta.release_id)).toThrow();
    expect(() => checkMeldDetector(meta, "2026-12-24-0.6b-other")).toThrow();
  });
});

describe("meldScore", () => {
  const tok = { encode: (text: string) => Array.from(text, (_, i) => i) };
  const calls: Array<[number, number]> = [];
  const run = (p: number) => async (seq: number[], chunk: number) => { calls.push([seq.length, chunk]); return p; };

  it("doubles each window and strides by half a window, as meld_detector._windows", async () => {
    calls.length = 0;
    await meldScore("x".repeat(10), tok, { window: 4, stride: 2 }, run(0.5));
    // Tokens 0-9: windows start at 0, 2, 4, 6 (6 + 4 reaches the end).
    expect(calls).toEqual([[8, 4], [8, 4], [8, 4], [8, 4]]);
    calls.length = 0;
    await meldScore("x".repeat(3), tok, { window: 4, stride: 2 }, run(0.5));
    expect(calls).toEqual([[6, 3]]);
  });

  it("averages window logits, not probabilities, and maps the result to human or AI-generated", async () => {
    const probs = [0.9, 0.2];
    let i = 0;
    const result = await meldScore("x".repeat(6), tok, { window: 4, stride: 2 }, async () => probs[i++]!);
    const logit = (p: number) => Math.log(p / (1 - p));
    const p = 1 / (1 + Math.exp(-(logit(0.9) + logit(0.2)) / 2));
    expect(result.score).toBeCloseTo(p, 12);
    expect(result.probs).toEqual([1 - p, 0, p]);
    expect(result.bucket).toBe(p >= 0.5 ? 2 : 0);
    expect((await meldScore("x".repeat(3), tok, { window: 4, stride: 2 }, run(0.2))).bucket).toBe(0);
  });

  it("abstains on text the transform leaves empty", async () => {
    const result = await meldScore("​<p></p>", tok, { window: 4, stride: 2 }, run(0.9));
    expect(result.insufficient).toBe(true);
  });
});

describe("canonicalise (canonicalise_v2.py)", () => {
  it("unescapes as CPython's html.unescape does", () => {
    expect(unescapeHtml("&amp; &notit; &#128; &#x110000; &copy2 &bogus;")).toBe("& ¬it; € � ©2 &bogus;");
  });

  it("keeps comparisons, strips tags and markdown, folds punctuation and whitespace", () => {
    expect(canonicalise("if a < b and c > d")).toBe("if a < b and c > d");
    expect(canonicalise("<div>one</div><br/>two")).toBe("one two");
    expect(canonicalise("# Title\n> **bold** and _it_ [link](http://x)\n- item")).toBe("Title bold and it link item");
    expect(canonicalise("“Quote” — dash … end")).toBe('"Quote", dash ... end');
  });

  it("treats only \\n as a line break for line anchors, as re.M does", () => {
    expect(canonicalise("a\r# not a heading")).toBe("a # not a heading");
    expect(canonicalise("a\n# heading")).toBe("a heading");
  });
});
