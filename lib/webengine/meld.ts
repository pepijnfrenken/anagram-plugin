// lib/webengine/meld.ts — a format-2 (MELD) release in the browser: ARGOS Qwen3-0.6B as an
// ONNX graph with its FP32 weights in external data, and the MELD v2 head graph, scored as
// anagramd/meld_detector.py scores them (the Torch reference's "repeat2" windowing).
//
// Each window of up to `window` tokens is doubled (chunk + chunk) and run through the
// backbone; the head pools the second copy's positions, min(chunk, L-1)..L-1, into one
// machine probability. The passage's probability is the sigmoid of the mean window logit.
// Text is canonicalised first (./canonicalise.ts), as the model's training and evaluation
// text was. The release scores a whole passage: no token or sentence labels.
import type { ScoreResult } from "../contract";
import type { MeldMeta } from "../detectorFormat";
import { canonicalise } from "./canonicalise";
import { loadRuntime, wasmThreads, type Candidate, type OrtModule, type OrtSession, type RuntimeAssets, type SessionInfo } from "./session";
import type { Tokenizer } from "./tokenizer";

/** The name the backbone graph gives the file its weights lie in. */
const WEIGHTS_FILE = "model.onnx.data";

export class MeldSession {
  private constructor(private readonly ort: OrtModule, private backbone: OrtSession | null,
    private head: OrtSession | null, readonly info: SessionInfo) {}

  /** The backbone on `candidate`'s provider, reading its weights from `weights` as it builds;
   *  the head (1 MB) on the processor, where the backbone's output already is. */
  static async create(assets: RuntimeAssets, candidate: Candidate, graph: Uint8Array, weights: Blob,
                      headGraph: Uint8Array, signal: AbortSignal): Promise<MeldSession> {
    const ort = await loadRuntime(assets);
    ort.env.wasm.numThreads = wasmThreads();
    const began = performance.now();
    const options = { graphOptimizationLevel: "all", logSeverityLevel: 3, extra: { session: { disable_prepacking: "1" } } };
    const head = await ort.InferenceSession.create(headGraph, { ...options, executionProviders: ["wasm"] });
    let backbone: OrtSession | null = null;
    try {
      signal.throwIfAborted();
      backbone = await ort.InferenceSession.create(graph, {
        ...options, executionProviders: candidate.device === "gpu" ? [{ name: "webgpu" }] : ["wasm"],
        externalData: [{ path: WEIGHTS_FILE, data: weights }],
      });
      signal.throwIfAborted();
      if (!["input_ids", "attention_mask"].every(n => backbone!.inputNames.includes(n)) || !backbone.outputNames.includes("last_hidden_state") ||
          !["hidden_states", "pool_mask"].every(n => head.inputNames.includes(n)) || !head.outputNames.includes("p_machine"))
        throw new Error("Unexpected MELD graph inputs or outputs");
    } catch (error) {
      await backbone?.release().catch(() => {});
      await head.release().catch(() => {});
      throw error;
    }
    const session = new MeldSession(ort, backbone, head, { candidate, createMs: performance.now() - began, firstRunMs: 0 });
    // The first pass compiles the GPU shaders or warms the CPU kernels; a session that cannot run goes now.
    const warm = performance.now();
    try {
      if (!Number.isFinite(await session.window([0, 1, 2, 0, 1, 2], 3))) throw new Error("MELD warmup produced an invalid probability");
    } catch (error) { await session.release(); throw error; }
    session.info.firstRunMs = performance.now() - warm;
    return session;
  }

  get device(): "webgpu" | "wasm" { return this.info.candidate.device === "gpu" ? "webgpu" : "wasm"; }

  /** The engine's sequence-classification pass, which a MELD release does not have (Engine.score
   *  scores a MELD release with meldScore and never calls this). */
  async logits(): Promise<Float32Array> { throw new Error("A MELD release has no logits pass"); }

  /** One doubled window's machine probability: `seq` is chunk + chunk, `chunk` its first copy's length. */
  async window(seq: number[], chunk: number): Promise<number> {
    if (!this.backbone || !this.head) throw new Error("session released");
    const width = seq.length;
    const ids = new this.ort.Tensor("int64", BigInt64Array.from(seq, BigInt), [1, width]);
    const mask = new this.ort.Tensor("int64", new BigInt64Array(width).fill(1n), [1, width]);
    const pool = new this.ort.Tensor("float32", new Float32Array(width).fill(1, Math.min(chunk, width - 1)), [1, width]);
    const hidden = await this.backbone.run({ input_ids: ids, attention_mask: mask }).finally(() => { ids.dispose?.(); mask.dispose?.(); });
    try {
      const out = await this.head.run({ hidden_states: hidden.last_hidden_state!, pool_mask: pool });
      try { return Number((out.p_machine!.data as ArrayLike<number>)[0]); }
      finally { out.p_machine?.dispose?.(); }
    } finally {
      pool.dispose?.();
      for (const output of Object.values(hidden)) output.dispose?.();
    }
  }

  async release(): Promise<void> {
    const sessions = [this.backbone, this.head];
    this.backbone = this.head = null;
    for (const session of sessions) await session?.release();
  }
}

/** One passage's score: human (bucket 0) or AI-generated (bucket 2) by the document probability. */
export async function meldScore(raw: string, tok: Pick<Tokenizer, "encode">, meta: Pick<MeldMeta, "window" | "stride">,
                                run: (seq: number[], chunk: number) => Promise<number>): Promise<Omit<ScoreResult, "id">> {
  const ids = tok.encode(canonicalise(raw), false);
  if (!ids.length) return { bucket: 0, probs: [1 / 3, 1 / 3, 1 / 3], score: 0, tokens: 0, truncated: false, insufficient: true };
  let logits = 0, windows = 0;
  for (let start = 0; ; start += meta.stride) {
    const chunk = ids.slice(start, start + meta.window);
    const p = await run([...chunk, ...chunk], chunk.length);
    if (!Number.isFinite(p)) throw new Error("Detector produced an invalid probability");
    const clamped = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
    logits += Math.log(clamped / (1 - clamped));
    windows++;
    if (start + meta.window >= ids.length) break;
  }
  const p = 1 / (1 + Math.exp(-logits / windows));
  return { bucket: p >= 0.5 ? 2 : 0, probs: [1 - p, 0, p], score: p, tokens: ids.length, truncated: false };
}
