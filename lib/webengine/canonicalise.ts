// lib/webengine/canonicalise.ts — the MELD release's input transform: argos
// scripts/canonicalise_v2.py `canonicalise(text)` with its defaults (strip HTML, strip
// markdown, no NFKC), the one function the model's training, mining and evaluation text all
// went through. Scores are only comparable to the release's reference on text transformed
// the same way, so every pattern below keeps Python `re`'s meaning:
//   - `\s` is str.isspace(): Unicode White_Space plus U+001C–U+001F (JavaScript's `\s` adds
//     U+FEFF and drops U+001C–U+001F and U+0085);
//   - `.` is any character but "\n";
//   - re.M's `^` and `$` see only "\n" as a line break (JavaScript's `m` also breaks on
//     "\r", U+2028 and U+2029), written here as lookarounds;
//   - html.unescape is CPython's, with its HTML5 entity table (htmlEntities.json, dumped from
//     html.entities.html5 and html._invalid_charrefs / _invalid_codepoints).
import entities from "./htmlEntities.json";

const S = String.raw`[\p{White_Space}\u001c-\u001f]`;
const NS = String.raw`[^\p{White_Space}\u001c-\u001f]`;
/** re.M `^`: the start of the text or just after "\n". */
const BOL = String.raw`(?<![^\n])`;
/** re.M `$`: the end of the text or just before "\n". */
const EOL = String.raw`(?![^\n])`;
const re = (source: string, flags = "") => new RegExp(source, "gu" + flags);

const TAG = re(String.raw`<\/?[a-zA-Z][a-zA-Z0-9]{0,14}(${S}[^<>]{0,300})?\/?>`);
const BLOCK = re(String.raw`<\/?(p|br|div|li|ul|ol|h[1-6]|blockquote|pre|code|table|tr|td|th)(?![\p{L}\p{N}_])[^<>]{0,300}>`, "i");
const MD_FENCE = re("```[a-zA-Z0-9_+-]*\\n([^]{1,5000}?)```");
const MD_STRONG = re(String.raw`(\*\*|__)(?=${NS})([^\n]+?)(?<=${NS})\1`);
const MD_ITALIC = re(String.raw`(?<![A-Za-z0-9_\\])([*_])(?=${NS})([^*\n_]+?)(?<=${NS})\1(?![A-Za-z0-9_])`);
const MD_HEAD = re(String.raw`${BOL}${S}{0,3}#{1,6}${S}+`);
const MD_QUOTE = re(String.raw`${BOL}${S}{0,3}>${S}?`);
const MD_HR = re(String.raw`${BOL}${S}{0,3}(?:[\-*_]${S}*){3,}${EOL}`);
const MD_BULLET = re(String.raw`${BOL}${S}{0,3}[\-*+]${S}+`);
const MD_LINK = re(String.raw`\[([^\]]{1,200})\]\([^)]{1,300}\)`);
const MD_CODE = re("`{1,3}([^`]{1,5000})`{1,3}");
const INVISIBLE = re(String.raw`[​‌‍⁠﻿­]`);
const FOLD: Record<string, string> = {
  "‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"',
  "„": '"', "‟": '"', "′": "'", "″": '"', "«": '"', "»": '"',
  "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
  "−": "-", "…": "...", " ": " ",
};
const FOLDED = re(`[${Object.keys(FOLD).join("")}]`);
const COMMA_HYPHEN = re(String.raw`,${S}*-${S}*`);
const SPACED_HYPHEN = re(String.raw`${S}+-${S}+`);
const DOUBLE_COMMA = re(String.raw`,${S}*,`);
const WS = re(`${S}+`);
const EDGES = new RegExp(`^${S}+|${S}+$`, "gu");

const CHARREF = /&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)/gu;
const named = new Map(Object.entries(entities.named));
const invalidCharrefs = new Map(Object.entries(entities.invalidCharrefs).map(([k, v]) => [Number(k), v]));
const invalidCodepoints = new Set(entities.invalidCodepoints);

/** CPython's html.unescape. */
export function unescapeHtml(text: string): string {
  if (!text.includes("&")) return text;
  return text.replace(CHARREF, (whole, ref: string) => {
    if (ref[0] === "#") {
      const hex = ref[1] === "x" || ref[1] === "X";
      const num = parseInt(ref.slice(hex ? 2 : 1).replace(/;$/, ""), hex ? 16 : 10);
      const replaced = invalidCharrefs.get(num);
      if (replaced !== undefined) return replaced;
      if ((num >= 0xd800 && num <= 0xdfff) || num > 0x10ffff) return "�";
      if (invalidCodepoints.has(num)) return "";
      return String.fromCodePoint(num);
    }
    const value = named.get(ref);
    if (value !== undefined) return value;
    // The longest prefix that names an entity, as the HTML5 standard reads one without ";".
    const chars = Array.from(ref);
    for (let x = chars.length - 1; x > 1; x--) {
      const prefix = chars.slice(0, x).join("");
      const found = named.get(prefix);
      if (found !== undefined) return found + chars.slice(x).join("");
    }
    return whole;
  });
}

/** canonicalise_v2.canonicalise(text) with its defaults. */
export function canonicalise(text: string): string {
  let t = text.replace(INVISIBLE, "");
  t = unescapeHtml(t).replace(INVISIBLE, "");
  t = t.replace(BLOCK, " ").replace(TAG, "");
  t = unescapeHtml(t).replace(INVISIBLE, "");
  t = t.replace(MD_FENCE, " $1 ")
    .replace(MD_CODE, "$1")
    .replace(MD_LINK, "$1")
    .replace(MD_STRONG, "$2")
    .replace(MD_ITALIC, "$2")
    .replace(MD_HR, " ")
    .replace(MD_QUOTE, "")
    .replace(MD_HEAD, "")
    .replace(MD_BULLET, "");
  t = t.replace(FOLDED, (c) => FOLD[c]!);
  t = t.replace(COMMA_HYPHEN, ", ").replace(SPACED_HYPHEN, ", ").replace(DOUBLE_COMMA, ",");
  return t.replace(WS, " ").replace(EDGES, "");
}
