// Usage: node tests/parity.mjs model.bin "text"  ->  {"ids": [...], "logits": [...last position...]}
import { readFileSync } from "node:fs";
import { loadModel, newSession, forward, score, Trace } from "../docs/gpt.js";

const b = readFileSync(process.argv[2]);
const m = loadModel(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const ids = m.tokenizer.encode(process.argv[3]), s = newSession(m);
let logits;
for (const id of ids) logits = forward(m, s, id);
const best = logits.indexOf(Math.max(...logits));
const t = new Trace(m); // branch away at the last token first, so feed() has to rewind and reuse the cache
t.feed(ids.slice(0, -1).concat(ids[0] === ids.at(-1) ? ids[0] + 1 : ids[0]));
const tl = t.feed(ids), trace_diff = Math.max(...tl.map((v, i) => Math.abs(v - logits[i])));
console.log(JSON.stringify({ ids, logits: Array.from(logits), best, score: score(logits, best), trace_diff }));
