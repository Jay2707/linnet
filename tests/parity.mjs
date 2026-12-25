// Usage: node tests/parity.mjs model.bin "text"  ->  {"ids": [...], "logits": [...last position...]}
import { readFileSync } from "node:fs";
import { loadModel, newSession, forward } from "../docs/gpt.js";

const b = readFileSync(process.argv[2]);
const m = loadModel(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const ids = m.tokenizer.encode(process.argv[3]), s = newSession(m);
let logits;
for (const id of ids) logits = forward(m, s, id);
console.log(JSON.stringify({ ids, logits: Array.from(logits) }));
