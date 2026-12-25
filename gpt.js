// Dependency-free GPT inference in plain JavaScript: mirrors model.py line for line.
// Runs in the browser and in Node (tests/parity.mjs checks it against PyTorch).

const EOT = "<|endoftext|>";
const PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const EPS = 1.1920929e-7; // torch.finfo(float32).eps, nn.RMSNorm's default

const F16 = new Float32Array(65536);
for (let h = 0; h < 65536; h++) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  F16[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
}

export function loadModel(buf) {
  const n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const raw = new Uint16Array(buf, 4 + n);
  const w = {};
  for (const t of head.tensors) {
    const size = t.shape.reduce((a, b) => a * b, 1), out = new Float32Array(size);
    for (let i = 0; i < size; i++) out[i] = F16[raw[t.offset + i]];
    w[t.name] = out;
  }
  return { cfg: head.config, w, tokenizer: new Tokenizer(head.merges), step: head.step, valLoss: head.val_loss };
}

export class Tokenizer {
  constructor(merges) {
    this.ranks = new Map();
    this.vocab = Array.from({ length: 256 }, (_, i) => Uint8Array.of(i));
    merges.forEach(([a, b], i) => {
      this.ranks.set(a * 65536 + b, i);
      const v = new Uint8Array(this.vocab[a].length + this.vocab[b].length);
      v.set(this.vocab[a]);
      v.set(this.vocab[b], this.vocab[a].length);
      this.vocab.push(v);
    });
    this.eot = this.vocab.length;
    this.cache = new Map();
  }
  encodeWord(w) {
    let ids = this.cache.get(w);
    if (ids) return ids;
    ids = [...new TextEncoder().encode(w)];
    while (ids.length > 1) { // apply the earliest-learned merge first, like training did
      let best = -1, rank = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.ranks.get(ids[i] * 65536 + ids[i + 1]);
        if (r !== undefined && r < rank) { rank = r; best = i; }
      }
      if (best < 0) break;
      const a = ids[best], b = ids[best + 1], out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(256 + rank); i++; }
        else out.push(ids[i]);
      }
      ids = out;
    }
    this.cache.set(w, ids);
    return ids;
  }
  encode(text) {
    return text.split(EOT).flatMap((part, i) =>
      [...(i ? [this.eot] : []), ...(part.match(PAT) || []).flatMap(w => this.encodeWord(w))]);
  }
  bytes(id) { return id < this.eot ? this.vocab[id] : new TextEncoder().encode(EOT); }
  decode(ids) {
    const parts = ids.map(i => this.bytes(i)), out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return new TextDecoder().decode(out);
  }
}

function matvec(W, x, rows, out = new Float32Array(rows)) {
  const n = x.length;
  for (let r = 0, o = 0; r < rows; r++, o += n) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, j = 0;
    for (; j + 3 < n; j += 4) {
      s0 += W[o + j] * x[j]; s1 += W[o + j + 1] * x[j + 1];
      s2 += W[o + j + 2] * x[j + 2]; s3 += W[o + j + 3] * x[j + 3];
    }
    for (; j < n; j++) s0 += W[o + j] * x[j];
    out[r] = s0 + s1 + s2 + s3;
  }
  return out;
}

function rmsnorm(x, g, out = new Float32Array(x.length)) {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const k = 1 / Math.sqrt(ss / x.length + EPS);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * k * g[i];
  return out;
}

function rope(v, pos, theta) { // in place, "rotate half" layout
  const d = v.length / 2;
  for (let i = 0; i < d; i++) {
    const a = pos * theta ** (-(2 * i) / (2 * d)), c = Math.cos(a), s = Math.sin(a), x1 = v[i], x2 = v[i + d];
    v[i] = x1 * c - x2 * s;
    v[i + d] = x1 * s + x2 * c;
  }
}

export function newSession(m) {
  const { n_layer: L, n_embd: C, n_head: H, n_kv_head: KV, block_size: T } = m.cfg, kvd = KV * (C / H);
  return { pos: 0, hid: [], // hid[0] = embedding, hid[l + 1] = residual stream after block l (newest token)
           att: Array.from({ length: L }, () => []), // att[l][pos]: head-averaged attention row
           k: Array.from({ length: L }, () => new Float32Array(T * kvd)),
           v: Array.from({ length: L }, () => new Float32Array(T * kvd)) };
}

// One decoding step: feeds token at position s.pos, returns next-token logits.
export function forward(m, s, token) {
  const { n_layer: L, n_embd: C, n_head: H, n_kv_head: KV, rope_theta } = m.cfg;
  const hd = C / H, kvd = KV * hd, w = m.w, pos = s.pos;
  if (pos >= m.cfg.block_size) throw new Error("context window full");
  const x = w["tok.weight"].slice(token * C, (token + 1) * C);
  const att = new Float32Array(pos + 1), y = new Float32Array(C);
  s.hid[0] = x.slice();
  for (let l = 0; l < L; l++) {
    const p = `blocks.${l}.`;
    const h = rmsnorm(x, w[p + "norm1.weight"]);
    const q = matvec(w[p + "attn.q.weight"], h, C), kv = matvec(w[p + "attn.kv.weight"], h, 2 * kvd);
    for (let i = 0; i < H; i++) {
      const qi = q.subarray(i * hd, (i + 1) * hd);
      rmsnorm(qi, w[p + "attn.q_norm.weight"], qi);
      rope(qi, pos, rope_theta);
    }
    const K = s.k[l], Vc = s.v[l];
    for (let g = 0; g < KV; g++) {
      const kg = kv.subarray(g * hd, (g + 1) * hd);
      rmsnorm(kg, w[p + "attn.k_norm.weight"], kg);
      rope(kg, pos, rope_theta);
    }
    K.set(kv.subarray(0, kvd), pos * kvd);
    Vc.set(kv.subarray(kvd), pos * kvd);
    const row = s.att[l][pos] = new Float32Array(pos + 1);
    for (let i = 0; i < H; i++) { // grouped-query attention: query head i reads KV head i / (H/KV)
      const g = Math.floor(i / (H / KV)), qo = i * hd;
      let mx = -Infinity;
      for (let t = 0; t <= pos; t++) {
        let d = 0;
        for (let j = 0; j < hd; j++) d += q[qo + j] * K[t * kvd + g * hd + j];
        att[t] = d / Math.sqrt(hd);
        if (att[t] > mx) mx = att[t];
      }
      let sum = 0;
      for (let t = 0; t <= pos; t++) sum += att[t] = Math.exp(att[t] - mx);
      y.fill(0, qo, qo + hd);
      for (let t = 0; t <= pos; t++) {
        const a = att[t] / sum;
        row[t] += a / H;
        for (let j = 0; j < hd; j++) y[qo + j] += a * Vc[t * kvd + g * hd + j];
      }
    }
    const o = matvec(w[p + "attn.o.weight"], y, C);
    for (let i = 0; i < C; i++) x[i] += o[i];
    const h2 = rmsnorm(x, w[p + "norm2.weight"]), Hm = w[p + "mlp.down.weight"].length / C;
    const gu = matvec(w[p + "mlp.gate_up.weight"], h2, 2 * Hm), act = new Float32Array(Hm);
    for (let i = 0; i < Hm; i++) act[i] = gu[i] / (1 + Math.exp(-gu[i])) * gu[Hm + i]; // SiLU(gate) * up
    const dn = matvec(w[p + "mlp.down.weight"], act, C);
    for (let i = 0; i < C; i++) x[i] += dn[i];
    s.hid[l + 1] = x.slice();
  }
  s.pos++;
  return lens(m, x);
}

// Final norm + tied unembedding. Applied to an intermediate layer's residual stream it is the "logit lens"
// (nostalgebraist, 2020): what the model would predict if it stopped at that layer.
export function lens(m, x) {
  return matvec(m.w["tok.weight"], rmsnorm(x, m.w["norm.weight"]), m.cfg.vocab_size);
}

// How expected token `id` was under `logits`: rank among all tokens (0 = top guess), probability,
// entropy of the distribution in bits, and the 8 likeliest tokens. GLTR-style colouring uses the rank.
export function score(logits, id) { // rank (0 = top), p, ent (bits), top 8 [[id,p]]
  const n = logits.length, top = []; // top: indices of the 8 largest logits, kept sorted (no full sort of the vocabulary)
  let mx = -Infinity, z = 0, rank = 0, ent = 0;
  for (let t = 0; t < n; t++) if (logits[t] > mx) mx = logits[t];
  for (let t = 0; t < n; t++) z += Math.exp(logits[t] - mx);
  for (let t = 0; t < n; t++) {
    const p = Math.exp(logits[t] - mx) / z;
    if (p > 0) ent -= p * Math.log2(p);
    if (logits[t] > logits[id]) rank++;
    if (top.length < 8 || logits[t] > logits[top[7]]) {
      let k = Math.min(top.length, 7);
      top[k] = t;
      while (k > 0 && logits[top[k - 1]] < logits[t]) { top[k] = top[k - 1]; top[--k] = t; }
    }
  }
  return { rank, p: Math.exp(logits[id] - mx) / z, ent, top: top.map(t => [t, Math.exp(logits[t] - mx) / z]) };
}

export class Trace {
  constructor(m) { this.m = m; this.s = newSession(m); this.ids = []; this.out = []; this.hid = []; this.sc = []; }
  truncate(n) {
    this.s.pos = n;
    for (const a of [this.ids, this.out, this.hid, this.sc, ...this.s.att]) a.length = n;
  }
  push(id) { // feed one token; returns the next-token logits
    const i = this.s.pos;
    this.sc[i] = i ? score(this.out[i - 1], id) : null;
    this.out[i] = forward(this.m, this.s, id);
    this.ids[i] = id;
    this.hid[i] = this.s.hid.slice();
    return this.out[i];
  }
  feed(ids) { // make the trace hold exactly `ids`, reusing the longest shared prefix
    let c = 0;
    while (c < this.ids.length && c < ids.length && this.ids[c] === ids[c]) c++;
    this.truncate(c);
    for (let i = c; i < ids.length; i++) this.push(ids[i]);
    return this.out[ids.length - 1];
  }
}

// Temperature + top-k + nucleus sampling. Returns the token id and the top of the final distribution.
export function sample(logits, { temperature = 0.8, topK = 0, topP = 0.95, rand = Math.random } = {}) {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
  // Only tokens within e^-30 of the best can matter (their total weight is < 1e-9), so sort just those, not the whole vocabulary.
  const idx = [], floor = mx - 30 * Math.max(temperature, 1e-6);
  for (let i = 0; i < logits.length; i++) if (logits[i] >= floor) idx.push(i);
  idx.sort((a, b) => logits[b] - logits[a]);
  const n = idx.length;
  if (temperature === 0) return { id: idx[0], top: [[idx[0], 1]] };
  let keep = topK > 0 ? Math.min(topK, n) : n;
  const p = new Float64Array(keep);
  let sum = 0;
  for (let i = 0; i < keep; i++) sum += p[i] = Math.exp((logits[idx[i]] - mx) / temperature);
  let cum = 0;
  for (let i = 0; i < keep; i++) {
    if (cum / sum > topP) { keep = i; break; }
    cum += p[i];
  }
  let r = rand() * cum, id = idx[keep - 1];
  for (let i = 0; i < keep; i++) if ((r -= p[i]) <= 0) { id = idx[i]; break; }
  return { id, top: Array.from({ length: Math.min(keep, 8) }, (_, i) => [idx[i], p[i] / cum]) };
}
