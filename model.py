"""A modern decoder-only transformer (Llama/Qwen-style) in ~150 lines of PyTorch.

RoPE positions, RMSNorm, SwiGLU MLP, grouped-query attention, QK-norm, tied embeddings, KV cache.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 2  # < n_head => grouped-query attention (smaller KV cache)
    n_embd: int = 192
    dropout: float = 0.0
    rope_theta: float = 10000.0

    @property
    def mlp_hidden(self):  # SwiGLU keeps params ~= a 4x GELU MLP; rounded for matmul-friendly shapes
        return (8 * self.n_embd // 3 + 31) // 32 * 32


def rope(x, cos, sin):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.nh, self.nkv, self.hd = c.n_head, c.n_kv_head, c.n_embd // c.n_head
        self.q = nn.Linear(c.n_embd, self.nh * self.hd, bias=False)
        self.kv = nn.Linear(c.n_embd, 2 * self.nkv * self.hd, bias=False)
        self.o = nn.Linear(self.nh * self.hd, c.n_embd, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)  # QK-norm: stops logit blow-up
        self.dropout = c.dropout

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.q_norm(self.q(x).view(B, T, self.nh, self.hd)).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.nkv, self.hd).unbind(2)
        k, v = self.k_norm(k).transpose(1, 2), v.transpose(1, 2)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if cache is not None:
            if cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        assert T == 1 or k.size(2) == T, "multi-token input only supported on an empty cache"
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=T > 1, enable_gqa=self.nkv != self.nh,
            dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_up = nn.Linear(c.n_embd, 2 * c.mlp_hidden, bias=False)
        self.down = nn.Linear(c.mlp_hidden, c.n_embd, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.attn = nn.RMSNorm(c.n_embd), Attention(c)
        self.norm2, self.mlp = nn.RMSNorm(c.n_embd), MLP(c)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.drop(self.attn(self.norm1(x), cos, sin, cache))
        return x + self.drop(self.mlp(self.norm2(x)))


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.tok = nn.Embedding(c.vocab_size, c.n_embd)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = nn.RMSNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        hd = c.n_embd // c.n_head
        freqs = torch.outer(torch.arange(c.block_size), c.rope_theta ** (-torch.arange(0, hd, 2) / hd))
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:  # GPT-2 init: residual-branch outputs scaled down by depth
                std = 0.02 / math.sqrt(2 * c.n_layer) if name.endswith(("o.weight", "down.weight")) else 0.02
                nn.init.normal_(p, std=std)

    def forward(self, idx, targets=None, cache=None, pos=0):
        T = idx.size(1)
        x = self.tok(idx)
        cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, None if cache is None else cache[i])
        logits = self.head(self.norm(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None, top_p=0.95, stop=None):
        """Yields one token tensor (B, 1) at a time; prefill once, then decode with the KV cache."""
        idx = idx[:, -self.config.block_size:]
        cache = [{} for _ in self.blocks]
        logits, _ = self(idx, cache=cache)
        for pos in range(idx.size(1), min(idx.size(1) + max_new_tokens, self.config.block_size + 1)):
            nxt = sample(logits[:, -1].float(), temperature, top_k, top_p)
            yield nxt
            if (stop is not None and (nxt == stop).all()) or pos == self.config.block_size:
                return
            logits, _ = self(nxt, cache=cache, pos=pos)


def sample(logits, temperature=1.0, top_k=None, top_p=1.0):
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        logits[logits < torch.topk(logits, min(top_k, logits.size(-1))).values[..., -1:]] = -float("inf")
    if top_p < 1.0:  # nucleus: keep the smallest set of tokens whose probability mass >= top_p
        srt, order = logits.sort(-1, descending=True)
        probs = srt.softmax(-1)
        srt[probs.cumsum(-1) - probs > top_p] = -float("inf")
        logits = torch.full_like(logits, -float("inf")).scatter(-1, order, srt)
    return torch.multinomial(logits.softmax(-1), 1)
