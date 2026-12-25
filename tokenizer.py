"""Byte-level BPE tokenizer, trained from scratch (no tiktoken / HF tokenizers)."""
import json
from collections import Counter, defaultdict

import regex as re

# GPT-2 pre-tokenization pattern. Chosen over GPT-4's because JS regex has no possessive
# quantifiers, and the browser demo must split text identically.
PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
EOT = "<|endoftext|>"


def merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges=()):
        self.merges = {tuple(p): 256 + i for i, p in enumerate(merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.eot = len(self.vocab)  # special token id, always last
        self.cache = {}

    @property
    def vocab_size(self):
        return self.eot + 1

    @classmethod
    def train(cls, text, vocab_size, verbose=False):
        words = Counter(w for part in text.split(EOT) for w in PAT.findall(part))
        seqs = [list(w.encode()) for w in words]
        counts = list(words.values())
        # Incremental pair counts: each merge only touches the words that contain the pair.
        pairs, where = Counter(), defaultdict(set)
        for i, s in enumerate(seqs):
            for p in zip(s, s[1:]):
                pairs[p] += counts[i]
                where[p].add(i)
        merges = []
        for new in range(256, vocab_size - 1):  # -1 reserves the EOT id
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            merges.append(best)
            for i in where.pop(best):
                s, c = seqs[i], counts[i]
                for p in zip(s, s[1:]):
                    pairs[p] -= c
                    if pairs[p] <= 0:
                        del pairs[p]
                s = seqs[i] = merge(s, best, new)
                for p in zip(s, s[1:]):
                    pairs[p] += c
                    where[p].add(i)
            if verbose and new % 500 == 0:
                print(f"merge {new}: {bytes(cls(merges).vocab[new])!r}")
        return cls(merges)

    def _encode_word(self, w):
        ids = self.cache.get(w)
        if ids is None:
            ids = list(w.encode())
            while len(ids) > 1:  # apply the earliest-learned merge first, like training did
                pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, 1 << 30))
                if pair not in self.merges:
                    break
                ids = merge(ids, pair, self.merges[pair])
            self.cache[w] = ids
        return ids

    def encode(self, text):
        out = []
        for i, part in enumerate(text.split(EOT)):
            if i:
                out.append(self.eot)
            for w in PAT.findall(part):
                out.extend(self._encode_word(w))
        return out

    def decode(self, ids):
        return b"".join(self.vocab[i] if i < self.eot else EOT.encode() for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": list(self.merges)}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["merges"])
