"""Pack a checkpoint + tokenizer into one fp16 file the browser engine (docs/gpt.js) can run.

Layout: [uint32 header_len][header JSON, space-padded to 4 bytes][fp16 tensors, row-major]
python export.py runs/stories docs/model.bin
"""
import json
import os
import struct
import sys

import numpy as np
import torch

from tokenizer import Tokenizer


def export(run_dir, out_path):
    ckpt = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location="cpu")
    tok = Tokenizer.load(os.path.join(run_dir, "tokenizer.json"))
    tensors, meta, offset = [], [], 0
    for name, t in ckpt["model"].items():
        if name == "head.weight":  # tied to tok.weight
            continue
        a = t.float().numpy().astype(np.float16)
        meta.append(dict(name=name, shape=list(a.shape), offset=offset))
        tensors.append(a)
        offset += a.size
    header = json.dumps(dict(config=ckpt["config"], merges=list(tok.merges), tensors=meta,
                             step=ckpt["step"], val_loss=ckpt["val_loss"])).encode()
    header += b" " * (-(len(header) + 4) % 4)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", len(header)) + header)
        for a in tensors:
            f.write(a.tobytes())
    print(f"wrote {out_path}: {os.path.getsize(out_path) / 1e6:.1f} MB, {offset / 1e6:.2f}M params")


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "docs/model.bin")
