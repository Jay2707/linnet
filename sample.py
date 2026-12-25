"""Stream text from a trained checkpoint.

python sample.py runs/stories --prompt "Once upon a time" --n 3
"""
import argparse
import os

import torch

from model import GPT, Config
from tokenizer import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--prompt", default="Once upon a time")
p.add_argument("--n", type=int, default=1)
p.add_argument("--max_new_tokens", type=int, default=250)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top_k", type=int, default=0)
p.add_argument("--top_p", type=float, default=0.95)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
ckpt = torch.load(os.path.join(args.run_dir, "ckpt.pt"), map_location="cpu")
model = GPT(Config(**ckpt["config"])).eval()
model.load_state_dict(ckpt["model"])
tok = Tokenizer.load(os.path.join(args.run_dir, "tokenizer.json"))
print(f"step {ckpt['step']}, val loss {ckpt['val_loss']:.3f}\n")
for _ in range(args.n):
    ids = []
    print(args.prompt, end="", flush=True)
    for t in model.generate(torch.tensor([tok.encode(args.prompt)]), args.max_new_tokens, args.temperature,
                            args.top_k, args.top_p, stop=tok.eot):
        if t.item() == tok.eot:
            break
        ids.append(t.item())
        text = tok.decode(ids)
        if not text.endswith("\ufffd"):  # hold back partial UTF-8 sequences
            print(text, end="", flush=True)
            ids = []
    print("\n" + "-" * 60)
