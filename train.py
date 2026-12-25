"""Train the GPT: tokenizer -> token shards -> Muon/AdamW training with a time-budgeted WSD schedule.

python train.py --data data/tinystories.txt --out runs/stories --time_budget 120
"""
import argparse
import json
import math
import os
import time
from array import array
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, Config
from muon import Muon
from tokenizer import EOT, Tokenizer


def prepare(data_path, out, vocab_size, tok_train_chars=20_000_000):
    tok_path = os.path.join(out, "tokenizer.json")
    if not os.path.exists(tok_path):
        text = open(data_path, encoding="utf-8").read()
        t0 = time.time()
        tok = Tokenizer.train(text[:tok_train_chars], vocab_size)
        print(f"trained BPE ({tok.vocab_size} tokens) in {time.time() - t0:.0f}s")
        buf = array("H")  # uint16: 2 bytes/token
        for doc in text.split(EOT):
            buf.extend(tok.encode(doc.strip("\n")))
            buf.append(tok.eot)
        ids = np.frombuffer(buf, dtype=np.uint16)
        n = int(len(ids) * 0.98)
        ids[:n].tofile(os.path.join(out, "train.bin"))
        ids[n:].tofile(os.path.join(out, "val.bin"))
        print(f"{len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token)")
        tok.save(tok_path)
    load = lambda s: np.memmap(os.path.join(out, f"{s}.bin"), dtype=np.uint16, mode="r")
    return Tokenizer.load(tok_path), load("train"), load("val")


def get_batch(data, batch_size, block_size, gen=None):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen).tolist()
    x = torch.stack([torch.from_numpy(data[i:i + block_size + 1].astype(np.int64)) for i in ix])
    return x[:, :-1], x[:, 1:]


def make_optimizers(model, args):
    hidden = [p for n, p in model.named_parameters() if p.dim() == 2 and not n.startswith("tok")]
    other = [p for n, p in model.named_parameters() if p.dim() != 2 or n.startswith("tok")]
    if args.optim == "muon":
        opts = [Muon(hidden, lr=args.muon_lr, weight_decay=args.weight_decay),
                torch.optim.AdamW(other, lr=args.adam_lr, betas=(0.9, 0.95), weight_decay=0.0)]
    else:  # AdamW baseline for the ablation; decay matrices only
        decay = [p for p in model.parameters() if p.dim() == 2]
        rest = [p for p in model.parameters() if p.dim() != 2]
        opts = [torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                                  lr=args.adam_lr, betas=(0.9, 0.95))]
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return opts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/shakespeare.txt")
    p.add_argument("--out", default="runs/default")
    p.add_argument("--vocab_size", type=int, default=4096)
    for k in ("block_size", "n_layer", "n_head", "n_kv_head", "n_embd"):
        p.add_argument(f"--{k}", type=int, default=getattr(Config, k))
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--time_budget", type=float, default=0, help="minutes; shrinks max_steps to fit")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--cooldown", type=float, default=0.3, help="fraction of steps for linear LR decay to 0")
    p.add_argument("--optim", choices=["muon", "adamw"], default="muon")
    p.add_argument("--muon_lr", type=float, default=0.02)
    p.add_argument("--adam_lr", type=float, default=3e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--bf16", type=int, default=1)
    p.add_argument("--compile", type=int, default=0)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    tok, train, val = prepare(args.data, args.out, args.vocab_size)
    cfg = Config(vocab_size=tok.vocab_size, dropout=args.dropout,
                 **{k: getattr(args, k) for k in ("block_size", "n_layer", "n_head", "n_kv_head", "n_embd")})
    model = GPT(cfg)
    print(f"{model.num_params() / 1e6:.2f}M params | {cfg}")
    fwd = torch.compile(model) if args.compile else model
    opts = make_optimizers(model, args)
    autocast = torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(args.bf16))
    eval_batches = [get_batch(val, args.batch_size, cfg.block_size, torch.Generator().manual_seed(i))
                    for i in range(args.eval_iters)]  # fixed batches => comparable val curves

    @torch.no_grad()
    def evaluate():
        model.eval()
        with autocast:
            loss = sum(fwd(x, y)[1].item() for x, y in eval_batches) / len(eval_batches)
        model.train()
        return loss

    max_steps, best, log = args.max_steps, float("inf"), open(os.path.join(args.out, "log.jsonl"), "w")
    t0 = time.time()
    for step in range(max_steps + 1):
        cooldown_start = max_steps * (1 - args.cooldown)
        if args.time_budget and step and step % 25 == 0 and step < cooldown_start:
            max_steps = min(args.max_steps, int(args.time_budget * 60 / ((time.time() - t0) / step)))
            cooldown_start = max_steps * (1 - args.cooldown)
        if step == max_steps or step % args.eval_every == 0:
            v = evaluate()
            rec = dict(step=step, val_loss=round(v, 4), elapsed=round(time.time() - t0, 1),
                       tokens=step * args.batch_size * cfg.block_size)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if v < best:
                best = v
                torch.save(dict(config=asdict(cfg), model=model.state_dict(), step=step, val_loss=v),
                           os.path.join(args.out, "ckpt.pt"))
        if step == max_steps:
            break
        lr_mult = min((step + 1) / args.warmup, 1.0, (max_steps - step) / max(1, max_steps - cooldown_start))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * lr_mult
        x, y = get_batch(train, args.batch_size, cfg.block_size)
        with autocast:
            _, loss = fwd(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        model.zero_grad(set_to_none=True)
        if step % 10 == 0:
            dt = (time.time() - t0) / (step + 1)
            rec = dict(step=step, train_loss=round(loss.item(), 4), lr_mult=round(lr_mult, 3),
                       tok_per_s=int(args.batch_size * cfg.block_size / dt), max_steps=max_steps)
            log.write(json.dumps(rec) + "\n")
            if step % 50 == 0:
                print(json.dumps(rec), flush=True)
    print(f"done: best val loss {best:.4f} (ppl {math.exp(best):.1f}) in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
