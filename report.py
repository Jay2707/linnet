"""Turn training logs into README charts (assets/*.png) and docs/runs.json for the demo page."""
import json
import os
import statistics

import matplotlib
import numpy as np
import torch

from tokenizer import Tokenizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ZOO = [("XS", "xs", "runs/xs"), ("S", "s", "runs/s"), ("M", "m", "runs/m")]  # + the main run as "L"
ABLATION = [("Muon", "runs/ablation/muon"), ("AdamW 3e-3", "runs/ablation/adamw_3e-3"), ("AdamW 1e-3", "runs/ablation/adamw_1e-3")]


def read(run):
    recs = [json.loads(line) for line in open(os.path.join(run, "log.jsonl"))]
    return [r for r in recs if "val_loss" in r], [r for r in recs if "train_loss" in r]


def stories(run, n=60):
    """Whole stories from the held-out validation split, for the page's next-word game."""
    tok = Tokenizer.load(os.path.join(run, "tokenizer.json"))
    ids = np.fromfile(os.path.join(run, "val.bin"), dtype=np.uint16)
    cuts = np.flatnonzero(ids == tok.eot)
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):  # the story before the first cut is split by the train/val boundary
        text = tok.decode(ids[a + 1:b].tolist())
        if 110 <= b - a - 1 <= 220 and text.isascii():
            out.append(text)
        if len(out) == n:
            break
    return out


def main(run="runs/stories"):
    os.makedirs("assets", exist_ok=True)
    val, train = read(run)
    sd = torch.load(os.path.join(run, "ckpt.pt"), map_location="cpu")["model"]
    params = sum(t.numel() for k, t in sd.items() if k != "head.weight")
    tps = int(statistics.median(r["tok_per_s"] for r in train[len(train) // 2:]))
    best_val = torch.load(os.path.join(run, "ckpt.pt"), map_location="cpu")["val_loss"]
    out = {"main": dict(val=[[r["step"], r["tokens"], r["val_loss"]] for r in val], params=params, best_val=best_val,
                        minutes=val[-1]["elapsed"] / 60, tokens=val[-1]["tokens"], tok_per_s=tps)}
    tokens_per_step = val[-1]["tokens"] / max(1, val[-1]["step"])

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.plot([r["step"] * tokens_per_step / 1e6 for r in train], [r["train_loss"] for r in train], lw=1, alpha=.45, label="train", color="#0a5cff")
    ax.plot([r["tokens"] / 1e6 for r in val], [r["val_loss"] for r in val], lw=2.5, label="validation", color="#e6261f")
    ax.set(xlabel="training tokens (millions)", ylabel="cross-entropy loss", ylim=(min(r["val_loss"] for r in val) - .2, 4.5),
           title=f"TinyStories, {params / 1e6:.1f}M params, {val[-1]['elapsed'] / 60:.0f} min on 4 CPU cores")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig("assets/loss.png")

    if all(os.path.exists(os.path.join(d, "log.jsonl")) for _, d in ABLATION):
        runs = [(name, read(d)[0]) for name, d in ABLATION]
        muon = runs[0][1]
        adam_best = min(r["val_loss"] for _, v in runs[1:] for r in v)
        muon_best = min(r["val_loss"] for r in muon)
        title = (f"Muon finished {adam_best - muon_best:.2f} below the best-tuned AdamW" if muon_best < adam_best
                 else f"AdamW beat Muon by {muon_best - adam_best:.2f} in this run")
        out["ablation"] = dict(title=title, runs=[dict(name=n, val=[[r["step"], r["val_loss"]] for r in v]) for n, v in runs])
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
        for (n, v), c in zip(runs, ["#e6261f", "#0a5cff", "#ffb400"]):
            ax.plot([r["step"] for r in v], [r["val_loss"] for r in v], lw=2.5, label=f"{n} (best {min(r['val_loss'] for r in v):.3f})", color=c)
        ax.set(xlabel="step", ylabel="validation loss", title=title, ylim=(min(r["val_loss"] for r in muon) - .2, 5))
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig("assets/ablation.png")
    zoo = []
    for name, key, d in ZOO + [("L", "l", run)]:
        if not os.path.exists(os.path.join(d, "ckpt.pt")):
            continue
        v, _ = read(d)
        ck = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu")
        zoo.append(dict(name=name, key=key, params=sum(t.numel() for k, t in ck["model"].items() if k != "head.weight"), best_val=ck["val_loss"],
                        minutes=v[-1]["elapsed"] / 60, tokens=v[-1]["tokens"], val=[[r["step"], r["tokens"], r["val_loss"]] for r in v]))
    if len(zoo) > 1:
        out["zoo"] = zoo
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
        for z, c in zip(zoo, ["#9db4d6", "#5b84c4", "#2a5db0", "#e6261f"]):
            ax.plot([r[1] / 1e6 for r in z["val"][1:]], [r[2] for r in z["val"][1:]], lw=2.2, color=c, label=f"{z['name']}: {z['params'] / 1e6:.2f}M params, best {z['best_val']:.3f}")
        ax.set(xlabel="training tokens (millions)", ylabel="validation loss", ylim=(1.3, 4.2), title="Same recipe at four sizes: validation loss vs. tokens seen")
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig("assets/scaling.png")
    out["stories"] = stories(run)
    with open("docs/runs.json", "w") as f:
        json.dump(out, f)
    print(json.dumps({k: v for k, v in out["main"].items() if k != "val"}), out.get("ablation", {}).get("title"))


if __name__ == "__main__":
    main()
