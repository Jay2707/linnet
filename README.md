# GPT from scratch

A small GPT-style language model where every layer of the stack is hand-written: a byte-level BPE tokenizer, a modern transformer (RoPE, grouped-query attention, QK-norm, SwiGLU, RMSNorm, KV cache), the Muon optimizer, a time-budgeted training loop, and a dependency-free JavaScript inference engine that runs the trained model in the browser.

It was trained on [TinyStories](https://arxiv.org/abs/2305.07759) on **4 CPU cores, no GPU**, in 159 minutes.

![the project page: an interactive article titled "Inside a GPT built from scratch"](assets/hero.jpg)

![the demo: a story colored by how surprising each token was, next to an inspector showing alternatives and a layer-by-layer logit lens](assets/demo.jpg)

**Live demo:** the [`docs/`](docs) folder is a static site (page, engine, fp16 weights). Turn on GitHub Pages (Settings → Pages → branch `main`, folder `/docs`) and it runs in any browser, no server needed. The page is an interactive article. The model writes in your browser, and every token can be opened up:

- **Surprise coloring** ([GLTR](https://aclanthology.org/P19-3019/)): each token is colored by its rank in the model's prediction (top 10, 100, 1,000 or beyond), with the text's perplexity.
- **Alternatives and branching** ([Loom](https://arxiv.org/abs/2102.06391)): click a token to see the 8 likeliest alternatives; pick one to fork the story. Every branch is kept in a tree, and switching branches only recomputes the tokens after the split, reusing the KV cache.
- **Logit lens** ([nostalgebraist](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)): for any token, what each layer would have predicted, and the chosen token's rank at every depth. A live profile shows how early the right answer appears.
- **Attention** for the selected decision, per layer or averaged, plus a tokenizer playground and an architecture diagram with exact parameter counts.

The earlier dark editorial version of the page is kept at [`docs/editorial.html`](docs/editorial.html) and on the `editorial-design` branch.

## Results

| | |
|---|---|
| Parameters | 6.95M (8 layers, d=256, 8 query / 4 KV heads, 256-token context) |
| Training data | 71.2M tokens of TinyStories (4,096-token BPE, 4.03 chars/token) |
| Hardware / time | 4 vCPU (Xeon, AMX bf16), 159 min, ≈7.4k tokens/s |
| Validation loss | 1.515 (perplexity 4.55) |

![loss curve](assets/loss.png)

Sample (prompt in bold, temperature 0.8, top-p 0.95, unedited):

> **Once upon a time, there was a little dragon who was afraid of the dark.** He had never been before and he was scared. One night, the little dragon decided to go out and find his friends. He went for a walk in the forest and he saw a group of animals, but they were all angry. They said, “Let me help you, the little dragon. Let me stay with you.” The little dragon was surprised and asked, “What are you doing?” The animals said, “We are all here to make you feel safe and happy.” The little dragon thought for a moment and then said, “I want to go away, but I must go now.”
>
> The little dragon said goodbye to all the animals and the rabbit. He left the forest feeling scared, but he knew he had made it to his friend, the rabbit. As he got closer, he realized that he was going to miss his friends, but he was so grateful for the animals that he just had to visit them.
>
> The little dragon had learned that it was important to be safe and happy in different places, and it was never too late to be seen. The forest was filled with joy and joy, and the animals and rabbits enjoyed the rest of their time…

<sub>Second of three samples from `python sample.py runs/stories --prompt "Once upon a time, there was a little dragon who was afraid of the dark." --n 3 --seed 1`, cut off at the 250-token limit. Paragraph breaks are the model's.</sub>

### Optimizer ablation: Muon vs AdamW

Same model, data, seed and 300-step budget on TinyShakespeare; only the optimizer changes. AdamW was run at two learning rates so the baseline isn't strawmanned.

![ablation](assets/ablation.png)

Muon pulls ahead immediately: validation loss 4.12 at step 50, against 4.66 for the better AdamW run. It finishes at 3.307 against 3.347. At this scale (4.7M parameters, 300 steps, one seed) the final gap is small; the faster early training is the clearer effect.

```bash
common="--data data/shakespeare.txt --vocab_size 1024 --n_embd 256 --n_layer 6 --n_head 8 --n_kv_head 4 \
  --max_steps 300 --eval_every 25 --warmup 30 --dropout 0.1 --compile 1"
python train.py $common --optim muon --out runs/ablation/muon
python train.py $common --optim adamw --adam_lr 3e-3 --out runs/ablation/adamw_3e-3
python train.py $common --optim adamw --adam_lr 1e-3 --out runs/ablation/adamw_1e-3
```

## What's implemented

| Component | Where | Notes |
|---|---|---|
| Byte-level BPE tokenizer | [`tokenizer.py`](tokenizer.py) | GPT-2 pre-tokenization regex, incremental pair counts (learns 3,839 merges from 20 MB in ~4 s), `<\|endoftext\|>` special token, lossless round-trip on any UTF-8 |
| Rotary position embeddings | [`model.py`](model.py) | "rotate-half" layout, precomputed cos/sin tables |
| Grouped-query attention | `model.py` | 8 query heads share 4 KV heads, halving the KV cache; `scaled_dot_product_attention` (fused kernel) |
| QK-norm | `model.py` | RMSNorm on queries and keys, as in Qwen 3 / OLMo 2 — keeps attention logits bounded at high LR |
| SwiGLU MLP, RMSNorm, pre-norm | `model.py` | Llama-style block; hidden size 8/3·d rounded to 32 |
| Tied embeddings, scaled init | `model.py` | GPT-2 init with residual projections scaled by 1/√(2·layers) |
| KV-cache generation | `model.py` | prefill once, then compute one new position per token; temperature, top-k and nucleus (top-p) sampling |
| Muon optimizer | [`muon.py`](muon.py) | Newton–Schulz (quintic) orthogonalized Nesterov momentum for hidden matrices; AdamW for embeddings and gains |
| Training loop | [`train.py`](train.py) | bf16 autocast, `torch.compile`, gradient clipping, warmup–stable–decay LR, fixed eval batches, best-checkpointing, JSONL logs |
| Time-budgeted schedule | `train.py` | measures its own throughput and resizes the step count so the LR decay finishes exactly at the deadline |
| Browser inference engine | [`docs/gpt.js`](docs/gpt.js) | ~240 lines, no libraries, no WebGPU: fp16 weights, tokenizer, RoPE, GQA, KV cache, sampling, attention capture, plus the logit lens, token scoring and a rewindable trace for branching |
| Interactive article | [`docs/index.html`](docs/index.html) | GLTR-style surprise coloring, Loom-style branching tree, per-token logit lens and attention, live logit-lens profile, tokenizer playground |
| Tests | [`tests/test_gpt.py`](tests/test_gpt.py) | causality, KV-cache ≡ full forward, context-window limit, sampling filters, Newton–Schulz spectrum, overfit-one-batch, **JS engine vs PyTorch logits (≤1e-3)**, token scores vs PyTorch softmax, exact branch rewind |

```mermaid
flowchart LR
  T[text] --> B[BPE<br/>4,096 vocab] --> E[embedding<br/>256-d]
  E --> L["8 × block<br/>RMSNorm → GQA attention (RoPE, QK-norm) → +<br/>RMSNorm → SwiGLU → +"]
  L --> N[RMSNorm] --> H[tied LM head<br/>logits] --> S[sample<br/>T, top-k, top-p]
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # 8 tests, a few seconds
```

```bash
# data: TinyStories V2 (first 500 MB is plenty) or any .txt file
curl -L -r 0-499999999 -o data/tinystories.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
```

```bash
python train.py --data data/tinystories.txt --out runs/stories --n_layer 8 --n_embd 256 \
  --n_head 8 --n_kv_head 4 --warmup 100 --time_budget 160 --max_steps 100000 --eval_every 250 --compile 1
```

```bash
python sample.py runs/stories --prompt "Once upon a time" --n 3
```

```bash
python export.py runs/stories docs/model.bin && python report.py
cd docs && python -m http.server 8000          # open http://localhost:8000
```

## Design notes

- **Why the GPT-2 regex, not GPT-4's?** GPT-4's pattern uses possessive quantifiers, which JavaScript regex doesn't support. The browser engine has to split text exactly like Python, and the parity test checks that it does.
- **Why Muon?** It orthogonalizes each weight matrix's update, so every direction in the update gets the same step size. In the ablation it beat the better-tuned AdamW run, though by a small margin at this scale. Embeddings and norm gains aren't matrices in that sense, so they stay on AdamW.
- **Why a time budget instead of a step count?** On shared CPUs throughput varies. A warmup–stable–decay schedule only works if the decay ends when training ends, so the loop re-measures its speed and resizes `max_steps` until the decay phase begins.
- **Why build interpretability tools into the engine?** From-scratch GPT repos usually stop at sampling, and tools like GLTR, the logit lens and Loom usually wrap large pretrained models. Here the model is small enough to inspect every decision in a browser tab, using the same weights that wrote the text.
- **Why plain JS instead of ONNX/WebGPU?** At 7M parameters a hand-written fp32 matvec loop already gives about 40 tokens/s on one core in headless Chromium, and writing the forward pass a second time, in another language, is the best check that I understand it. The parity test holds the two implementations to 1e-3.

## Limitations

- It's a 7M-parameter model trained for 2.7 hours on 4 CPU cores. It writes simple, mostly grammatical children's stories. It doesn't follow instructions, reason or know facts.
- No instruction tuning or RLHF; TinyStories is a narrow domain by design.
- The context window is 256 tokens; RoPE isn't extended beyond it.

## References

Vaswani et al. 2017 (Transformer) · Radford et al. 2019 (GPT-2) · Su et al. 2021 (RoPE) · Shazeer 2020 (GLU variants) · Zhang & Sennrich 2019 (RMSNorm) · Ainslie et al. 2023 (GQA) · Eldan & Li 2023 (TinyStories) · Keller Jordan 2024 (Muon) · Karpathy's nanoGPT and the modded-nanoGPT speedrun community for the training recipes · Gehrmann et al. 2019 (GLTR) · nostalgebraist 2020 (logit lens) · Reynolds & McDonell 2021 (Loom) · Belrose et al. 2023 (tuned lens) · Cho et al. 2024 (Transformer Explainer). The page layout follows Distill and the Transformer Circuits thread.
