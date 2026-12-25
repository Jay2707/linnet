# Linnet: a GPT built from scratch

Linnet (named after a small songbird) is a small GPT-style language model where every layer of the stack is hand-written: a byte-level BPE tokenizer, a modern transformer (RoPE, grouped-query attention, QK-norm, SwiGLU, RMSNorm, KV cache), the Muon optimizer, a time-budgeted training loop, and a dependency-free JavaScript inference engine that runs the trained model in the browser.

The main model (6.95M parameters) was trained on [TinyStories](https://arxiv.org/abs/2305.07759) on **4 CPU cores, no GPU**, in 159 minutes. Three smaller models (0.41M to 3.22M) were trained with the same recipe, so the page can show what scale buys.

![the project page, set like a technical drawing in graphite on warm paper: the linnet wordmark with its own tokenization measured underneath, an introduction and a title block with the model's specs](assets/hero.jpg)

**Live demo: [jay2707.github.io/linnet](https://jay2707.github.io/linnet/)**. It is a static site ([`docs/`](docs): page, engine, fp16 weights for four sizes), so it runs in any browser with no server. The model writes in your browser, and every token can be opened up:

![the playground: a story written by the model, a 3D stack of layer plates showing the residual stream, and a decision panel for the word "said" with its probability, its rank at every layer and the alternatives](assets/demo.jpg)

- **Rewind any word.** Hover it to see the model at that moment: how sure it was, what else it could have written, and how early it knew (the word's rank at every layer, read with the [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)).
- **Branch the story** by picking an alternative, as in [Loom](https://arxiv.org/abs/2102.06391). Versions A, B, C… are kept, and switching only recomputes the tokens after the split.
- **The residual stream in 3D:** one plate per layer, repainted for every token. Drag to rotate; click a plate to decode that layer on its own.
- **Markup:** color tokens by how surprising they were ([GLTR](https://aclanthology.org/P19-3019/) rank bins), by attention from the current token, or by token boundaries. Perplexity is shown separately for your words and the model's.
- **Beat the model:** a next-word game on held-out stories against each size. There's a new story every day (the same for everyone), a result grid to share, and links that challenge a friend on the same story.
- **Four sizes race** on your opening line with equal CPU time, next to their training curves.
- **Share:** links replay the exact story, branches included (sampling is seeded), stories can be saved as image cards, and kept stories stay on a shelf in your browser.

![the game: a held-out story stops at a blank; four answer cards show the word you picked, the word the model picked and the model's probability for each](assets/game.jpg)

Three earlier designs are kept: this page as a navy engineering blueprint ([`docs/blueprint.html`](docs/blueprint.html), branch `blueprint-design`), an interactive article ([`docs/article.html`](docs/article.html), branch `article-design`) and the first dark editorial page ([`docs/editorial.html`](docs/editorial.html), branch `editorial-design`).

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

### Four sizes, one recipe

The same code, tokenizer, data and warmup–stable–decay schedule at four sizes (L warmed up for 100 steps, the others for 50). XS, S and M trained at the same time on the 4 cores (1, 1 and 2 threads) and each saw about 30M tokens; L had the machine to itself and saw 71M.

| | XS | S | M | L |
|---|---|---|---|---|
| Parameters | 0.41M | 1.26M | 3.22M | 6.95M |
| Layers × width | 3 × 64 | 4 × 128 | 6 × 192 | 8 × 256 |
| Query / KV heads | 2 / 1 | 4 / 2 | 6 / 3 | 8 / 4 |
| Training tokens | 33.7M | 31.1M | 30.1M | 71.2M |
| Minutes (cores) | 35 (1) | 59 (1) | 71 (2) | 159 (4) |
| Validation loss (perplexity) | 2.255 (9.53) | 1.895 (6.65) | 1.724 (5.61) | 1.515 (4.55) |

![validation loss against training tokens for the four sizes; XS, S and M stop near 30M tokens, L runs to 71M](assets/scaling.png)

On about the same 30M tokens, each step up in size lowers the loss: 2.255, 1.895, 1.724. L's 1.515 also reflects 2.4× more data. Every run ends with a learning-rate decay that drops its loss quickly, which is why M's finished run dips below L's curve at 30M tokens, where L was still mid-run.

The same prompt and seed at each size (temperature 0.8, top-p 0.95), the first two sentences after the prompt. One sample each, so it illustrates rather than measures:

| | *Once upon a time, there was a little dragon who was afraid of the dark.* |
|---|---|
| XS | One day, the dragon found a little bug. The bug was scared, but it was scared of the scary dragon. |
| S | One day, the dragon decided to go to the sea to show the dragon the biggest friend she found. The dragon was so excited, he was ready to take a closer look. |
| M | He wanted to be brave and be brave, so he decided to go for a walk to the other side of the forest. He decided to wander around the little dark. |
| L | One day, he was feeling fearful and decided to explore the world. He flapped his wings and fell into the darkness. |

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
| Time-budgeted schedule | `train.py` | measures its own throughput and re-plans the step count until the LR decay begins, so the decay ends at the deadline (a run that speeds up after that finishes early) |
| Browser inference engine | [`docs/gpt.js`](docs/gpt.js) | ~240 lines, no libraries, no WebGPU: fp16 weights, tokenizer, RoPE, GQA, KV cache, sampling, attention capture, plus the logit lens, token scoring and a rewindable trace for branching |
| Project page | [`docs/index.html`](docs/index.html) | rewind with a per-layer rank ladder, 3D residual stream with a logit-lens readout, branching versions, surprise and attention markup, next-word game, size race, replayable links and story cards |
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
# three smaller sizes on the same tokenizer and data, trained side by side (cores split 1/1/2)
for k in xs s m; do mkdir -p runs/$k && ln -sf ../stories/tokenizer.json ../stories/train.bin ../stories/val.bin runs/$k/; done
c="python train.py --data data/tinystories.txt --batch_size 32 --max_steps 100000 --eval_every 250 --compile 1"
OMP_NUM_THREADS=1 $c --out runs/xs --n_embd 64  --n_layer 3 --n_head 2 --n_kv_head 1 --time_budget 35 &
OMP_NUM_THREADS=1 $c --out runs/s  --n_embd 128 --n_layer 4 --n_head 4 --n_kv_head 2 --time_budget 60 &
OMP_NUM_THREADS=2 $c --out runs/m  --n_embd 192 --n_layer 6 --n_head 6 --n_kv_head 3 --time_budget 75 &
wait
```

```bash
python sample.py runs/stories --prompt "Once upon a time" --n 3
```

```bash
for k in xs s m; do python export.py runs/$k docs/model-$k.bin; done
python export.py runs/stories docs/model.bin && python report.py
cd docs && python -m http.server 8000          # open http://localhost:8000
```

The live site is served from the `gh-pages` branch, a copy of `docs/`. After changing the page, update it with:

```bash
git fetch origin gh-pages && c=$(git commit-tree main:docs -p FETCH_HEAD -m "Update the site") && git push origin "$c":refs/heads/gh-pages
```

## Design notes

- **Why the GPT-2 regex, not GPT-4's?** GPT-4's pattern uses possessive quantifiers, which JavaScript regex doesn't support. The browser engine has to split text exactly like Python, and the parity test checks that it does.
- **Why Muon?** It orthogonalizes each weight matrix's update, so every direction in the update gets the same step size. In the ablation it beat the better-tuned AdamW run, though by a small margin at this scale. Embeddings and norm gains aren't matrices in that sense, so they stay on AdamW.
- **Why a time budget instead of a step count?** On shared CPUs throughput varies. A warmup–stable–decay schedule only works if the decay ends when training ends, so the loop re-measures its speed and resizes `max_steps` until the decay phase begins.
- **Why build interpretability tools into the engine?** From-scratch GPT repos usually stop at sampling, and tools like GLTR, the logit lens and Loom usually wrap large pretrained models. Here the model is small enough to inspect every decision in a browser tab, using the same weights that wrote the text.
- **Is the game fair?** The blanks are chosen from the text alone (whole words, skipping glue words like "the" or "said"), and the three decoys are the model's own favourite other words, so you and the model choose from the same four. The model scores exactly when it ranked the real word above every other word. Seeing only four options helps people: without that help, [Shlegeris et al.](https://arxiv.org/abs/2212.11281) found that humans predict the next token worse than even small language models.
- **Why plain JS instead of ONNX/WebGPU?** At 7M parameters a hand-written fp32 matvec loop already gives about 40 tokens/s on one core in headless Chromium, and writing the forward pass a second time, in another language, is the best check that I understand it. The parity test holds the two implementations to 1e-3.

## Limitations

- It's a 7M-parameter model trained for 2.7 hours on 4 CPU cores. It writes simple, mostly grammatical children's stories. It doesn't follow instructions, reason or know facts.
- No instruction tuning or RLHF; TinyStories is a narrow domain by design.
- The context window is 256 tokens; RoPE isn't extended beyond it.
- The four sizes aren't a clean scaling study: one seed each, different time budgets, and the three smaller runs shared the CPU while L had it to itself.

## References

Vaswani et al. 2017 (Transformer) · Radford et al. 2019 (GPT-2) · Su et al. 2021 (RoPE) · Shazeer 2020 (GLU variants) · Zhang & Sennrich 2019 (RMSNorm) · Ainslie et al. 2023 (GQA) · Eldan & Li 2023 (TinyStories) · Keller Jordan 2024 (Muon) · Karpathy's nanoGPT and the modded-nanoGPT speedrun community for the training recipes · Gehrmann et al. 2019 (GLTR) · nostalgebraist 2020 (logit lens) · Reynolds & McDonell 2021 (Loom) · Belrose et al. 2023 (tuned lens) · Cho et al. 2024 (Transformer Explainer) · Shlegeris et al. 2024 (humans vs. language models at next-token prediction). The main page borrows the conventions of engineering drawings (title block, zone grid, dimension lines); the article edition follows Distill and the Transformer Circuits thread.
