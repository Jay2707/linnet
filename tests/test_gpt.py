import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, Config, sample  # noqa: E402
from muon import Muon, orthogonalize  # noqa: E402
from tokenizer import EOT, Tokenizer  # noqa: E402

TEXT = "The cat sat on the mat. The dog sat on the log! 3.14 naïve café 🙂\n\n" * 20
TINY = Config(vocab_size=300, block_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=32)


def test_tokenizer_roundtrip_and_compression(tmp_path):
    tok = Tokenizer.train(TEXT, 300)
    s = f"The cat sat. 🙂 naïve{EOT}unseen wörds"
    assert tok.decode(tok.encode(s)) == s
    assert tok.encode(EOT) == [tok.eot]
    assert len(tok.encode(TEXT)) < len(TEXT.encode()) / 3  # merges actually compress
    tok.save(tmp_path / "tok.json")
    assert Tokenizer.load(tmp_path / "tok.json").encode(s) == tok.encode(s)


def test_causality():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    x = torch.randint(0, 300, (1, 16))
    x2 = x.clone()
    x2[0, 10] = (x[0, 10] + 1) % 300
    a, b = m(x)[0], m(x2)[0]
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)  # the past cannot see the future
    assert not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-5)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    x = torch.randint(0, 300, (2, 20))
    full = m(x)[0]
    cache = [{} for _ in m.blocks]
    steps = [m(x[:, :8], cache=cache)[0]] + [m(x[:, t:t + 1], cache=cache, pos=t)[0] for t in range(8, 20)]
    assert torch.allclose(full, torch.cat(steps, 1), atol=1e-4)


def test_generate_respects_context_window():
    m = GPT(TINY).eval()
    out = list(m.generate(torch.zeros(1, 30, dtype=torch.long), 100))
    assert len(out) == 3  # positions 30, 31, plus the one token predicted from position 31


def test_sampling_filters():
    logits = torch.tensor([[5.0, 4.0, 0.0, -1.0]])
    assert sample(logits.clone(), 0).item() == 0
    assert {sample(logits.clone(), 1.0, top_k=2).item() for _ in range(200)} <= {0, 1}
    assert {sample(logits.clone(), 1.0, top_p=0.5).item() for _ in range(50)} == {0}


def test_newton_schulz_orthogonalizes():
    torch.manual_seed(0)
    for shape in [(64, 32), (32, 96)]:
        s = torch.linalg.svdvals(orthogonalize(torch.randn(shape)))
        assert s.min() > 0.5 and s.max() < 1.5  # all singular values pushed toward 1


def test_overfits_one_batch():
    torch.manual_seed(0)
    m = GPT(TINY)
    hidden = [p for n, p in m.named_parameters() if p.dim() == 2 and not n.startswith("tok")]
    other = [p for n, p in m.named_parameters() if p.dim() != 2 or n.startswith("tok")]
    opts = [Muon(hidden, lr=0.02), torch.optim.AdamW(other, lr=3e-3)]
    x = torch.randint(0, 300, (4, 33))
    for _ in range(150):
        loss = m(x[:, :-1], x[:, 1:])[1]
        loss.backward()
        for o in opts:
            o.step()
        m.zero_grad()
    assert loss.item() < 0.5, loss.item()


def test_browser_engine_matches_pytorch(tmp_path):
    """docs/gpt.js (run under Node) must reproduce PyTorch's tokenization and logits."""
    import json
    import shutil
    import subprocess
    from dataclasses import asdict

    import pytest

    from export import export

    if not shutil.which("node"):
        pytest.skip("node not installed")
    torch.manual_seed(0)
    tok = Tokenizer.train(TEXT, 300)
    m = GPT(TINY).eval()
    with torch.no_grad():  # random norm gains so the test exercises them; fp16-round like the export does
        for n, p in m.named_parameters():
            if p.dim() == 1:
                p.uniform_(0.5, 1.5)
            p.copy_(p.half().float())
    torch.save(dict(config=asdict(TINY), model=m.state_dict(), step=0, val_loss=0.0), tmp_path / "ckpt.pt")
    tok.save(tmp_path / "tokenizer.json")
    export(tmp_path, tmp_path / "model.bin")
    text = "The dog sat on the café mat 🙂!"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = json.loads(subprocess.run(["node", os.path.join(root, "tests/parity.mjs"), str(tmp_path / "model.bin"), text],
                                    capture_output=True, text=True, check=True).stdout)
    assert out["ids"] == tok.encode(text)
    ref = m(torch.tensor([out["ids"]]))[0][0, -1]
    assert torch.allclose(torch.tensor(out["logits"]), ref, atol=1e-3), (torch.tensor(out["logits"]) - ref).abs().max()
    probs = torch.softmax(ref, -1)  # score() must agree with PyTorch's softmax, and rewinding a Trace must be exact
    assert out["score"]["rank"] == 0 and abs(out["score"]["p"] - probs[out["best"]].item()) < 1e-3
    assert abs(out["score"]["ent"] - -(probs * probs.log2()).sum().item()) < 1e-3
    assert [t for t, _ in out["score"]["top"]] == probs.topk(8).indices.tolist()
    assert out["trace_diff"] == 0
