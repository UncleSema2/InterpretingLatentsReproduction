import os
from pathlib import Path
from typing import cast

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from reproduction.analysis import (
    bfs,
    fit_bases,
    frontier,
    overlap,
    paired,
    random_bases,
    scale_projection,
)
from reproduction.checkpoint import load_state, save_state
from reproduction.data import IGNORE, RECIPES, Encoding, GraphSample, collate
from reproduction.evaluate import Prediction
from reproduction.model import Reasoner
from reproduction.train import restore_rng, rng_state, shuffled_indices


def device() -> torch.device:
    return torch.device(os.getenv("REPRO_TEST_DEVICE", "cpu"))


def components() -> tuple[Encoding, Reasoner]:
    torch.manual_seed(0)
    words = ["[UNK]", "[EOS]", "<<", "node", " Every", " a", " b"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(dict(zip(words, range(len(words)), strict=True)), unk_token="[UNK]")
        ),
        eos_token="[EOS]",
    )
    encoding = Encoding(tokenizer)
    config = GPT2Config(
        vocab_size=len(words),
        n_layer=2,
        n_embd=16,
        n_head=2,
        n_positions=64,
        resid_pdrop=0,
        embd_pdrop=0,
        attn_pdrop=0,
    )
    return encoding, Reasoner(GPT2LMHeadModel(config), "coconut", encoding).to(device())


def test_curriculum_and_alignment():
    assert RECIPES["prosqa-coconut"].curriculum(0) == (0, 0)
    assert RECIPES["prosqa-coconut"].curriculum(30) == (6, 6)
    assert RECIPES["prosqa-coconut"].curriculum(35) == (6, None)
    assert RECIPES["gsm-coconut"].curriculum(3) == (2, 1)
    assert RECIPES["gsm-coconut"].curriculum(9) == (6, 3)
    assert RECIPES["gsm-coconut"].curriculum(12) == (6, None)
    assert len(shuffled_indices(3, 16, 0)) == 16
    batch = collate([([2, 3], [4, 5]), ([2], [6])], 1, device())
    assert batch.ids.tolist() == [[2, 3, 4, 5], [1, 2, 6, 1]]
    assert batch.labels.tolist() == [[IGNORE, IGNORE, 4, 5], [IGNORE, IGNORE, 6, IGNORE]]
    assert batch.positions.tolist() == [[0, 1, 2, 3], [0, 0, 1, 1]]


def test_recurrence_matches_full_recomputation():
    encoding, model = components()
    model.eval()
    rows = [
        ([2, 3, encoding.start, encoding.slot, encoding.slot, encoding.end], [3, 1]),
        ([2, encoding.start, encoding.slot, encoding.slot, encoding.end], [4]),
    ]
    batch = collate(rows, encoding.eos, device())
    cached = model.states(batch, 2)
    embeds = model.lm.transformer.wte(batch.ids)
    first_slot = batch.prefix_length - 3
    for pos in range(first_slot, first_slot + 2):
        prefix = model.segment(embeds[:, :pos], batch.mask[:, :pos], batch.positions[:, :pos], None)
        embeds = torch.cat((embeds[:, :pos], prefix[:, -1:], embeds[:, pos + 1 :]), dim=1)
    uncached = model.segment(embeds, batch.mask, batch.positions, None)
    torch.testing.assert_close(
        cached[batch.mask.bool()], uncached[batch.mask.bool()], atol=2e-5, rtol=2e-5
    )
    assert model.gold_losses(batch, 2).count_nonzero() == 3
    model(batch, 2).backward()
    assert model.lm.transformer.wte.weight.grad is not None


def test_identity_and_gradient_controls():
    encoding, model = components()
    model.eval().requires_grad_(False)
    examples = [
        encoding.encode({"question": "node", "steps": [], "answer": answer})
        for answer in ("a", "b", "c")
    ]
    gradient, values = fit_bases(model, encoding, examples, 2)
    assert values.shape == (3, 6, 16)
    assert torch.all(values.norm(dim=-1) > 0)
    random = random_bases(gradient, 0)
    assert [b.shape for b in gradient] == [b.shape for b in random]
    assert len(overlap(gradient)) == 5
    batch = collate(
        [(encoding.prompt(x, "coconut", 6), []) for x in examples], encoding.eos, device()
    )
    baseline = model.generate_tokens(batch, 6, encoding.eos, 4)
    changed = model.generate_tokens(batch, 6, encoding.eos, 4, scale_projection(gradient, 1))
    assert changed == baseline
    b = random[0].to(device())
    state = torch.ones((1, 1, 16), device=device())
    ablated = scale_projection([b], 0)(state, 0)
    torch.testing.assert_close(ablated @ b, torch.zeros_like(state @ b), atol=1e-6, rtol=0)


def test_checkpoint_resume(tmp_path: Path):
    encoding, model = components()
    batch = collate(
        [([2, encoding.start, encoding.slot, encoding.end], [3, 1])], encoding.eos, device()
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def update(net: Reasoner, opt: torch.optim.AdamW) -> None:
        opt.zero_grad()
        net(batch, 1).backward()
        opt.step()

    update(model, optimizer)
    rng = rng_state(device()) if device().type == "cuda" else None
    path = tmp_path / "latest.pt"
    save_state(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng})
    update(model, optimizer)
    expected = torch.rand(3, device=device())
    _, resumed = components()
    state = load_state(path)
    resumed.load_state_dict(state["model"])
    new_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-4)
    new_optimizer.load_state_dict(state["optimizer"])
    if rng is not None:
        restore_rng(state["rng"], device())
        torch.testing.assert_close(torch.rand(3, device=device()), expected)
    update(resumed, new_optimizer)
    for a, b in zip(model.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_paired_statistics_and_graph_probe():
    yes = Prediction("answer", "answer", True, "")
    no = Prediction("wrong", "answer", False, "")
    result = paired([yes, yes, yes, no], [no, no, yes, no], 0)
    assert result["difference"]["mean"] == 0.5
    assert (result["only_six"], result["only_zero"], result["mcnemar_p"]) == (2, 0, 0.5)
    row = cast(
        GraphSample,
        {
            "edges": [(0, 1), (0, 2), (1, 3)],
            "root": 0,
            "target": 3,
            "idx_to_symbol": ["root", "a", "b", "target"],
            "question": "node",
            "steps": [],
            "answer": "a",
        },
    )
    assert frontier(row, 0) == [("a", True), ("b", False)]
    assert frontier(row, 2) == [("target", True)]
    encoding, model = components()
    model.eval()
    profiles, examples = bfs(model, encoding, [row], [encoding.encode(row)], 0)
    assert 0 < profiles[0]["target_mass"]["mean"] < profiles[0]["candidate_mass"]["mean"] < 1
    assert not profiles[2]
    assert not profiles[3]
    assert len(examples) == 2
