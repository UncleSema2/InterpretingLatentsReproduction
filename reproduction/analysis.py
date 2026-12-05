import argparse
import json
import os
from collections import defaultdict, deque
from dataclasses import asdict, replace
from itertools import batched, pairwise
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from scipy.stats import binomtest

from reproduction.checkpoint import load_state, save_json, save_state
from reproduction.data import (
    MAX_THOUGHTS,
    RECIPES,
    Encoding,
    Example,
    GraphSample,
    Sample,
    collate,
    read_split,
)
from reproduction.evaluate import Prediction, predict
from reproduction.model import Reasoner, Transform
from reproduction.train import BASE_ID, make_model

ALPHAS = (0, 1, 25, 100)
BFS_DEPTHS = range(5)


def bootstrap(values: np.ndarray, seed: int) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    indices = np.random.default_rng(seed).integers(len(values), size=(1000, len(values)))
    lower, upper = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return {"mean": float(values.mean()), "ci95": [float(lower), float(upper)], "n": len(values)}


def paired(full: list[Prediction], zero: list[Prediction], seed: int) -> dict[str, Any]:
    a = np.array([p.correct for p in full], dtype=int)
    b = np.array([p.correct for p in zero], dtype=int)
    difference = a - b
    gain = int((difference == 1).sum())
    loss = int((difference == -1).sum())
    return {
        "six": bootstrap(a, seed),
        "zero": bootstrap(b, seed),
        "difference": bootstrap(difference, seed),
        "only_six": gain,
        "only_zero": loss,
        "mcnemar_p": binomtest(gain, gain + loss).pvalue if gain + loss else 1.0,
    }


def graph_distances(edges: list[tuple[int, int]], start: int) -> dict[int, int]:
    children: dict[int, list[int]] = defaultdict(list)
    for source, target in edges:
        children[source].append(target)
    distances = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for child in children[node]:
            if child not in distances:
                distances[child] = distances[node] + 1
                queue.append(child)
    return distances


def frontier(row: GraphSample, step: int) -> list[tuple[str, bool]]:
    distances = graph_distances(row["edges"], row["root"])
    ancestors = graph_distances([(b, a) for a, b in row["edges"]], row["target"])
    return [
        (row["idx_to_symbol"][node], node in ancestors)
        for node, depth in distances.items()
        if depth == max(1, step)
    ]


@torch.no_grad()
def bfs(
    model: Reasoner, encoding: Encoding, rows: list[Sample], examples: list[Example], seed: int
) -> tuple[dict[int, Any], list[dict[str, Any]]]:
    device = next(model.parameters()).device
    every = encoding.tokens(" Every")
    metrics = {}
    records = []
    for step in BFS_DEPTHS:
        values = []
        for index, (row, example) in enumerate(zip(rows, examples, strict=True)):
            candidates = frontier(cast(GraphSample, row), step)
            if len(candidates) < 2:
                continue
            prefix = encoding.prompt(example, model.mode, step) + every
            labels = [(prefix, encoding.tokens(" " + name)) for name, _ in candidates]
            batch = collate(labels, encoding.eos, device)
            batch = replace(batch, prefix_length=batch.prefix_length - len(every))
            log_probabilities = -model.gold_losses(batch, step).sum(dim=-1).double()
            conditional = log_probabilities.softmax(dim=0)
            entropy = float(-(conditional * log_probabilities.log_softmax(dim=0)).sum())
            denominator = float(np.log(len(candidates))) if len(candidates) > 1 else 1.0
            raw = log_probabilities.exp()
            correct = torch.tensor([valid for _, valid in candidates], device=device)
            value = [entropy / denominator, float(raw.sum()), float(raw[correct].sum())]
            values.append(value)
            records.append(
                {
                    "index": index,
                    "step": step,
                    "candidates": len(candidates),
                    "entropy": value[0],
                    "candidate_mass": value[1],
                    "target_mass": value[2],
                }
            )
        names = ("entropy", "candidate_mass", "target_mass")
        metrics[step] = (
            {
                name: bootstrap(np.array(column), seed)
                for name, column in zip(names, zip(*values, strict=True), strict=True)
            }
            if values
            else {}
        )
    return metrics, records


def fit_bases(
    model: Reasoner, encoding: Encoding, examples: list[Example], batch_size: int
) -> tuple[list[torch.Tensor], torch.Tensor]:
    device = next(model.parameters()).device
    gradients = []
    for group in batched(examples, batch_size):
        batch = collate(
            [(encoding.prompt(x, "coconut", MAX_THOUGHTS), x.answer) for x in group],
            encoding.eos,
            device,
        )
        leaves: list[torch.Tensor] = []

        def capture(state: torch.Tensor, step: int) -> torch.Tensor:
            leaf = state.detach().requires_grad_()
            leaves.append(leaf)
            return leaf

        loss = model.gold_losses(batch, MAX_THOUGHTS, capture).sum()
        grads = torch.autograd.grad(loss, leaves)
        gradients.append(torch.stack(grads, dim=1).squeeze(2).cpu())
    all_gradients = torch.cat(gradients)
    bases = []
    for matrix in all_gradients.unbind(dim=1):
        matrix = matrix[matrix.norm(dim=-1) > 0].double()
        if matrix.size(0) < 2:
            bases.append(torch.empty(matrix.size(1), 0))
            continue
        _, singular_values, vectors = torch.linalg.svd(matrix, full_matrices=False)
        energy = singular_values.square().cumsum(0)
        rank = int(torch.searchsorted(energy, 0.95 * energy[-1])) + 1
        bases.append(vectors[:rank].T.float().contiguous())
    return bases, all_gradients


def random_bases(bases: list[torch.Tensor], seed: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.linalg.qr(torch.randn(b.shape, generator=generator)).Q for b in bases]


def overlap(bases: list[torch.Tensor]) -> list[float | None]:
    return [
        float((a.T @ b).square().sum() / min(a.size(1), b.size(1)))
        if min(a.size(1), b.size(1))
        else None
        for a, b in pairwise(bases)
    ]


def scale_projection(bases: list[torch.Tensor], alpha: float) -> Transform:
    def apply(state: torch.Tensor, step: int) -> torch.Tensor:
        if alpha == 1:
            return state
        basis = bases[step]
        return state + (alpha - 1) * ((state @ basis) @ basis.T)

    return apply


def run(args: argparse.Namespace) -> None:
    checkpoint = load_state(args.checkpoint)
    recipe_name = checkpoint["provenance"]["recipe"]
    recipe = RECIPES[recipe_name]
    if recipe.mode == "cot":
        raise ValueError("The CoT initializer has no latent thoughts to analyze")
    manifest = json.loads((args.data_root / "manifest.json").read_text())
    if manifest != checkpoint["provenance"]["dataset"]:
        raise ValueError("Analysis uses different dataset splits from training")
    encoding, model = make_model(args.base, recipe.mode)
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device)
    model.to(device).eval().requires_grad_(False)
    rows = read_split(args.data_root, recipe.task, "test")
    examples = [encoding.encode(x) for x in rows]
    fixed = (model, encoding, recipe.task, rows, examples)
    full = list(predict(*fixed, MAX_THOUGHTS, args.batch_size))
    zero = list(predict(*fixed, 0, args.batch_size))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {
        "recipe": recipe_name,
        "checkpoint_epoch": checkpoint["epoch"],
        "provenance": checkpoint["provenance"],
        "thought_removal": paired(full, zero, args.seed),
    }
    save_json(
        output / "thought_predictions.json",
        [
            {"index": i, "six": asdict(a), "zero": asdict(b)}
            for i, (a, b) in enumerate(zip(full, zero, strict=True))
        ],
    )
    if recipe.task == "prosqa":
        stats["bfs"], profiles = bfs(model, encoding, rows, examples, args.seed)
        save_json(output / "bfs_examples.json", profiles)
    if recipe.mode == "coconut":
        baseline = full
        stats["subspaces"] = {}
        for fit_split in ("test", "valid"):
            fit_examples = (
                examples
                if fit_split == "test"
                else [
                    encoding.encode(x) for x in read_split(args.data_root, recipe.task, fit_split)
                ]
            )
            gradient, gradients = fit_bases(model, encoding, fit_examples, args.grad_batch)
            controls = {"gradient": gradient, "random": random_bases(gradient, args.seed)}
            save_state(output / f"bases_{fit_split}.pt", {**controls, "gradients": gradients})
            results = {}
            predictions = {}
            for name, bases in controls.items():
                gpu_bases = [base.to(device) for base in bases]
                conditions = {}
                predictions[name] = {}
                for alpha in ALPHAS:
                    transform = scale_projection(gpu_bases, alpha)
                    changed = list(
                        predict(*fixed, MAX_THOUGHTS, args.batch_size, transform, limit=256)
                    )
                    if alpha == 1 and changed != baseline:
                        raise AssertionError("Identity intervention changed predictions")
                    conditions[alpha] = {
                        "accuracy": bootstrap(np.array([p.correct for p in changed]), args.seed),
                        "flip_rate": bootstrap(
                            np.array(
                                [
                                    a.answer != b.answer
                                    for a, b in zip(baseline, changed, strict=True)
                                ]
                            ),
                            args.seed,
                        ),
                    }
                    predictions[name][alpha] = [asdict(p) for p in changed]
                results[name] = {
                    "ranks": [basis.size(1) for basis in bases],
                    "adjacent_overlap": overlap(bases),
                    "conditions": conditions,
                }
            save_json(output / f"subspace_predictions_{fit_split}.json", predictions)
            stats["subspaces"][fit_split] = results
    save_json(output / "metrics.json", stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run held-out analyses for a selected checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=os.getenv("DATA_ROOT"),
        required="DATA_ROOT" not in os.environ,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", default=os.getenv("BASE_MODEL", BASE_ID))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
