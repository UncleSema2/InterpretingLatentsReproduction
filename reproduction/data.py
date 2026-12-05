import hashlib
import json
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Literal, TypedDict, cast

import torch
from transformers import PreTrainedTokenizerBase

Task = Literal["prosqa", "gsm"]
Mode = Literal["cot", "coconut", "pat"]
MARKERS = ("<|start-latent|>", "<|latent|>", "<|end-latent|>")
IGNORE = -100
MAX_THOUGHTS = 6


class Sample(TypedDict):
    question: str
    steps: list[str]
    answer: str


class GraphSample(Sample):
    root: int
    target: int
    edges: list[tuple[int, int]]
    idx_to_symbol: list[str]


@dataclass(frozen=True)
class Recipe:
    task: Task
    mode: Mode
    batch: int
    stop: int
    start: int = 0
    epochs_per_stage: int = 1
    max_stage: int = 0
    thoughts_per_stage: int = 0

    def curriculum(self, epoch: int) -> tuple[int, int | None]:
        stage = epoch // self.epochs_per_stage
        thoughts = min(stage, self.max_stage) * self.thoughts_per_stage
        skipped = stage if stage <= self.max_stage else None
        return (0, 0) if self.mode == "cot" else (thoughts, skipped)


RECIPES = {
    "prosqa-coconut": Recipe("prosqa", "coconut", 256, 50, 0, 5, 6, 1),
    "prosqa-pat": Recipe("prosqa", "pat", 128, 50, 0, 5, 6, 1),
    "gsm-cot": Recipe("gsm", "cot", 128, 25),
    "gsm-coconut": Recipe("gsm", "coconut", 128, 25, 3, 3, 3, 2),
}


def read_split(root: Path, task: Task, split: str) -> list[Sample]:
    name = f"{task}_{split}.json"
    manifest = json.loads((root / "manifest.json").read_text())
    payload = (root / name).read_bytes()
    expected = manifest["splits"][name]
    if hashlib.sha256(payload).hexdigest() != expected["sha256"]:
        raise ValueError(f"{name} checksum differs from manifest")
    rows = json.loads(payload)
    if len(rows) != expected["rows"]:
        raise ValueError(f"{name} row count differs from manifest")
    return cast(list[Sample], rows)


class Encoding:
    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer
        tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
        self.start, self.slot, self.end = map(self.marker_id, MARKERS)
        eos = tokenizer.eos_token_id
        if not isinstance(eos, int):
            raise ValueError("An EOS token is required")
        self.eos = eos

    def marker_id(self, text: str) -> int:
        return self.tokens(text)[0]

    def tokens(self, text: str) -> list[int]:
        return cast(list[int], self.tokenizer.encode(text, add_special_tokens=False))

    def encode(self, row: Sample) -> "Example":
        return Example(
            self.tokens(row["question"] + "\n"),
            [self.tokens(step + "\n") for step in row["steps"]],
            self.tokens("### " + row["answer"]),
        )

    def prompt(self, example: "Example", mode: Mode, thoughts: int) -> list[int]:
        if mode == "cot":
            return example.question
        return [*example.question, self.start, *([self.slot] * thoughts), self.end]

    def training(
        self, example: "Example", mode: Mode, thoughts: int, skip: int | None
    ) -> tuple[list[int], list[int]]:
        prefix = self.prompt(example, mode, thoughts)
        rationale = [] if skip is None else list(chain.from_iterable(example.steps[skip:]))
        return prefix, [*rationale, *example.answer, self.eos]


@dataclass(frozen=True)
class Example:
    question: list[int]
    steps: list[list[int]]
    answer: list[int]


@dataclass(frozen=True)
class Batch:
    ids: torch.Tensor
    mask: torch.Tensor
    positions: torch.Tensor
    labels: torch.Tensor
    prefix_length: int


def collate(rows: list[tuple[list[int], list[int]]], eos: int, device: torch.device) -> Batch:
    prefix_length = max(len(prefix) for prefix, _ in rows)
    suffix_length = max(len(suffix) for _, suffix in rows)
    ids, mask, labels = [], [], []
    for prefix, suffix in rows:
        left = prefix_length - len(prefix)
        right = suffix_length - len(suffix)
        ids.append([eos] * left + prefix + suffix + [eos] * right)
        mask.append([0] * left + [1] * (len(prefix) + len(suffix)) + [0] * right)
        labels.append([IGNORE] * prefix_length + suffix + [IGNORE] * right)
    attention = torch.tensor(mask, device=device)
    positions = (attention.cumsum(-1) - 1).clamp_min(0)
    return Batch(
        torch.tensor(ids, device=device),
        attention,
        positions,
        torch.tensor(labels, device=device),
        prefix_length,
    )
