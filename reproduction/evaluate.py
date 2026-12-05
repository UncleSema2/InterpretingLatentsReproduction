import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import batched
from typing import cast

from reproduction.data import Encoding, Example, Sample, Task, collate
from reproduction.model import Reasoner, Transform


def answer_from_text(text: str, task: Task) -> str | float | None:
    text = text.replace(",", "")
    if task == "prosqa":
        return text.rsplit("#", 1)[-1].strip()
    numbers = re.findall(r"-?\d+\.?\d*", text)
    return float(numbers[-1]) if numbers else None


@dataclass(frozen=True)
class Prediction:
    answer: str | float | None
    gold: str | float | None
    correct: bool
    text: str


def predict(
    model: Reasoner,
    encoding: Encoding,
    task: Task,
    rows: list[Sample],
    examples: list[Example],
    thoughts: int,
    batch_size: int,
    transform: Transform | None = None,
    *,
    limit: int | None = None,
) -> Iterator[Prediction]:
    device = next(model.parameters()).device
    if limit is None:
        limit = 64 if model.mode == "cot" else 256
    for group in batched(zip(rows, examples, strict=True), batch_size):
        batch = collate(
            [(encoding.prompt(example, model.mode, thoughts), []) for _, example in group],
            encoding.eos,
            device,
        )
        tokens = model.generate_tokens(batch, thoughts, encoding.eos, limit, transform)
        for (row, _), output in zip(group, tokens, strict=True):
            text = cast(str, encoding.tokenizer.decode(output, skip_special_tokens=True))
            answer = answer_from_text(text, task)
            gold = answer_from_text(row["answer"].rsplit("####", 1)[-1], task)
            correct = answer is not None and answer == gold
            yield Prediction(answer, gold, correct, text)
