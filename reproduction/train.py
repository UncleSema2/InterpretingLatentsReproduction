import argparse
import fcntl
import json
import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from itertools import batched, cycle, islice
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer, GPT2LMHeadModel, PreTrainedTokenizerBase

from reproduction.checkpoint import load_state, save_json, save_state
from reproduction.data import MAX_THOUGHTS, RECIPES, Encoding, Mode, collate, read_split
from reproduction.evaluate import predict
from reproduction.model import Reasoner

BASE_ID = "openai-community/gpt2"
BASE_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def make_model(base: str, mode: Mode) -> tuple[Encoding, Reasoner]:
    revision = BASE_REVISION if base == BASE_ID else "main"
    encoding = Encoding(
        cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(base, revision=revision))
    )
    lm = GPT2LMHeadModel.from_pretrained(base, revision=revision, attn_implementation="sdpa")
    return encoding, Reasoner(lm, mode, encoding)


def shuffled_indices(size: int, batch_size: int, seed: int) -> list[int]:
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    return indices + list(islice(cycle(indices), -size % batch_size))


def rng_state(device: torch.device) -> dict[str, Any]:
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)}


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"], device)


def train(args: argparse.Namespace) -> None:
    recipe = RECIPES[args.recipe]
    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    batch_size = recipe.batch if args.batch_size is None else args.batch_size
    if args.microbatch <= 0 or batch_size <= 0 or batch_size % (world_size * args.microbatch):
        raise ValueError("Effective batch must be a positive multiple of ranks times microbatch")
    accumulation = batch_size // (world_size * args.microbatch)
    stop = recipe.stop if args.epochs is None else recipe.start + args.epochs
    if not recipe.start < stop <= recipe.stop:
        raise ValueError("Epoch count exceeds the recipe")
    if args.initial and args.recipe != "gsm-coconut":
        raise ValueError("Only GSM Coconut accepts a CoT initializer")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    provenance = {
        "recipe": args.recipe,
        "schedule": asdict(recipe),
        "seed": args.seed,
        "world_size": world_size,
        "effective_batch": batch_size,
        "microbatch": args.microbatch,
        "train_limit": args.train_limit,
        "valid_limit": args.valid_limit,
        "base_revision": BASE_REVISION,
        "dataset": json.loads((args.data_root / "manifest.json").read_text()),
    }
    encoding, model = make_model(args.base, recipe.mode)
    model = model.to(device)
    state = load_state(latest) if latest.exists() else None
    if state is not None:
        if state["provenance"] != provenance:
            raise ValueError("Resume configuration differs from the saved training run")
        model.load_state_dict(state["model"])
    elif args.recipe == "gsm-coconut":
        if args.initial is None:
            raise ValueError("A validation-selected GSM CoT checkpoint is required")
        initial = load_state(args.initial)
        if initial["provenance"]["recipe"] != "gsm-cot":
            raise ValueError("The initializer must be a GSM CoT checkpoint")
        if initial["provenance"]["dataset"] != provenance["dataset"]:
            raise ValueError("The CoT initializer used different dataset splits")
        weights = initial["model"]
        original = weights["lm.transformer.wte.weight"]
        count = model.lm.config.vocab_size - original.size(0)
        markers = original[encoding.tokens("<<")[0]].expand(count, -1)
        full = torch.cat((original, markers))
        weights["lm.transformer.wte.weight"] = full
        weights["lm.lm_head.weight"] = full
        model.load_state_dict(weights)
        del initial
    else:
        if args.initial:
            raise ValueError("Unexpected initializer")

    distributed = world_size > 1
    if distributed:
        dist.init_process_group("nccl", device_id=device)
    wrapped = DistributedDataParallel(model, device_ids=[local_rank]) if distributed else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
    start = recipe.start
    history: list[dict[str, Any]] = []
    best = -1.0
    optimizer_stage = None
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        start = state["epoch"] + 1
        history, best = state["history"], state["best"]
        optimizer_stage = tuple(state["curriculum"])
        restore_rng(state["random"][rank], device)
        del state

    train_rows = read_split(args.data_root, recipe.task, "train")[: args.train_limit]
    train_examples = [encoding.encode(row) for row in train_rows]
    del train_rows
    valid_rows = read_split(args.data_root, recipe.task, "valid")[: args.valid_limit]
    valid_examples = [encoding.encode(row) for row in valid_rows]
    if not train_examples or not valid_examples:
        raise ValueError("Training and validation splits must be nonempty")

    for epoch in range(start, stop):
        curriculum = recipe.curriculum(epoch)
        thoughts, skip = curriculum
        if optimizer_stage is not None and curriculum != optimizer_stage:
            optimizer.state.clear()
        optimizer_stage = curriculum
        model.train()
        order = shuffled_indices(len(train_examples), batch_size, args.seed + epoch)
        rows = [encoding.training(x, recipe.mode, thoughts, skip) for x in train_examples]
        rank_order = order[rank::world_size]
        losses = torch.zeros((), device=device)
        tokens = 0
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for index, group in enumerate(batched(rank_order, args.microbatch), 1):
            batch = collate([rows[i] for i in group], encoding.eos, device)
            tokens += batch.ids.numel()
            step = index % accumulation == 0
            synchronization = (
                wrapped.no_sync()
                if isinstance(wrapped, DistributedDataParallel) and not step
                else nullcontext()
            )
            with synchronization:
                loss = wrapped(batch, thoughts)
                (loss / accumulation).backward()
            losses += loss.detach()
            if step:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        counts = torch.stack((losses, losses.new_tensor(tokens)))
        if distributed:
            dist.all_reduce(counts)
        train_seconds = perf_counter() - started
        rng = rng_state(device)
        random_states = [None] * world_size if rank == 0 else None
        if distributed:
            dist.gather_object(rng, random_states)
        else:
            random_states = [rng]

        if rank == 0:
            model.eval()
            count = sum(
                p.correct
                for p in predict(
                    model,
                    encoding,
                    recipe.task,
                    valid_rows,
                    valid_examples,
                    MAX_THOUGHTS if recipe.mode != "cot" else 0,
                    args.eval_batch,
                )
            )
            accuracy = count / len(valid_rows)
            record = {
                "epoch": epoch,
                "thoughts": thoughts,
                "train_loss": float(counts[0]) / (len(order) / args.microbatch),
                "validation_accuracy": accuracy,
                "padded_tokens": int(counts[1]),
                "training_seconds": train_seconds,
            }
            history.append(record)
            weights = {"model": model.state_dict(), "epoch": epoch, "provenance": provenance}
            if accuracy > best:
                best = accuracy
                save_state(output / "best.pt", weights)
            save_state(
                latest,
                {
                    **weights,
                    "optimizer": optimizer.state_dict(),
                    "curriculum": curriculum,
                    "best": best,
                    "history": history,
                    "random": random_states,
                },
            )
            save_json(output / "history.json", history)
            print(json.dumps(record), flush=True)
        if distributed:
            dist.barrier(device_ids=[local_rank])
    if distributed:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GPT-2 from a reproduction recipe")
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=os.getenv("DATA_ROOT"),
        required="DATA_ROOT" not in os.environ,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", default=os.getenv("BASE_MODEL", BASE_ID))
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--valid-limit", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if os.getenv("RANK", "0") == "0":
        with (args.output / ".train.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
