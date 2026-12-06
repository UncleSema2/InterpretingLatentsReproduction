from collections.abc import Callable
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2LMHeadModel
from transformers.cache_utils import DynamicCache

from reproduction.data import IGNORE, Batch, Encoding, Mode

Transform = Callable[[torch.Tensor, int], torch.Tensor]


class Reasoner(nn.Module):
    def __init__(self, lm: GPT2LMHeadModel, mode: Mode, encoding: Encoding):
        super().__init__()
        self.lm = lm
        self.mode = mode
        self.slot = encoding.slot
        if mode == "cot":
            return
        original_size = lm.config.vocab_size
        lm.resize_token_embeddings(len(encoding.tokenizer), mean_resizing=False)
        with torch.no_grad():
            weights = lm.transformer.wte.weight
            reference = weights[encoding.tokens("<<")[0]]
            weights[original_size:].copy_(reference.expand_as(weights[original_size:]))
        if mode == "pat":
            self.pause = nn.Parameter(weights[self.slot].detach().clone())

    def segment(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor,
        positions: torch.Tensor,
        cache: DynamicCache | None,
    ) -> torch.Tensor:
        result = self.lm.transformer(
            inputs_embeds=hidden,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=cache is not None,
        )
        return cast(torch.Tensor, result.last_hidden_state)

    def states(
        self,
        batch: Batch,
        thoughts: int,
        transform: Transform | None = None,
        cache: DynamicCache | None = None,
    ) -> torch.Tensor:
        embeds = self.lm.transformer.wte(batch.ids)
        if self.mode == "pat":
            embeds = torch.where((batch.ids == self.slot).unsqueeze(-1), self.pause, embeds)
        if self.mode != "coconut" or thoughts == 0:
            return self.segment(embeds, batch.mask, batch.positions, cache)

        if cache is None:
            cache = DynamicCache(config=self.lm.config)
        first_slot = batch.prefix_length - thoughts - 1
        prefix = self.segment(
            embeds[:, :first_slot],
            batch.mask[:, :first_slot],
            batch.positions[:, :first_slot],
            cache,
        )
        outputs = [prefix]
        state = prefix[:, -1:]
        for step in range(thoughts):
            if transform is not None:
                state = transform(state, step)
            slot = first_slot + step
            state = self.segment(
                state,
                batch.mask[:, : slot + 1],
                batch.positions[:, slot : slot + 1],
                cache,
            )
            outputs.append(state)
        outputs.append(
            self.segment(
                embeds[:, first_slot + thoughts :],
                batch.mask,
                batch.positions[:, first_slot + thoughts :],
                cache,
            )
        )
        return torch.cat(outputs, dim=1)

    def gold_losses(
        self, batch: Batch, thoughts: int, transform: Transform | None = None
    ) -> torch.Tensor:
        states = self.states(batch, thoughts, transform)
        labels = batch.labels[:, 1:]
        active = labels != IGNORE
        logits = self.lm.lm_head(states[:, :-1][active])
        values = F.cross_entropy(logits.float(), labels[active], reduction="none")
        return torch.zeros_like(labels, dtype=values.dtype).masked_scatter(active, values)

    def forward(self, batch: Batch, thoughts: int) -> torch.Tensor:
        return self.gold_losses(batch, thoughts).sum() / (batch.labels != IGNORE).sum()

    @torch.no_grad()
    def generate_tokens(
        self,
        batch: Batch,
        thoughts: int,
        eos: int,
        limit: int,
        transform: Transform | None = None,
    ) -> list[list[int]]:
        cache = DynamicCache(config=self.lm.config)
        states = self.states(batch, thoughts, transform, cache)
        state = states[:, -1:]
        mask = batch.mask
        positions = batch.positions[:, -1:]
        finished = torch.zeros_like(mask[:, 0], dtype=torch.bool)
        generated = []
        limit = min(limit, self.lm.config.n_positions - mask.size(1))
        for _ in range(limit):
            token = self.lm.lm_head(state).argmax(-1)
            token = token.masked_fill(finished[:, None], eos)
            generated.append(token)
            finished |= token[:, 0] == eos
            if bool(finished.all()):
                break
            mask = F.pad(mask, (0, 1), value=1)
            positions = positions + 1
            cache_input = self.lm.transformer.wte(token)
            state = self.segment(cache_input, mask, positions, cache)
        if not generated:
            return [[] for _ in batch.ids]
        return torch.cat(generated, dim=1).tolist()
