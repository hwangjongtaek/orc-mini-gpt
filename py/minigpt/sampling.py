from dataclasses import dataclass

import torch
from torch import Tensor

from .generate import Picker


@dataclass(frozen=True)
class Sampling:
    """temperature 0 means greedy. top_k and top_p cut the distribution that temperature has already reshaped."""

    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None

    def probabilities(self, logits: Tensor) -> Tensor:
        if self.temperature == 0:
            return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        probabilities = (logits / self.temperature).softmax(-1)
        ordered, ids = probabilities.sort(descending=True)
        keep = torch.ones_like(ordered, dtype=torch.bool)
        if self.top_k is not None:
            keep[self.top_k :] = False
        if self.top_p is not None:
            keep &= ordered.cumsum(-1) - ordered < self.top_p
        kept = torch.zeros_like(probabilities).scatter_(-1, ids, ordered * keep)
        return kept / kept.sum()

    def picker(self, seed: int) -> Picker:
        generator = torch.Generator().manual_seed(seed)
        return lambda logits: int(torch.multinomial(self.probabilities(logits), 1, generator=generator))
