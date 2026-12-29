from collections.abc import Callable

import torch
from torch import Tensor

from .model import MiniGpt

Picker = Callable[[Tensor], int]


def temperature_picker(temperature: float, seed: int) -> Picker:
    generator = torch.Generator().manual_seed(seed)
    return lambda logits: int(torch.multinomial((logits / temperature).softmax(-1), 1, generator=generator))


@torch.no_grad()
def generate(model: MiniGpt, prompt: list[int], count: int, pick: Picker, end_id: int | None = None) -> list[int]:
    """Appends one token at a time. Only the last `context` tokens are visible to the model."""
    training = model.training
    model.eval()
    ids = list(prompt)
    for _ in range(count):
        logits = model(torch.tensor([ids[-model.config.context :]]))[0, -1]
        ids.append(pick(logits))
        if ids[-1] == end_id:
            break
    model.train(training)
    return ids[len(prompt) :]
