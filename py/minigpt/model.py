import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context: int = 128
    layers: int = 4
    heads: int = 4
    width: int = 192
    dropout: float = 0.0


def causal_mask(length: int) -> Tensor:
    """True where position (row) may look at position (column): itself and everything before it."""
    return torch.ones(length, length, dtype=torch.bool).tril()


def attention_weights(q: Tensor, k: Tensor) -> Tensor:
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    return scores.masked_fill(~causal_mask(q.size(-2)), -torch.inf).softmax(dim=-1)


def single_head_attention(x: Tensor, w_q: Tensor, w_k: Tensor, w_v: Tensor) -> Tensor:
    """x is (time, width) and each weight matrix is (width, head width)."""
    return attention_weights(x @ w_q, x @ w_k) @ (x @ w_v)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.width % config.heads:
            raise ValueError("width must be divisible by heads")
        self.heads = config.heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.out = nn.Linear(config.width, config.width)

    def project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, time, width = x.shape
        q, k, v = self.qkv(x).view(batch, time, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        return q, k, v

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.project(x)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.out(mixed.transpose(1, 2).flatten(2))

    def weights(self, x: Tensor) -> Tensor:
        q, k, _ = self.project(x)
        return attention_weights(q, k)


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.width)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.width)
        self.feed_forward = nn.Sequential(nn.Linear(config.width, 4 * config.width), nn.GELU(), nn.Linear(4 * config.width, config.width))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.dropout(self.attention(self.attention_norm(x)))
        return x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))


class MiniGpt(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context, config.width)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.apply(self._initialize)
        for block in self.blocks:
            for layer in (block.attention.out, block.feed_forward[2]):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * config.layers))

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def embed(self, ids: Tensor) -> Tensor:
        time = ids.size(1)
        if time > self.config.context:
            raise ValueError(f"{time} tokens do not fit in a context of {self.config.context}")
        return self.dropout(self.token_embedding(ids) + self.position_embedding(torch.arange(time)))

    def forward(self, ids: Tensor) -> Tensor:
        """(batch, time) token ids to (batch, time, vocabulary) logits. The output layer reuses the token embedding."""
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return F.linear(self.norm(x), self.token_embedding.weight)

    def loss(self, ids: Tensor, targets: Tensor) -> Tensor:
        return F.cross_entropy(self(ids).flatten(0, 1), targets.flatten())

    @torch.no_grad()
    def attention_maps(self, ids: Tensor) -> list[Tensor]:
        """One (batch, heads, time, time) tensor of attention weights per layer."""
        x, maps = self.embed(ids), []
        for block in self.blocks:
            maps.append(block.attention.weights(block.attention_norm(x)))
            x = block(x)
        return maps

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
