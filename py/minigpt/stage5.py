import math
from dataclasses import asdict

import torch
from torch.nn import functional as F

from .dataset import load_token_data
from .model import CausalSelfAttention, MiniGpt, ModelConfig, single_head_attention
from .results import environment, write_result
from .train import fixed_windows

SENTENCE = "어텐션은 앞 토큰을 보고 다음 토큰을 예측합니다."


def main() -> None:
    tokenizer, validation = load_token_data("validation")
    windows = fixed_windows(validation, 128, 64)
    x, y = windows[:, :-1], windows[:, 1:]
    config = ModelConfig(tokenizer.vocab_size)
    uniform = math.log(config.vocab_size)

    initial = []
    for seed in range(5):
        torch.manual_seed(seed)
        with torch.no_grad():
            initial.append({"seed": seed, "loss": MiniGpt(config).loss(x, y).item()})

    torch.manual_seed(0)
    default_init = MiniGpt(config)
    for module in default_init.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            module.reset_parameters()
    with torch.no_grad():
        default_loss = default_init.loss(x, y).item()

    torch.manual_seed(0)
    model = MiniGpt(config).eval()
    with torch.no_grad():
        logits = model(x)
        changed = x.clone()
        changed[:, 64] = (changed[:, 64] + 1) % config.vocab_size
        difference = (model(changed) - logits).abs().amax(dim=(0, 2))
    ids = torch.tensor([tokenizer.encode(SENTENCE)])
    weights = model.attention_maps(ids)[0][0, 0]

    d = 8
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randn(4, d, generator=generator)
    w_q, w_k, w_v = torch.randn(3, d, d, generator=generator)
    by_matrix = single_head_attention(tokens, w_q, w_k, w_v)
    by_loop = torch.zeros(4, d)
    for t in range(4):
        q = tokens[t] @ w_q
        scores = torch.stack([q @ (tokens[s] @ w_k) / math.sqrt(d) for s in range(t + 1)])
        by_loop[t] = sum(p * (tokens[s] @ w_v) for s, p in enumerate(scores.softmax(0)))

    scaling = []
    for width in (16, 64, 256):
        q, k = torch.randn(2, 1000, 16, width, generator=generator)
        raw = q @ k.transpose(-2, -1)
        scaling.append({
            "width": width, "scoreStd": raw.std().item(), "scaledStd": (raw / math.sqrt(width)).std().item(),
            "maxWeight": raw.softmax(-1).amax(-1).mean().item(), "scaledMaxWeight": (raw / math.sqrt(width)).softmax(-1).amax(-1).mean().item(),
        })

    attention = CausalSelfAttention(config).eval()
    sample = torch.randn(8, 128, config.width, generator=generator)
    with torch.no_grad():
        q, k, v = attention.project(sample)
        fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        explicit = attention.weights(sample) @ v

    parts = {
        "token_embedding": model.token_embedding, "position_embedding": model.position_embedding,
        "attention": [b.attention for b in model.blocks], "feed_forward": [b.feed_forward for b in model.blocks],
    }
    counts = {name: sum(p.numel() for m in (part if isinstance(part, list) else [part]) for p in m.parameters()) for name, part in parts.items()}
    counts["layer_norm"] = model.parameter_count() - sum(counts.values())

    write_result("stage5/results.json", {
        "environment": environment(),
        "config": asdict(config),
        "parameters": {"total": model.parameter_count(), **counts},
        "logitsShape": list(logits.shape), "inputShape": list(x.shape),
        "initialLoss": {"uniform": uniform, "bySeed": initial, "pytorchDefaultInit": default_loss},
        "causality": {
            "changedPosition": 64, "maxPastDifference": difference[:64].max().item(),
            "maxDifferenceAtPosition": difference[64].item(), "maxFutureDifference": difference[65:].max().item(),
        },
        "matrixVersusLoop": (by_matrix - by_loop).abs().max().item(),
        "fusedVersusExplicit": (fused - explicit).abs().max().item(),
        "scaling": scaling,
        "attention": {"tokens": [tokenizer.bytes[i].decode("utf-8", errors="replace") for i in ids[0].tolist()], "weights": [[round(w, 4) for w in row] for row in weights.tolist()]},
    })


if __name__ == "__main__":
    main()
