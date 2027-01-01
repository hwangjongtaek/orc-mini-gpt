import argparse
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from .dataset import Dataset, DatasetIdentity, load_dataset, require_dataset
from .generate import generate, temperature_picker
from .model import MiniGpt, ModelConfig
from .results import CHECKPOINTS, environment, write_result
from .tokenizer import BpeTokenizer

PROMPT = "이 글에서는"


@dataclass(frozen=True)
class TrainConfig:
    steps: int
    batch: int = 32
    learning_rate: float = 1e-3
    final_learning_rate: float = 1e-4
    warmup: int = 200
    weight_decay: float = 0.1
    clip: float = 1.0
    evaluate_every: int = 250
    seed: int = 1
    data_share: float = 1.0
    sample_steps: tuple[int, ...] = ()


@dataclass
class Run:
    model: MiniGpt
    optimizer: torch.optim.Optimizer
    config: TrainConfig
    tokenizer: BpeTokenizer
    batches: torch.Generator
    dataset_identity: DatasetIdentity | None = None
    step: int = 0
    history: list[dict] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)


def learning_rate(step: int, config: TrainConfig) -> float:
    if step < config.warmup:
        return config.learning_rate * (step + 1) / config.warmup
    progress = (step - config.warmup) / max(1, config.steps - config.warmup)
    return config.final_learning_rate + (config.learning_rate - config.final_learning_rate) * (1 + math.cos(math.pi * progress)) / 2


def sample_batch(tokens: Tensor, batch: int, context: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    starts = torch.randint(len(tokens) - context, (batch, 1), generator=generator)
    windows = tokens[starts + torch.arange(context + 1)]
    return windows[:, :-1], windows[:, 1:]


def fixed_windows(tokens: Tensor, context: int, count: int | None = None) -> Tensor:
    """Non-overlapping target windows. Excludes the first token and any incomplete tail."""
    windows = tokens[: (len(tokens) - 1) // context * context + 1].unfold(0, context + 1, context)
    return windows if count is None else windows[torch.linspace(0, len(windows) - 1, count).long()]


@torch.no_grad()
def mean_loss(model: MiniGpt, windows: Tensor, batch: int = 64) -> float:
    training = model.training
    model.eval()
    total = sum(model.loss(w[:, :-1], w[:, 1:]).item() * len(w) for w in windows.split(batch))
    model.train(training)
    return total / len(windows)


def start(
    model_config: ModelConfig, config: TrainConfig, tokenizer: BpeTokenizer, *, dataset_identity: DatasetIdentity | None = None
) -> Run:
    torch.manual_seed(config.seed)
    model = MiniGpt(model_config)
    decayed = [p for p in model.parameters() if p.dim() > 1]
    others = [p for p in model.parameters() if p.dim() <= 1]
    optimizer = torch.optim.AdamW([{"params": decayed, "weight_decay": config.weight_decay}, {"params": others, "weight_decay": 0.0}], lr=config.learning_rate, betas=(0.9, 0.95))
    return Run(model, optimizer, config, tokenizer, torch.Generator().manual_seed(config.seed), dataset_identity)


def save(run: Run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model_config": asdict(run.model.config), "train_config": asdict(run.config), "merges": run.tokenizer.merges,
        "dataset_identity": asdict(run.dataset_identity) if run.dataset_identity is not None else None,
        "model": run.model.state_dict(), "optimizer": run.optimizer.state_dict(),
        "batches": run.batches.get_state(), "random": torch.get_rng_state(),
        "step": run.step, "history": run.history, "samples": run.samples, "segments": run.segments,
    }, temporary)
    os.replace(temporary, path)


def load(path: Path, expected: DatasetIdentity | None = None) -> Run:
    """Load a self-contained checkpoint. Require matching inputs when mixing in external data."""
    saved = torch.load(path, weights_only=True)
    raw_identity = saved.get("dataset_identity")
    identity = DatasetIdentity(**raw_identity) if raw_identity is not None else None
    if expected is not None:
        require_dataset(identity, expected)
    run = start(
        ModelConfig(**saved["model_config"]), TrainConfig(**saved["train_config"]),
        BpeTokenizer(saved["merges"]), dataset_identity=identity,
    )
    run.model.load_state_dict(saved["model"])
    run.optimizer.load_state_dict(saved["optimizer"])
    run.batches.set_state(saved["batches"])
    torch.set_rng_state(saved["random"])
    run.step, run.history, run.samples, run.segments = saved["step"], saved["history"], saved["samples"], saved["segments"]
    return run


def train_step(run: Run, tokens: Tensor) -> float:
    for group in run.optimizer.param_groups:
        group["lr"] = learning_rate(run.step, run.config)
    x, y = sample_batch(tokens, run.config.batch, run.model.config.context, run.batches)
    loss = run.model.loss(x, y)
    run.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(run.model.parameters(), run.config.clip)
    run.optimizer.step()
    run.step += 1
    return loss.item()


def train(run: Run, folder: Path, dataset: Dataset, max_seconds: float = math.inf) -> None:
    """Train up to config.steps. The soft time limit is checked after evaluations."""
    require_dataset(run.dataset_identity, dataset.identity)
    if run.step or run.segments:
        print(f"resuming {folder.name} at step {run.step}")
    config, context = run.config, run.model.config.context
    tokens = dataset.training_prefix(config.data_share)
    validation = fixed_windows(dataset.validation, context)
    training = fixed_windows(tokens, context, min(len(validation), (len(tokens) - 1) // context))
    run.model.train()
    batch_losses: list[float] = []
    segment = {"fromStep": run.step, "startLoad": os.getloadavg()[0], "stepSeconds": 0.0, "evaluationSeconds": 0.0}
    began = time.perf_counter()

    if run.step >= config.steps:
        return
    while True:
        evaluated = bool(run.history) and run.history[-1]["step"] == run.step
        if not evaluated and (run.step % config.evaluate_every == 0 or run.step == config.steps):
            clock = time.perf_counter()
            row = {"step": run.step, "train": mean_loss(run.model, training), "validation": mean_loss(run.model, validation)}
            if batch_losses:
                row["batchMean"] = sum(batch_losses) / len(batch_losses)
            if run.step in config.sample_steps:
                ids = generate(run.model, run.tokenizer.encode(PROMPT), 80, temperature_picker(0.8, seed=1))
                run.samples.append({"step": run.step, "prompt": PROMPT, "text": run.tokenizer.decode(ids)})
            best = min((h["validation"] for h in run.history), default=math.inf)
            run.history.append(row)
            batch_losses.clear()
            if row["validation"] < best:
                save(run, folder / "best.pt")
            segment["evaluationSeconds"] += time.perf_counter() - clock
            print(f"step {run.step:6d}  train {row['train']:.4f}  validation {row['validation']:.4f}  {time.perf_counter() - began:7.1f}s", flush=True)
            if run.step >= config.steps or time.perf_counter() - began > max_seconds:
                break
        clock = time.perf_counter()
        batch_losses.append(train_step(run, tokens))
        segment["stepSeconds"] += time.perf_counter() - clock

    segment |= {"toStep": run.step, "endLoad": os.getloadavg()[0], "totalSeconds": time.perf_counter() - began}
    run.segments.append(segment)
    save(run, folder / "last.pt")


def summary(run: Run) -> dict:
    return {
        "modelConfig": asdict(run.model.config), "trainConfig": asdict(run.config), "parameters": run.model.parameter_count(),
        "environment": environment(), "segments": run.segments, "history": run.history, "samples": run.samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a mini GPT, or go on from checkpoints/<name>/last.pt")
    parser.add_argument("name")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--data-share", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-seconds", type=float, default=1300, help="soft time limit, checked after evaluations")
    parser.add_argument("--output", required=True, help="result file under results/")
    args = parser.parse_args()

    folder = CHECKPOINTS / args.name
    dataset = load_dataset()
    if (folder / "last.pt").exists():
        run = load(folder / "last.pt")
    else:
        model_config = ModelConfig(dataset.tokenizer.vocab_size, args.context, args.layers, args.heads, args.width, args.dropout)
        samples = (0, args.steps // 20 // 250 * 250, args.steps // 4 // 250 * 250, args.steps)
        config = TrainConfig(args.steps, seed=args.seed, data_share=args.data_share, sample_steps=samples)
        run = start(model_config, config, dataset.tokenizer, dataset_identity=dataset.identity)
    train(run, folder, dataset, args.max_seconds)
    write_result(args.output, summary(run))


if __name__ == "__main__":
    main()
