"""Compares the checkpoint with the lowest validation loss to the last one. Run after `python -m minigpt.train main`."""
import statistics
import time

from .generate import generate, temperature_picker
from .model import ModelConfig
from .results import CHECKPOINTS, environment, write_result
from .text_metrics import ngrams, share_found
from .train import TrainConfig, load, load_tokenizer, load_tokens, start, train_step

PROMPTS = ["이 글에서는", "파이썬의 GIL은", "데이터 파이프라인", "에이전트가", "간달프는", "The model"]
SEEDS = [1, 2, 3, 4, 5]
TOKENS = 120
COPY = 10


def dropout_step_times(steps: int = 40, skipped: int = 5) -> list[dict]:
    """Alternates the two models so that other load on the machine hits both."""
    tokens, tokenizer = load_tokens("train"), load_tokenizer()
    runs = {rate: start(ModelConfig(tokenizer.vocab_size, dropout=rate), TrainConfig(steps), tokenizer) for rate in (0.0, 0.2)}
    times = {rate: [] for rate in runs}
    for _ in range(steps + skipped):
        for rate, run in runs.items():
            clock = time.perf_counter()
            train_step(run, tokens)
            times[rate].append((time.perf_counter() - clock) * 1000)
    return [{"dropout": rate, "steps": steps, "medianMilliseconds": statistics.median(ms[skipped:]), "minMilliseconds": min(ms[skipped:]), "maxMilliseconds": max(ms[skipped:])}
            for rate, ms in times.items()]


def main() -> None:
    known = set(ngrams(load_tokens("train").tolist(), COPY))
    rows = []
    for name in ("best", "last"):
        run = load(CHECKPOINTS / "main" / f"{name}.pt")
        texts = [[generate(run.model, run.tokenizer.encode(p), TOKENS, temperature_picker(0.8, seed)) for seed in SEEDS] for p in PROMPTS]
        everything = [ids for group in texts for ids in group]
        rows.append({
            "name": name, "step": run.step, "copied10": sum(share_found(ngrams(ids, COPY), known) for ids in everything) / len(everything),
            "samples": [run.tokenizer.decode(group[0]) for group in texts],
        })
    write_result("stage7/checkpoints.json", {
        "environment": environment(), "prompts": PROMPTS, "seeds": SEEDS, "temperature": 0.8, "tokens": TOKENS, "copyLength": COPY, "rows": rows,
        "dropoutStepTimes": dropout_step_times(),
    })


if __name__ == "__main__":
    main()
