"""Compares the checkpoint with the lowest validation loss to the last one. Run after `python -m minigpt.train main`."""
import statistics
import sys
import time

from .dataset import Dataset, load_dataset
from .generate import generate, temperature_picker
from .model import ModelConfig
from .results import CHECKPOINTS, environment, write_result
from .text_metrics import ngrams, token_documents, within_document_match
from .train import TrainConfig, load, start, train_step

PROMPTS = ["이 글에서는", "파이썬의 GIL은", "데이터 파이프라인", "에이전트가", "간달프는", "The model"]
SEEDS = [1, 2, 3, 4, 5]
TOKENS = 120
COPY = 10


def dropout_step_times(dataset: Dataset, steps: int = 40, skipped: int = 5) -> list[dict]:
    """Alternates the two models so that other load on the machine hits both."""
    tokens, tokenizer = dataset.train, dataset.tokenizer
    runs = {rate: start(ModelConfig(tokenizer.vocab_size, dropout=rate), TrainConfig(steps), tokenizer) for rate in (0.0, 0.2)}
    times = {rate: [] for rate in runs}
    for _ in range(steps + skipped):
        for rate, run in runs.items():
            clock = time.perf_counter()
            train_step(run, tokens)
            times[rate].append((time.perf_counter() - clock) * 1000)
    return [{"dropout": rate, "steps": steps, "medianMilliseconds": statistics.median(ms[skipped:]), "minMilliseconds": min(ms[skipped:]), "maxMilliseconds": max(ms[skipped:])}
            for rate, ms in times.items()]


def main(name: str = "main") -> None:
    dataset = load_dataset()
    checkpoints = {kind: load(CHECKPOINTS / name / f"{kind}.pt", dataset.identity) for kind in ("best", "last")}
    known_by_length: dict[int, set[tuple[int, ...]]] = {}
    rows = []
    for kind, run in checkpoints.items():
        end_id = run.tokenizer.end_id
        prefix = dataset.training_prefix(run.config.data_share)
        if len(prefix) not in known_by_length:
            known_by_length[len(prefix)] = {gram for part in token_documents(prefix.tolist(), end_id) for gram in ngrams(part, COPY)}
        known = known_by_length[len(prefix)]
        texts = [[generate(run.model, run.tokenizer.encode(p), TOKENS, temperature_picker(0.8, seed)) for seed in SEEDS] for p in PROMPTS]
        everything = [ids for group in texts for ids in group]
        rows.append({
            "name": kind, "step": run.step,
            "withinDocumentTokenMatch10": statistics.mean(within_document_match(ids, end_id, COPY, known) for ids in everything),
            "samples": [run.tokenizer.decode(group[0]) for group in texts],
        })
    output = "stage7/checkpoints.json" if name == "main" else f"stage7/{name}-checkpoints.json"
    write_result(output, {
        "environment": environment(), "prompts": PROMPTS, "seeds": SEEDS, "temperature": 0.8, "tokens": TOKENS,
        "tokenMatchLength": COPY, "rows": rows, "dropoutStepTimes": dropout_step_times(dataset),
    })


if __name__ == "__main__":
    main(*sys.argv[1:])
