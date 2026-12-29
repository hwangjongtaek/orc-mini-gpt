"""Times a few model sizes so that the main run can be sized before it starts."""
import statistics
import time

import torch

from .model import ModelConfig
from .results import environment, write_result
from .train import TrainConfig, load_tokenizer, load_tokens, start, train_step

SIZES = [(2, 4, 128, 128), (4, 4, 192, 128), (4, 4, 256, 128), (6, 6, 384, 128), (4, 4, 192, 256)]


def main() -> None:
    tokenizer, tokens = load_tokenizer(), load_tokens("train")
    rows = []
    for threads in (4, 8):
        torch.set_num_threads(threads)
        for layers, heads, width, context in SIZES:
            run = start(ModelConfig(tokenizer.vocab_size, context, layers, heads, width), TrainConfig(steps=1000), tokenizer)
            seconds = []
            for _ in range(30):
                began = time.perf_counter()
                train_step(run, tokens)
                seconds.append(time.perf_counter() - began)
            measured = [s * 1000 for s in seconds[5:]]
            rows.append({
                "threads": threads, "layers": layers, "heads": heads, "width": width, "context": context, "parameters": run.model.parameter_count(),
                "medianMilliseconds": statistics.median(measured), "minMilliseconds": min(measured), "maxMilliseconds": max(measured), "steps": len(measured),
            })
            print(rows[-1], flush=True)
    write_result("stage6/sizing.json", {"environment": environment(), "batch": 32, "rows": rows})


if __name__ == "__main__":
    main()
