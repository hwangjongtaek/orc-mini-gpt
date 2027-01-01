"""Checks what a saved model needs to come back unchanged. Run after `python -m minigpt.train main`."""
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .dataset import DatasetIdentity, load_dataset
from .generate import generate, temperature_picker
from .model import MiniGpt
from .results import CHECKPOINTS, environment, write_result
from .stage5 import SENTENCE
from .train import Run, fixed_windows, load, mean_loss

CHECKPOINT = CHECKPOINTS / "main" / "last.pt"
PROMPT = "이 글에서는"
SEEDS = [1, 2, 3]


def _sample(run: Run) -> list[list[int]]:
    prompt = run.tokenizer.encode(PROMPT)
    return [generate(run.model, prompt, 100, temperature_picker(0.8, seed)) for seed in SEEDS]


def generated(checkpoint: Path = CHECKPOINT, expected: DatasetIdentity | None = None) -> list[list[int]]:
    return _sample(load(checkpoint, expected))


def in_new_process(checkpoint: Path, expected: DatasetIdentity) -> list[list[int]]:
    script = (
        "import json, sys; from pathlib import Path; from minigpt.dataset import DatasetIdentity;"
        "from minigpt.stage6 import generated;"
        "print(json.dumps(generated(Path(sys.argv[1]), DatasetIdentity(**json.loads(sys.argv[2])))))"
    )
    command = [sys.executable, "-c", script, str(checkpoint), json.dumps(asdict(expected))]
    return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


def main(name: str = "main") -> None:
    checkpoint = CHECKPOINTS / name / "last.pt"
    dataset = load_dataset()
    run = load(checkpoint, dataset.identity)
    here = _sample(run)
    first, second = (in_new_process(checkpoint, dataset.identity) for _ in range(2))
    windows = fixed_windows(dataset.validation, run.model.config.context)

    wrong_heads = []
    for heads in (run.model.config.heads, 1, 2, 8):
        model = MiniGpt(replace(run.model.config, heads=heads))
        model.load_state_dict(run.model.state_dict())
        wrong_heads.append({"heads": heads, "validationLoss": mean_loss(model, windows)})

    smaller = run.tokenizer.truncated(2048)
    errors = {}
    for change in ({"context": 64}, {"layers": 3}, {"vocab_size": 2048}):
        try:
            MiniGpt(replace(run.model.config, **change)).load_state_dict(run.model.state_dict())
            errors[str(change)] = None
        except RuntimeError as error:
            errors[str(change)] = str(error).splitlines()[1].strip()

    ids = torch.tensor([run.tokenizer.encode(SENTENCE)])
    maps = run.model.eval().attention_maps(ids)
    output = "stage6/reload.json" if name == "main" else f"stage6/{name}-reload.json"
    write_result(output, {
        "environment": environment(), "prompt": PROMPT, "seeds": SEEDS, "temperature": 0.8, "tokens": 100,
        "firstProcessEqualsThis": first == here, "secondProcessEqualsThis": second == here,
        "seedsDiffer": len({tuple(ids) for ids in here}) == len(SEEDS),
        "texts": [run.tokenizer.decode(ids) for ids in here],
        "wrongHeads": wrong_heads, "loadErrors": errors,
        "smallerVocabularyDecoding": smaller.decode([min(i, smaller.end_id) for i in here[0][:30]]),
        "correctDecoding": run.tokenizer.decode(here[0][:30]),
        "attention": {
            "tokens": [run.tokenizer.bytes[i].decode("utf-8", errors="replace") for i in ids[0].tolist()],
            "weights": [[[[round(w, 3) for w in row] for row in head] for head in layer[0].tolist()] for layer in maps],
        },
    })


if __name__ == "__main__":
    main(*sys.argv[1:])
