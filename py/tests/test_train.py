import subprocess
import sys

import pytest
import torch

from minigpt.generate import generate, temperature_picker
from minigpt.model import ModelConfig
from minigpt.tokenizer import BpeTokenizer
from minigpt.train import TrainConfig, fixed_windows, load, mean_loss, sample_batch, save, start, train

TOKENIZER = BpeTokenizer.train(["가나다라 가나다라 마바사 abc abc"] * 3, 270)
MODEL = ModelConfig(TOKENIZER.vocab_size, context=8, layers=1, heads=2, width=16, dropout=0.2)
TOKENS = torch.tensor(TOKENIZER.encode("가나다라 마바사 abc 가나다라 abc\n" * 30))


def test_targets_are_the_inputs_shifted_by_one():
    x, y = sample_batch(torch.arange(100), 4, 8, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_fixed_windows_cover_every_target_once():
    windows = fixed_windows(torch.arange(33), 8)
    assert windows[:, 1:].flatten().tolist() == list(range(1, 33))


def test_training_lowers_the_loss(tmp_path):
    run = start(MODEL, TrainConfig(steps=150, batch=8, warmup=10, evaluate_every=50), TOKENIZER)
    train(run, tmp_path, TOKENS, TOKENS)
    assert run.history[-1]["validation"] < run.history[0]["validation"] - 1.5


def test_a_resumed_run_equals_an_uninterrupted_run(tmp_path):
    config = TrainConfig(steps=20, batch=4, warmup=5, evaluate_every=10)
    whole = start(MODEL, config, TOKENIZER)
    train(whole, tmp_path / "whole", TOKENS, TOKENS)
    first = start(MODEL, config, TOKENIZER)
    train(first, tmp_path / "split", TOKENS, TOKENS, max_seconds=0)
    assert first.step == 0
    resumed = load(tmp_path / "split" / "last.pt")
    train(resumed, tmp_path / "split", TOKENS, TOKENS)
    for a, b in zip(whole.model.parameters(), resumed.model.parameters()):
        assert torch.equal(a, b)
    assert resumed.history == whole.history


def test_best_checkpoint_has_the_lowest_validation_loss(tmp_path):
    run = start(MODEL, TrainConfig(steps=60, batch=4, warmup=5, evaluate_every=20), TOKENIZER)
    train(run, tmp_path, TOKENS[:60], TOKENS.flip(0))
    best = load(tmp_path / "best.pt")
    lowest = min(h["validation"] for h in run.history)
    assert mean_loss(best.model, fixed_windows(TOKENS.flip(0), 8)) == pytest.approx(lowest)


def test_a_new_process_generates_the_same_text(tmp_path):
    run = start(MODEL, TrainConfig(steps=30, batch=4, warmup=5, evaluate_every=30), TOKENIZER)
    train(run, tmp_path, TOKENS, TOKENS)
    prompt = TOKENIZER.encode("가나")
    here = [generate(run.model, prompt, 20, temperature_picker(1.0, seed)) for seed in (1, 1, 2)]
    script = (
        "import sys, pathlib; from minigpt.train import load; from minigpt.generate import generate, temperature_picker;"
        "run = load(pathlib.Path(sys.argv[1])); print(generate(run.model, run.tokenizer.encode('가나'), 20, temperature_picker(1.0, 1)))"
    )
    there = subprocess.run([sys.executable, "-c", script, str(tmp_path / "last.pt")], capture_output=True, text=True, check=True).stdout
    assert here[0] == here[1] != here[2]
    assert there.strip() == str(here[0])
