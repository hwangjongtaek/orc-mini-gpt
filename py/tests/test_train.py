import json
import subprocess
import sys
from hashlib import file_digest
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from minigpt import corpus as corpus_module
from minigpt import dataset as dataset_module
from minigpt import sizing, stage4, stage5, stage6, stage7, stage8
from minigpt import train as train_module
from minigpt.dataset import DatasetMismatch, load_dataset, write_dataset
from minigpt.generate import generate, temperature_picker
from minigpt.model import ModelConfig
from minigpt.tokenizer import BpeTokenizer
from minigpt.train import TrainConfig, fixed_windows, load, mean_loss, sample_batch, save, start, train

TOKENIZER = BpeTokenizer.train(["가나다라 가나다라 마바사 abc abc"] * 3, 270)
MODEL = ModelConfig(TOKENIZER.vocab_size, context=8, layers=1, heads=2, width=16, dropout=0.2)
TOKENS = torch.tensor(TOKENIZER.encode("가나다라 마바사 abc 가나다라 abc\n" * 30))


@pytest.fixture
def dataset_files(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    corpus = tmp_path / "documents.jsonl"
    corpus.write_bytes(b'{"path":"synthetic","text":"training document"}\n')
    monkeypatch.setattr(dataset_module, "DATA", folder)
    monkeypatch.setattr(dataset_module, "CORPUS", corpus)

    def prepare(training=TOKENS, validation=TOKENS):
        with corpus.open("rb") as source:
            write_dataset(file_digest(source, "sha256").hexdigest(), training.numpy(), validation.numpy(), TOKENIZER)
        return load_dataset()

    return prepare


def new_run(config, dataset):
    return start(MODEL, config, dataset.tokenizer, dataset_identity=dataset.identity)


def change_artifact(name):
    if name == "corpus":
        artifact = dataset_module.CORPUS
        artifact.write_bytes(artifact.read_bytes().replace(b"synthetic", b"alternate"))
    elif name == "merges":
        artifact = dataset_module.DATA / "merges.npy"
        merges = np.load(artifact)
        merges[0] = [ord("x"), ord("y")]
        np.save(artifact, merges)
    else:
        artifact = dataset_module.DATA / f"{name}.bin"
        tokens = np.fromfile(artifact, dtype=np.uint16)
        tokens[0] = (tokens[0] + 1) % TOKENIZER.end_id
        tokens.tofile(artifact)


def test_targets_are_the_inputs_shifted_by_one():
    x, y = sample_batch(torch.arange(100), 4, 8, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_fixed_windows_cover_complete_targets_once():
    windows = fixed_windows(torch.arange(36), 8)
    assert windows[:, 1:].flatten().tolist() == list(range(1, 33))


def test_training_lowers_the_loss(tmp_path, dataset_files):
    dataset = dataset_files()
    run = new_run(TrainConfig(steps=150, batch=8, warmup=10, evaluate_every=50), dataset)
    train(run, tmp_path, dataset)
    assert run.history[-1]["validation"] < run.history[0]["validation"] - 1.5


def test_a_resumed_run_equals_an_uninterrupted_run(tmp_path, dataset_files, monkeypatch):
    dataset = dataset_files()
    config = TrainConfig(steps=20, batch=4, warmup=5, evaluate_every=10)
    whole = new_run(config, dataset)
    train(whole, tmp_path / "whole", dataset)
    first = new_run(config, dataset)
    with monkeypatch.context() as clock:
        clock.setattr(train_module, "time", SimpleNamespace(perf_counter=lambda: float(first.step)))
        train(first, tmp_path / "split", dataset, max_seconds=5)
    resumed = load(tmp_path / "split" / "last.pt")
    assert resumed.step == 10
    train(resumed, tmp_path / "split", dataset)
    assert resumed.step == whole.step == 20
    for a, b in zip(whole.model.parameters(), resumed.model.parameters()):
        assert torch.equal(a, b)
    assert resumed.history == whole.history


def test_best_checkpoint_has_the_lowest_validation_loss(tmp_path, dataset_files):
    dataset = dataset_files(TOKENS[:60], TOKENS.flip(0))
    run = new_run(TrainConfig(steps=60, batch=4, warmup=5, evaluate_every=20), dataset)
    train(run, tmp_path, dataset)
    best = load(tmp_path / "best.pt")
    lowest = min(h["validation"] for h in run.history)
    assert mean_loss(best.model, fixed_windows(TOKENS.flip(0), 8)) == pytest.approx(lowest)


@pytest.mark.parametrize("artifact", ["corpus", "train", "validation", "merges"])
def test_resume_rejects_same_size_input_changes(tmp_path, dataset_files, artifact):
    dataset = dataset_files()
    run = new_run(TrainConfig(steps=2, batch=4, evaluate_every=1), dataset)
    train(run, tmp_path, dataset, max_seconds=0)
    checkpoint = tmp_path / "last.pt"
    original = checkpoint.read_bytes()
    change_artifact(artifact)
    with pytest.raises(DatasetMismatch, match=rf"(?i){artifact}.*stage4"):
        train(load(checkpoint), tmp_path, load_dataset())
    assert checkpoint.read_bytes() == original


@pytest.mark.parametrize("change, error", [("corpus", r"[Cc]orpus.*stage4"), ("manifest", r"manifest.*stage4")])
def test_fresh_run_requires_tokens_bound_to_current_corpus(tmp_path, dataset_files, monkeypatch, change, error):
    dataset_files()
    if change == "manifest":
        (dataset_module.DATA / "manifest.json").unlink()
    else:
        change_artifact(change)
    folder = tmp_path / "checkpoints"
    monkeypatch.setattr(train_module, "CHECKPOINTS", folder)
    monkeypatch.setattr(train_module, "write_result", lambda *_: None)
    monkeypatch.setattr(sys, "argv", [
        "train", "fresh", "--steps", "1", "--max-seconds", "0", "--context", "8",
        "--width", "16", "--heads", "2", "--layers", "1", "--output", "unused.json",
    ])
    with pytest.raises(DatasetMismatch, match=error):
        train_module.main()
    assert not (folder / "fresh").exists()


def test_retokenizing_replaces_the_manifest_not_the_checkpoint_identity(tmp_path, dataset_files, monkeypatch):
    old = dataset_files()
    run = new_run(TrainConfig(steps=1), old)
    checkpoint = tmp_path / "last.pt"
    save(run, checkpoint)

    corpus = dataset_module.CORPUS
    corpus.write_text(
        "\n".join(json.dumps({"path": str(i), "text": f"새로운 글 {i} " * 24}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(corpus_module, "CORPUS", corpus)
    monkeypatch.setattr(stage4, "write_result", lambda *_: None)
    stage4.main()
    retokenized = load_dataset()
    assert not torch.equal(retokenized.train, old.train)
    with pytest.raises(DatasetMismatch, match=r"Checkpoint dataset differs.*corpus"):
        load(checkpoint, retokenized.identity)


@pytest.mark.parametrize("entrypoint, artifact", [(sizing.main, "train"), (stage5.main, "validation")])
def test_pretraining_checks_reject_unmanifested_changes(dataset_files, entrypoint, artifact):
    dataset_files()
    change_artifact(artifact)
    with pytest.raises(DatasetMismatch, match=rf"{artifact}.*stage4"):
        entrypoint()


@pytest.mark.parametrize("stage, artifact", [(6, "validation"), (7, "train"), (8, "corpus")])
def test_evaluation_rejects_a_different_valid_dataset(tmp_path, dataset_files, monkeypatch, stage, artifact):
    dataset = dataset_files()
    run = new_run(TrainConfig(steps=1, batch=4), dataset)
    folder = tmp_path / "trial"
    train(run, folder, dataset)

    if artifact == "corpus":
        change_artifact("corpus")
        dataset_files()
    elif artifact == "train":
        latest = dataset_files(training=TOKENS.flip(0))
        save(new_run(run.config, latest), folder / "best.pt")
    else:
        dataset_files(validation=TOKENS.flip(0))

    with pytest.raises(DatasetMismatch, match=rf"Checkpoint dataset differs.*{artifact}"):
        if stage == 6:
            monkeypatch.setattr(stage6, "CHECKPOINTS", tmp_path)
            stage6.main("trial")
        elif stage == 7:
            monkeypatch.setattr(stage7, "CHECKPOINTS", tmp_path)
            stage7.main("trial")
        else:
            stage8.main(folder / "best.pt", "trial.json")


def test_a_new_process_generates_the_same_text_from_a_legacy_checkpoint(tmp_path, dataset_files):
    dataset = dataset_files()
    run = new_run(TrainConfig(steps=30, batch=4, warmup=5, evaluate_every=30), dataset)
    train(run, tmp_path, dataset)
    checkpoint = tmp_path / "last.pt"
    saved = torch.load(checkpoint, weights_only=True)
    del saved["dataset_identity"]
    torch.save(saved, checkpoint)
    with pytest.raises(DatasetMismatch, match=r"Legacy.*new run name"):
        load(checkpoint, dataset.identity)
    with pytest.raises(DatasetMismatch, match=r"Legacy.*new run name"):
        train(load(checkpoint), tmp_path, dataset)
    prompt = TOKENIZER.encode("가나")
    here = [generate(run.model, prompt, 20, temperature_picker(1.0, seed)) for seed in (1, 1, 2)]
    script = (
        "import sys, pathlib; from minigpt.train import load; from minigpt.generate import generate, temperature_picker;"
        "run = load(pathlib.Path(sys.argv[1])); print(generate(run.model, run.tokenizer.encode('가나'), 20, temperature_picker(1.0, 1)))"
    )
    there = subprocess.run([sys.executable, "-c", script, str(tmp_path / "last.pt")], capture_output=True, text=True, check=True).stdout
    assert here[0] == here[1] != here[2]
    assert there.strip() == str(here[0])
