import json
from dataclasses import asdict, dataclass, fields
from hashlib import file_digest, sha256
from io import BytesIO
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from .results import CORPUS, DATA
from .tokenizer import BpeTokenizer


@dataclass(frozen=True)
class DatasetIdentity:
    corpus: str
    train: str
    validation: str
    merges: str


@dataclass(frozen=True)
class Dataset:
    identity: DatasetIdentity
    train: Tensor
    validation: Tensor
    tokenizer: BpeTokenizer

    def training_prefix(self, share: float) -> Tensor:
        return self.train[: int(len(self.train) * share)]


class DatasetMismatch(ValueError):
    pass


def require_dataset(saved: DatasetIdentity | None, expected: DatasetIdentity) -> None:
    if saved is None:
        raise DatasetMismatch("Legacy checkpoint has no dataset identity. Train with a new run name before resuming or evaluating.")
    changed = [f.name for f in fields(DatasetIdentity) if getattr(saved, f.name) != getattr(expected, f.name)]
    if changed:
        raise DatasetMismatch(f"Checkpoint dataset differs in {', '.join(changed)}. Restore the original inputs or train with a new run name.")


def _tokens(raw: bytes) -> Tensor:
    return torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).astype(np.int64))


def _tokenizer(raw: bytes) -> BpeTokenizer:
    return BpeTokenizer(map(tuple, np.load(BytesIO(raw), allow_pickle=False).tolist()))


def write_dataset(corpus_digest: str, train: np.ndarray, validation: np.ndarray, tokenizer: BpeTokenizer) -> None:
    train = np.ascontiguousarray(train, dtype=np.uint16)
    validation = np.ascontiguousarray(validation, dtype=np.uint16)
    with BytesIO() as buffer:
        np.save(buffer, np.asarray(tokenizer.merges, dtype=np.uint16).reshape(-1, 2))
        merges = buffer.getvalue()
    identity = DatasetIdentity(corpus_digest, sha256(train).hexdigest(), sha256(validation).hexdigest(), sha256(merges).hexdigest())

    DATA.mkdir(exist_ok=True)
    train.tofile(DATA / "train.bin")
    validation.tofile(DATA / "validation.bin")
    (DATA / "merges.npy").write_bytes(merges)
    temporary = DATA / "manifest.tmp"
    temporary.write_text(json.dumps(asdict(identity), indent=2) + "\n", encoding="utf-8")
    temporary.replace(DATA / "manifest.json")


def _load_manifest() -> DatasetIdentity:
    try:
        identity = DatasetIdentity(**json.loads((DATA / "manifest.json").read_bytes()))
    except (FileNotFoundError, ValueError, TypeError) as error:
        raise DatasetMismatch("Missing or invalid token manifest. Run python -m minigpt.stage4.") from error

    with CORPUS.open("rb") as corpus:
        if file_digest(corpus, "sha256").hexdigest() != identity.corpus:
            raise DatasetMismatch("Corpus differs from the token manifest. Run python -m minigpt.stage4.")
    return identity


def _verified_bytes(filename: str, digest: str) -> bytes:
    path = DATA / filename
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise DatasetMismatch(f"Missing {filename}. Run python -m minigpt.stage4.") from error
    if sha256(raw).hexdigest() != digest:
        raise DatasetMismatch(f"{filename} differs from the token manifest. Run python -m minigpt.stage4.")
    return raw


def load_token_data(name: Literal["train", "validation"]) -> tuple[BpeTokenizer, Tensor]:
    identity = _load_manifest()
    tokens = _verified_bytes(f"{name}.bin", getattr(identity, name))
    merges = _verified_bytes("merges.npy", identity.merges)
    return _tokenizer(merges), _tokens(tokens)


def load_dataset() -> Dataset:
    identity = _load_manifest()
    train = _verified_bytes("train.bin", identity.train)
    validation = _verified_bytes("validation.bin", identity.validation)
    merges = _verified_bytes("merges.npy", identity.merges)
    return Dataset(identity, _tokens(train), _tokens(validation), _tokenizer(merges))
