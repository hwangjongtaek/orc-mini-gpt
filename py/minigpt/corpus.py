import json
import random
from dataclasses import dataclass
from hashlib import sha256

from .results import CORPUS


@dataclass(frozen=True)
class Document:
    path: str
    text: str


@dataclass(frozen=True)
class Split:
    train: list[Document]
    validation: list[Document]
    removed_lines: int
    removed_characters: int


def read_documents() -> tuple[list[Document], str]:
    digest = sha256()
    documents = []
    with CORPUS.open("rb") as file:
        for line in file:
            digest.update(line)
            documents.append(Document(**json.loads(line)))
    return documents, digest.hexdigest()


def shingles(text: str, size: int = 8) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def split_by_document(documents: list[Document], validation_share: float = 0.1, seed: int = 0) -> Split:
    """Keeps every document whole, then drops validation lines that also occur in a training document."""
    order = sorted(documents, key=lambda d: d.path)
    random.Random(seed).shuffle(order)
    count = max(1, round(len(order) * validation_share))
    validation, train = order[:count], order[count:]
    seen = {line for d in train for line in d.text.split("\n") if len(line) >= 10}
    removed = [line for d in validation for line in d.text.split("\n") if line in seen]
    cleaned = [Document(d.path, "\n".join(line for line in d.text.split("\n") if line not in seen)) for d in validation]
    return Split(train, cleaned, len(removed), sum(map(len, removed)))


def overlap_with_training(split: Split) -> list[dict]:
    """For each validation document, the share of its 8-word sequences that a training document also contains."""
    known = set().union(*(shingles(d.text) for d in split.train))
    rows = []
    for d in split.validation:
        own = shingles(d.text)
        shared = own & known
        rows.append({"path": d.path, "sequences": len(own), "shared": len(shared), "share": len(shared) / max(1, len(own))})
    return sorted(rows, key=lambda r: -r["share"])
