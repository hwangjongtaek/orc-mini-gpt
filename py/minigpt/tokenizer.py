import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Self

END = "<|end|>"
CHUNK = re.compile(r" ?[가-힣]+| ?[A-Za-z]+| ?[0-9]+| ?[^\s가-힣A-Za-z0-9]+|\s")


class CharTokenizer:
    UNKNOWN = "\ufffd"

    def __init__(self, characters: Iterable[str]):
        self.characters = [self.UNKNOWN, *sorted(set(characters) - {self.UNKNOWN})]
        self.ids = {c: i for i, c in enumerate(self.characters)}

    @property
    def vocab_size(self) -> int:
        return len(self.characters)

    def encode(self, text: str) -> list[int]:
        return [self.ids.get(c, 0) for c in text]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.characters[i] for i in ids)


Pair = tuple[int, int]


def merge_pair(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    merged, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class BpeTokenizer:
    """Byte-level BPE. Ids 0 to 255 are bytes, then one id per merge, then the end-of-document token."""

    def __init__(self, merges: Iterable[Pair]):
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.bytes = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            self.bytes.append(self.bytes[left] + self.bytes[right])
        self.end_id = len(self.bytes)
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return self.end_id + 1

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> Self:
        counts = Counter(chunk for text in texts for chunk in CHUNK.findall(text))
        words = [list(chunk.encode()) for chunk in counts]
        frequency = list(counts.values())
        pair_counts: Counter[Pair] = Counter()
        where: defaultdict[Pair, set[int]] = defaultdict(set)
        for w, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += frequency[w]
                where[pair].add(w)
        merges: list[Pair] = []
        while len(merges) < vocab_size - 257:
            pair, count = max(pair_counts.items(), key=lambda item: (item[1], item[0]), default=(None, 0))
            if count < 2:
                break
            for w in where.pop(pair):
                old = words[w]
                new = merge_pair(old, pair, 256 + len(merges))
                for p in zip(old, old[1:]):
                    pair_counts[p] -= frequency[w]
                for p in zip(new, new[1:]):
                    pair_counts[p] += frequency[w]
                    where[p].add(w)
                words[w] = new
            del pair_counts[pair]
            merges.append(pair)
        return cls(merges)

    def truncated(self, vocab_size: int) -> "BpeTokenizer":
        """The tokenizer that training would give for a smaller vocabulary: merges are learned in order."""
        return BpeTokenizer(self.merges[: vocab_size - 257])

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk not in self._cache:
            ids = list(chunk.encode())
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, len(self.ranks)))
                if pair not in self.ranks:
                    break
                ids = merge_pair(ids, pair, 256 + self.ranks[pair])
            self._cache[chunk] = ids
        return self._cache[chunk]

    def encode(self, text: str) -> list[int]:
        return [i for chunk in CHUNK.findall(text) for i in self._encode_chunk(chunk)]

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(END.encode() if i == self.end_id else self.bytes[i] for i in ids).decode("utf-8", errors="replace")
