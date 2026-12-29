from collections.abc import Sequence
from itertools import combinations


def ngrams(ids: Sequence[int], size: int) -> list[tuple[int, ...]]:
    return [tuple(ids[i : i + size]) for i in range(len(ids) - size + 1)]


def repeated_share(ids: Sequence[int], size: int = 4) -> float:
    """Share of n-grams that already appeared earlier in the same text."""
    grams = ngrams(ids, size)
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def variety(texts: Sequence[Sequence[int]], size: int = 2) -> float:
    """Mean Jaccard distance between the n-gram sets of every pair of texts. 0 means all texts are the same."""
    sets = [set(ngrams(ids, size)) for ids in texts]
    distances = [1 - len(a & b) / max(1, len(a | b)) for a, b in combinations(sets, 2)]
    return sum(distances) / len(distances)


def share_found(items: Sequence, known: set) -> float:
    return sum(item in known for item in items) / len(items) if items else 0.0
