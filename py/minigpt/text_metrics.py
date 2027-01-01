from collections.abc import Iterator, Sequence
from itertools import combinations


def ngrams(ids: Sequence[int], size: int) -> list[tuple[int, ...]]:
    return [tuple(ids[i : i + size]) for i in range(len(ids) - size + 1)]


def token_documents(ids: Sequence[int], end_id: int) -> Iterator[Sequence[int]]:
    start = 0
    for i, token in enumerate(ids):
        if token == end_id:
            if i > start:
                yield ids[start:i]
            start = i + 1
    if start < len(ids):
        yield ids[start:]


def within_document_match(ids: Sequence[int], end_id: int, size: int, known: set[tuple[int, ...]]) -> float:
    return share_found([gram for part in token_documents(ids, end_id) for gram in ngrams(part, size)], known)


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
