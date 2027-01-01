import time
from collections.abc import Iterator

import numpy as np

from .corpus import overlap_with_training, read_documents, split_by_document
from .dataset import write_dataset
from .results import environment, write_result
from .tokenizer import CHUNK, BpeTokenizer, CharTokenizer

SIZES = [257, 512, 1024, 2048, 4096, 8192]
CHOSEN = 4096
SAMPLES = ["임베딩은 단어를 벡터로 바꿉니다.", "학습률을 낮추자 손실이 내려갔습니다.", "PostgreSQL의 MVCC", "뷁스러운 신조어"]


def main() -> None:
    documents, corpus_digest = read_documents()
    split = split_by_document(documents)
    train_text = [d.text for d in split.train]
    validation_text = [d.text for d in split.validation]
    characters = sum(map(len, validation_text))

    character = CharTokenizer("".join(train_text))
    unseen = [c for text in validation_text for c in text if c not in character.ids]

    started = time.perf_counter()
    full = BpeTokenizer.train(train_text, max(SIZES))
    training_seconds = time.perf_counter() - started

    chunk_lengths = [len(chunk) for text in validation_text for chunk in CHUNK.findall(text)]
    rows = [{
        "name": "문자 단위", "vocabulary": character.vocab_size, "validationTokens": characters,
        "charactersPerToken": 1.0, "restored": all(character.decode(character.encode(t)) == t for t in validation_text),
    }]
    for size in SIZES:
        tokenizer = full.truncated(size)
        encoded = [tokenizer.encode(t) for t in validation_text]
        tokens = sum(map(len, encoded))
        lengths = np.array([len(tokenizer.bytes[i].decode("utf-8", errors="ignore")) for ids in encoded for i in ids])
        seen = np.bincount(np.concatenate([np.array(tokenizer.encode(t)) for t in train_text]), minlength=tokenizer.vocab_size)
        rows.append({
            "name": "바이트" if size == 257 else f"BPE {size}", "vocabulary": tokenizer.vocab_size, "validationTokens": tokens,
            "charactersPerToken": characters / tokens, "restored": all(tokenizer.decode(ids) == t for ids, t in zip(encoded, validation_text)),
            "wholeCharacterShare": float(np.mean([_is_text(tokenizer.bytes[i]) for ids in encoded for i in ids])),
            "lengthShare": {str(n): float(np.mean(lengths == n)) for n in range(6)} | {"6+": float(np.mean(lengths >= 6))},
            "unusedInTraining": int(np.sum(seen == 0)), "under50InTraining": int(np.sum((seen > 0) & (seen < 50))),
        })

    chosen = full.truncated(CHOSEN)
    streams = {}
    counts = {}
    for name, texts in (("train", train_text), ("validation", validation_text)):
        ids = np.fromiter(_document_ids(chosen, texts), dtype=np.uint16)
        streams[name] = ids
        counts[name] = {"documents": len(texts), "characters": sum(map(len, texts)), "tokens": len(ids)}
    write_dataset(corpus_digest, streams["train"], streams["validation"], chosen)

    overlap = overlap_with_training(split)
    write_result("stage4/results.json", {
        "environment": environment(),
        "split": {
            "seed": 0, "unit": "document", "counts": counts,
            "removedValidationLines": split.removed_lines, "removedValidationCharacters": split.removed_characters,
            "overlap": {
                "sequenceWords": 8, "sequences": sum(r["sequences"] for r in overlap), "shared": sum(r["shared"] for r in overlap),
                "documentsWithAny": sum(r["shared"] > 0 for r in overlap), "top": overlap[:5],
            },
        },
        "characterTokenizer": {"unseenInValidation": len(unseen), "distinctUnseen": sorted(set(unseen))},
        "bpeTrainingSeconds": training_seconds,
        "meanChunkCharacters": float(np.mean(chunk_lengths)),
        "rows": rows,
        "chosen": CHOSEN,
        "samples": [{"text": s, "byVocabulary": {str(n): [_show(full.bytes[i]) for i in full.truncated(n).encode(s)] for n in (512, 4096, 8192)}} for s in SAMPLES],
        "firstMerges": [_show(full.bytes[i]) for i in range(256, min(full.end_id, 276))],
        "lastChosenMerges": [_show(chosen.bytes[i]) for i in range(chosen.end_id - 1, max(255, chosen.end_id - 11), -1)],
    })


def _document_ids(tokenizer: BpeTokenizer, texts: list[str]) -> Iterator[int]:
    for text in texts:
        yield from tokenizer.encode(text)
        yield tokenizer.end_id


def _is_text(token: bytes) -> bool:
    try:
        token.decode()
        return True
    except UnicodeDecodeError:
        return False


def _show(token: bytes) -> str:
    return token.decode().replace(" ", "␣") if _is_text(token) else "<" + token.hex(" ") + ">"


if __name__ == "__main__":
    main()
