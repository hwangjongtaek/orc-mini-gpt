import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from .dataset import load_dataset
from .generate import generate
from .results import CHECKPOINTS, environment, write_result
from .sampling import Sampling
from .text_metrics import ngrams, repeated_share, share_found, token_documents, variety, within_document_match
from .train import fixed_windows, load

PROMPTS = ["이 글에서는", "파이썬의 GIL은", "데이터 파이프라인", "에이전트가", "간달프는", "The model"]
SEEDS = [1, 2, 3, 4, 5]
TOKENS = 120
COPY = 10
SETTINGS = {
    "greedy": Sampling(temperature=0),
    "temperature 0.3": Sampling(temperature=0.3),
    "temperature 0.7": Sampling(temperature=0.7),
    "temperature 1.0": Sampling(),
    "temperature 1.5": Sampling(temperature=1.5),
    "top-k 40": Sampling(top_k=40),
    "top-p 0.9": Sampling(top_p=0.9),
    "temperature 0.7 + top-k 40": Sampling(temperature=0.7, top_k=40),
    "temperature 0.7 + top-p 0.9": Sampling(temperature=0.7, top_p=0.9),
}


def main(checkpoint: Path, output: str) -> None:
    dataset = load_dataset()
    run = load(checkpoint, dataset.identity)
    tokenizer, model = run.tokenizer, run.model.eval()
    end_id = tokenizer.end_id
    prefix = dataset.training_prefix(run.config.data_share).tolist()
    documents = list(token_documents(prefix, end_id))
    known_words: set[str] = set()
    known_sequences: set[tuple[int, ...]] = set()
    for i, ids in enumerate(documents):
        words = tokenizer.decode(ids).split()
        if i == len(documents) - 1 and prefix[-1] != end_id:
            words = words[:-1]
        known_words.update(words)
        known_sequences.update(ngrams(ids, COPY))
    real = [ids[:TOKENS] for ids in token_documents(dataset.validation.tolist(), end_id) if len(ids) >= TOKENS]

    def measure(texts: Sequence[Sequence[int]]) -> dict:
        return {
            "repeated4": statistics.mean(repeated_share(ids) for ids in texts),
            "knownWords": statistics.mean(
                share_found([w for part in token_documents(ids, end_id) for w in tokenizer.decode(part).split()[1:-1]], known_words)
                for ids in texts
            ),
            "withinDocumentTokenMatch10": statistics.mean(within_document_match(ids, end_id, COPY, known_sequences) for ids in texts),
        }

    rows = []
    for name, sampling in SETTINGS.items():
        outputs = {p: [generate(model, tokenizer.encode(p), TOKENS, sampling.picker(seed)) for seed in SEEDS] for p in PROMPTS}
        with torch.no_grad():
            kept = [(sampling.probabilities(model(torch.tensor([tokenizer.encode(p)]))[0, -1]) > 0).sum().item() for p in PROMPTS]
        everything = [ids for texts in outputs.values() for ids in texts]
        rows.append({
            "name": name, "sampling": vars(sampling), "candidatesForFirstToken": dict(zip(PROMPTS, kept)),
            **measure(everything), "variety": sum(variety(texts) for texts in outputs.values()) / len(outputs),
            "loops": sum(repeated_share(ids) > 0.5 for ids in everything), "texts": len(everything),
            "samples": {p: [tokenizer.decode(ids) for ids in texts] for p, texts in outputs.items()},
        })
        print({k: v for k, v in rows[-1].items() if k != "samples"}, flush=True)

    with torch.no_grad():
        windows = fixed_windows(dataset.validation, model.config.context, 200)[:, :-1]
        beyond_40 = 1 - model(windows).softmax(-1).topk(40).values.sum(-1).mean().item()

    write_result(output, {
        "environment": environment(), "checkpoint": f"{checkpoint.parent.name}/{checkpoint.name}", "step": run.step,
        "validationLoss": min(h["validation"] for h in run.history), "prompts": PROMPTS, "seeds": SEEDS, "tokens": TOKENS, "tokenMatchLength": COPY,
        "probabilityBeyondTop40": beyond_40,
        "validationText": {**measure(real), "texts": len(real)}, "rows": rows,
    })


if __name__ == "__main__":
    # dropout has the lowest validation loss of stage 7. `stage8 main` repeats the comparison with the base model.
    name = sys.argv[1] if len(sys.argv) > 1 else "dropout"
    main(CHECKPOINTS / name / "best.pt", "stage8/results.json" if name == "dropout" else f"stage8/{name}-model.json")
