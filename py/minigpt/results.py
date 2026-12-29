import json
import os
import platform
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
CORPUS = REPO / "corpus" / "documents.jsonl"
DATA = REPO / "data"
CHECKPOINTS = REPO / "checkpoints"


def write_result(path: str, value) -> None:
    file = RESULTS / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote results/{path}")


def read_result(path: str):
    return json.loads((RESULTS / path).read_text())


def environment() -> dict:
    import torch

    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return {
        "cpu": cpu or platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "loadAverage": [round(x, 2) for x in os.getloadavg()],
    }
