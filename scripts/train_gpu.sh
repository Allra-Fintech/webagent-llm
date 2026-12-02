#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
training_python="${TRAINING_PYTHON:-python}"
training_config="${1:-configs/train.json}"
# Long sequences sit close to the 12 GiB limit; avoid fragmentation OOMs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
"$training_python" - "$training_config" <<'PY'
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import torch

config_path = Path(sys.argv[1])
config = json.loads(config_path.read_text())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Install the CUDA-compatible PyTorch build for this GPU machine.")
for split in ("train", "validation"):
    path = Path(config["data_dir"]) / (split + ".jsonl")
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing or empty dataset: {path}")
output = Path(config["output_dir"])
output.mkdir(parents=True, exist_ok=True)
(output / "requirements-frozen.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
(output / "machine.json").write_text(json.dumps({
    "created_at": datetime.now(timezone.utc).isoformat(),
    "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
}, indent=2))
print("Training GPU:", torch.cuda.get_device_name(0), flush=True)
PY
"$training_python" -m webagent.cli train --config "$training_config"
