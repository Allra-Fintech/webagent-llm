# Train on a separate GPU machine

Use the Mac for collecting/reviewing browser episodes and inspecting results. Use a Linux NVIDIA machine for QLoRA training. A CUDA toolkit or training dependencies are not needed on the Mac.

## Train a new version end to end (runbook)

The steps used for v17 (2026-12-07). `NAME` is the version (`v18`), `GPU_HOST` the training machine.
Steps 1–4 run on the Mac and 5–8 on the GPU host. Step 9 runs on the Mac against the GPU host's server.

**1. Generate tasks and step plans** (training organizations only; the eval organizations are excluded by the scripts):

```bash
python scripts/generate_tasks.py            # list tasks: tasks/github/gen-*.json
cd scripts && python generate_generic_tasks.py && cd ..   # generic tasks: tasks/github/g2-*.json
```

Both write their plans into `scripts/demonstrations.json`. API facts are cached in `data/raw/`; pass `--refresh` to refetch.

**2. Record demonstrations** (headless, several processes in parallel; ~40 min for 324 tasks with 6):

```bash
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv/browsers"
ls tasks/github | grep '^g2-' | sed 's/.json$//' | xargs -P 6 -n 6 python scripts/demonstrate.py > runs/g2/record.log 2>&1
```

A line with `script-error`, or a status other than the plan's, means the plan did not fit the live page. The episode is still written; verification rejects it.

**3. Verify, then move rejects out of the way**:

```bash
python scripts/verify_demonstrations.py --mark   # list tasks
python scripts/verify_generic.py --mark          # g2 tasks (retries the search API's 30/min limit)
mkdir -p data/rejected   # data build refuses any unreviewed episode in the source directory
python - <<'EOF'
import json, shutil, pathlib
for p in pathlib.Path("data/episodes").glob("*.json"):
    if not json.loads(p.read_text()).get("reviewed"):
        shutil.move(str(p), f"data/rejected/{p.name}")
EOF
```

**4. Build the dataset and copy it with the code**:

```bash
webagent data validate --source data/episodes
cp -r data/processed data/processed-PREVIOUS-backup     # optional, to compare
webagent data build --source data/episodes --output data/processed
rsync -a --exclude '.git' --exclude '.venv' --exclude '__pycache__' --exclude 'runs' --exclude 'artifacts' \
  --exclude 'data/episodes' --exclude 'data/rejected' --exclude 'data/raw' --exclude 'data/processed-*' \
  ./ GPU_HOST:~/webagent-llm/
```

The validation and test splits are the eval organizations, so they hold only a few dozen rows of list extraction. Checkpoint selection (step 6) therefore does not measure search, navigation, answers or refusals; step 9 does.

**5. Free the GPU** (on the GPU host). A running `llama-server` holds ~7 GB, which training needs:

```bash
pkill -f "[l]lama-server.*8080"     # bracket: pkill must not match its own shell
nvidia-smi --query-gpu=memory.used --format=csv
```

**6. Train, select and export in one detached run** (~4 h for 964 steps on an RTX 4070 Ti):

```bash
cd ~/webagent-llm
nohup setsid bash scripts/train_and_select.sh NAME > train_select_NAME.log 2>&1 < /dev/null &
```

`setsid` keeps it running after the SSH session ends. The log shows tqdm progress and `{'eval_loss': …, 'eval_exact': …}` every `eval_steps`. A dip on 18 validation rows is noise; every checkpoint is re-scored at the end. The run ends with `selected …/checkpoint-N -> artifacts/gguf/github-agent-NAME-q8_0.gguf`. The scores are in `artifacts/github-lora/selection.json`.

**7. Serve the new GGUF.** Listen on all interfaces when the Mac connects directly (the default `127.0.0.1` refused every connection from the Mac in the first v17 eval run):

```bash
export LD_LIBRARY_PATH=/opt/llama-server/lib64:/usr/local/cuda-13.3/lib64   # this host's prebuilt binary
nohup setsid /opt/llama-server/bin/llama-server -m artifacts/gguf/github-agent-NAME-q8_0.gguf --jinja -c 16384 \
  -ngl 99 --parallel 1 --load-mode none --host 0.0.0.0 --port 8080 > serve_NAME.log 2>&1 < /dev/null &
```

`--load-mode none` avoids the mmap read of a just-written GGUF that once hung the kernel (soft lockup, reboot needed).

**8. Check it from the Mac** before a long eval:

```bash
curl -s http://GPU_HOST_IP:8080/health        # {"status":"ok"}
```

**9. Evaluate on the Mac** (~30 min for the 27 tasks; one request at a time, `--parallel 1`):

```bash
python scripts/eval_tasks.py --endpoint http://GPU_HOST_IP:8080/v1/chat/completions --output runs/eval/NAME > runs/eval/NAME.log 2>&1
tail -1 runs/eval/NAME.log
```

If every task fails with `Connection refused`, the server is not reachable; go back to step 7. Compare with the previous version per task (`runs/eval/<version>/`). Refusal tasks pass only when the model itself finished with the expected status; a crash also ends `failed` and does not count. Some answers drift with the live site (latest release tag, open-issue count, first N commits); the task's `note` says which, so refresh them when a task fails for that reason.

## On the Mac

Collect enough independent organizations, review the episode JSON, and build the dataset:

```bash
source .venv/bin/activate
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv/browsers"
webagent record --task tasks/github/allra.json --headed --output data/episodes/allra-001.json
# Review labels and set reviewed=true; repeat for other organizations.
webagent data build --source data/episodes --output data/processed
```

Transfer the repository source and `data/processed/` to the GPU machine. The processed directory is ignored by Git, so copying only a Git checkout is insufficient. Include `manifest.json`; do not include the Mac's `.venv`, Chromium downloads, or caches.

For example, after replacing the host and destination:

```bash
rsync -av --exclude '.git' --exclude '.venv' --exclude '__pycache__' \
  --exclude 'runs' --exclude 'artifacts' \
  ./ USER@GPU_HOST:~/webagent-llm/
```

Review demonstrations for private page content before transferring them. If you use a Git remote instead, clone the source there and separately copy `data/processed/`.

## On the GPU machine

Use Python 3.10–3.12 (prefer the distribution's system Python, e.g. `dnf install python3.12`, and create the venv with that exact interpreter; a venv built on a user-level Python shim breaks when that tool is removed) and a driver-compatible CUDA build of PyTorch. Select that build using the [official PyTorch installer](https://pytorch.org/get-started/locally/), then install this project's training extras:

```bash
cd ~/webagent-llm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the appropriate CUDA PyTorch wheel here.
pip install -e '.[train]'
python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

Set `model.revision` (the `revision` key in `configs/train.json`) to a Hugging Face commit hash to pin the base weights. The default `main` is convenient for exploration; the trainer records the resolved revision. Set the context and batch settings for the actual GPU. No specific VRAM capacity is guaranteed.

Run in a persistent terminal such as tmux:

```bash
bash scripts/train_gpu.sh configs/train.json
```

The launcher verifies CUDA and nonempty training/validation files before starting. The output directory contains the adapter, tokenizer, dataset hashes, resolved base revision, GPU details, and frozen Python dependencies. It does not download or install browser binaries.

## Serve with llama.cpp (recommended)

The model is served through an OpenAI-compatible `/v1/chat/completions` endpoint, so any compatible server works. llama.cpp's `llama-server` is the default: a single GGUF file, no Python at serve time.

One-time setup on the GPU machine: a llama.cpp checkout for the converter (`git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp`), its `gguf-py` installed into the training venv (`pip install -e ~/llama.cpp/gguf-py sentencepiece protobuf`), and a CUDA build of `llama-server`.

Merge the adapter into the base weights on CPU and convert to a Q8_0 GGUF:

```bash
PYTHON=.venv/bin/python bash scripts/export_gguf.sh artifacts/github-lora artifacts/gguf/github-agent-q8_0.gguf
# Baseline: pass the base model's Hugging Face snapshot directory instead of the adapter.
```

`LLAMA_CPP` (default `~/llama.cpp`), `GGUF_OUTTYPE` (default `q8_0`) and `KEEP_MERGED=1` adjust the script. A 4B Q8_0 file is about 4.3 GB.

Serve it (bind to localhost; `--jinja` uses the model's own chat template, matching training):

```bash
llama-server -m artifacts/gguf/github-agent-q8_0.gguf --jinja -c 16384 -ngl 99 --parallel 1 \
  --host 127.0.0.1 --port 8090
# A prebuilt CUDA binary outside the default paths may need LD_LIBRARY_PATH set to its lib and CUDA lib dirs.
```

On an RTX 4070 Ti this uses about 6.7 GB of VRAM. Stop it before training.

Offline evaluation against it, then the same for the baseline GGUF (swap servers; use the same data):

```bash
webagent evaluate --dataset data/processed/validation.jsonl \
  --endpoint http://127.0.0.1:8090/v1/chat/completions --model github-agent
webagent evaluate --dataset data/processed/test.jsonl \
  --endpoint http://127.0.0.1:8090/v1/chat/completions --model github-agent
```

The built-in Transformers server is still available (`webagent serve --adapter artifacts/github-lora --quantize`, port 8080; omit `--adapter` for the baseline).

For browser task evaluation, keep the browser on the Mac and connect directly to the GPU host's exposed port 8080 (no SSH tunnel). The server must be started with `--host 0.0.0.0 --port 8080`:

```bash
# Run on the Mac while the model server is running on the GPU host:
webagent run --task tasks/github/42dot.json --output runs/42dot/episode.json \
  --endpoint http://GPU_HOST_IP:8080/v1/chat/completions
webagent evaluate --episode runs/42dot/episode.json --expected <task JSON with an expected array>
```

The Mac sends page observations to the GPU machine, which returns actions. `Connection refused` from the Mac usually means the server was started on `127.0.0.1`; restart it with `--host 0.0.0.0`.

## Bring the trained model back

```bash
# Run on the Mac:
rsync -av USER@GPU_HOST:~/webagent-llm/artifacts/github-lora/ artifacts/github-lora/
```

A LoRA adapter alone is not a standalone model. It needs the matching base weights. For inference directly on Apple Silicon, copy the GGUF file instead (`artifacts/gguf/*.gguf`) and serve it with a Metal build of `llama-server`, or keep using the server on the GPU host.

## Unsloth comparison (2026-12-15, not adopted)

`scripts/bench_unsloth.py` trains the same 40 steps (data/processed-v23, configs/train.json, our `decision_loss` and `collate`) with Transformers+PEFT (`--backend hf`, project `.venv`) and with Unsloth (`--backend unsloth`, a separate venv: `PYTHONPATH=src UNSLOTH_RETURN_LOGITS=1 ~/unsloth-bench/.venv/bin/python …`), then `--compare a.json b.json`. On the RTX 4070 Ti:

| | HF | Unsloth |
|---|---|---|
| seconds/step | 18.7 | 8.5 (2.2×) |
| peak CUDA GiB | 7.2 | 8.8 |
| probe loss before training (8 rows) | 4.144 | 4.177, per row up to 0.41 apart |
| after 40 steps: validation exact / action accuracy (40 rows) | 0.325 / 0.70 | 0.25 / 0.50 |

Faster, but not the same model: with identical weights the untrained losses differ by up to 10 % per row (Unsloth runs PyTorch attention; xformers does not load with torch 2.11), and the 40-step result is lower. Kept Transformers as the training backend; adopting Unsloth would need that gap explained first.
