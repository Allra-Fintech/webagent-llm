# Train on a separate GPU machine

Use the Mac for collecting/reviewing browser episodes and inspecting results. Use a Linux NVIDIA machine for QLoRA training. A CUDA toolkit or training dependencies are not needed on the Mac.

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

For browser task evaluation, keep the browser on the Mac and reach the model through an SSH tunnel:

```bash
# Run on the Mac while the model server is running on the GPU host:
ssh -N -L 8090:127.0.0.1:8090 USER@GPU_HOST
# In another Mac terminal:
webagent run --task tasks/github/42dot.json --output runs/42dot/episode.json \
  --endpoint http://localhost:8090/v1/chat/completions
webagent evaluate --episode runs/42dot/episode.json --expected <task JSON with an expected array>
```

This preserves localhost binding on the inference server. The Mac sends page observations through the tunnel; the GPU machine returns actions.

## Bring the trained model back

```bash
# Run on the Mac:
rsync -av USER@GPU_HOST:~/webagent-llm/artifacts/github-lora/ artifacts/github-lora/
```

A LoRA adapter alone is not a standalone model. It needs the matching base weights. For inference directly on Apple Silicon, copy the GGUF file instead (`artifacts/gguf/*.gguf`) and serve it with a Metal build of `llama-server`, or continue using the SSH tunnel.
