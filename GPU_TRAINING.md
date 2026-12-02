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

Use Python 3.10–3.12 and a driver-compatible CUDA build of PyTorch. Select that build using the [official PyTorch installer](https://pytorch.org/get-started/locally/), then install this project's training extras:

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

## Evaluate on the GPU machine

Serve the adapter:

```bash
webagent serve --adapter artifacts/github-lora --quantize
```

In another terminal with the virtual environment activated:

```bash
webagent evaluate --dataset data/processed/test.jsonl
```

Repeat with `webagent serve --quantize` and no adapter for a base-model baseline, stopping the adapter server first. Use the same test data and base revision.

For browser task evaluation on the GPU machine, install browser extras and Chromium there separately. Alternatively, keep the browser on the Mac and reach the model through an SSH tunnel:

```bash
# Run on the Mac while the model server is running on the GPU host:
ssh -N -L 8080:127.0.0.1:8080 USER@GPU_HOST
# In another Mac terminal:
webagent run --task tasks/github/allra.json --output runs/allra/episode.json
```

This preserves localhost binding on the inference server. The Mac sends page observations through the tunnel; the GPU machine returns actions.

## Bring the trained model back

```bash
# Run on the Mac:
rsync -av USER@GPU_HOST:~/webagent-llm/artifacts/github-lora/ artifacts/github-lora/
```

A LoRA adapter alone is not a standalone model. It needs the matching base weights. This project's built-in quantized serving path requires NVIDIA CUDA. For inference directly on Apple Silicon, merge/export on the GPU machine and convert to the format required by your chosen local server, or continue using the SSH tunnel. Conversion tools are not bundled here.
