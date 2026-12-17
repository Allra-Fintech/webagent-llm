# webagent-llm

A local website-agent toolkit for collecting demonstrations, fine-tuning a 4B model, evaluating predictions, and executing browser tasks. GitHub public organization repositories are the first supported extraction schema.

The model returns one JSON action at a time. Playwright executes it after validation. Page observations, prompts, and action contracts are shared across data collection, training, and runtime.

## Quick start

Python 3.10–3.12 is recommended for the optional ML dependencies. The dependency-free core also supports Python 3.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[browser]'
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv/browsers"
playwright install chromium
webagent demo
webagent evaluate --episode runs/demo/episode.json --expected tasks/github/demo.json
python -m unittest discover -s tests -v
RUN_BROWSER_TESTS=1 python -m unittest discover -s tests -p test_browser.py -v
```

Keep `PLAYWRIGHT_BROWSERS_PATH` set in terminals that run browser commands.

The demo uses an in-memory browser and scripted policy. It proves the pipeline wiring, not model ability. Without installation, prefix commands with `PYTHONPATH=src python3 -m webagent.cli` instead of `webagent`.

## Layout

- `src/webagent/contracts.py`: action validation and common prompt format.
- `outline.py`, `sites/*.json`: raw ARIA snapshot → compact page outline, with base rules plus optional per-site noise rules.
- `browser.py`, `agent.py`: domain-scoped Playwright operations and bounded execution.
- `policy.py`, `server.py`: HTTP model client and local Transformers server.
- `data.py`: reviewed episode validation, organization-group splits, SFT generation.
- `training.py`: NVIDIA QLoRA training, explicit assistant token masking, adapter export.
- `evaluation.py`: offline action evaluation and final-record scoring.
- `configs/train.json`: training settings; replace `revision: main` with a commit hash for repeatability.
- `tasks/github/`: task definitions and fixture expectations.
- `tests/`: dependency-free regression tests and optional real-browser tests.

## Record types

A task chooses what it extracts with `record_type` (default `repository`). Types are defined in `src/webagent/schemas.py`; the system prompt, action validation, recorder questions, and evaluation fields all follow the type.

| `record_type` | Fields (plus `evidence`) | Example task |
|---|---|---|
| `repository` | name, url, description (nullable) | `tasks/github/allra.json` |
| `issue` | number, title, url, state (open/closed) | `tasks/github/httpx-issues-open.json` |
| `pull_request` | number, title, url, state (open/closed/merged) | `tasks/github/flask-prs-open.json` |
| `release` | tag, title (nullable), url | `tasks/github/click-releases.json` |
| `file` | name, url, type (file/folder) | `tasks/github/requests-src-files.json` |

`evidence` must be exact outline text containing the type's label field (name, title, or tag). Records are identified by URL.

## 1. Collect reviewed demonstrations

```bash
webagent record --task tasks/github/allra.json --headed --output data/episodes/allra-001.json
```

The recorder prints the page outline, then asks for an action and one question per field. Lines such as `[e44] link "name" https://...` are elements you can act on. Wrong answers (unknown or non-fillable IDs, URLs outside the task domains, out-of-range numbers) are rejected and asked again, and every action is shown as JSON for confirmation before it runs.

```
[c]lick  [f]ill  [n]avigate  [s]croll  [e]xtract  [d]one  [q]uit  [j]son: e
  Links in this view:
    1. [e216] webagent-llm
    2. [e257] homebrew-tap
Which links are repository records? (e.g. 1-10,12): 1-2
  webagent-llm: 1) Public  2) Local 4B website agent and GPU training toolkit  3) Python
    Description: number, exact text, or Enter for none: 2
```

Extraction takes the label (name, title, …) and URL from the chosen link, numbers such as issue numbers from the URL, optional text fields from the numbered text pieces after the link (Enter means none; typed text must appear exactly on the page), and uses the link line as evidence. Choice fields such as `state` are asked once for the whole selection (or `each` per item). On GitHub, release tags come from `/releases/tag/<tag>` URLs and file-list names drop the `, (File)`/`, (Directory)` suffix, which also preselects file or folder. Extract every visible item in one action: if similar links (same host and path shape) are left unselected, the recorder offers to add them. Scrolling when the outline has no more lines in that direction asks for confirmation, since it only helps lazy-loading pages. `[d]one` finishes with complete/blocked/failed, `[q]uit` finishes as failed, and `[j]son` accepts a raw action. Evidence validation checks that the excerpt is on the page, not the factual correctness of every field; human review and expected-result evaluation remain necessary.

Review the full episode and final records, then set `reviewed` to `true` in its JSON. Only reviewed, complete episodes are accepted for training. Do not use success status as a substitute for review.

Capture varied organizations, instructions, searches, pagination, missing descriptions, and empty results. An empty result is represented by finishing without extracting any records. Runtime blocked/failed traces are saved for analysis but excluded from successful demonstration training.

```bash
webagent data validate --source data/episodes
webagent data build --source data/episodes --output data/processed
```

At least three independent organization groups are required. Group assignments are deterministic for a fixed set of groups and seed. Freeze the generated `manifest.json` with each experiment: adding groups can change assignments. All turns from an organization stay in the same split. Keep later capture dates for a separate drift evaluation.

## 2. Train on an NVIDIA GPU

For training on a different machine, follow [GPU_TRAINING.md](GPU_TRAINING.md). It covers source/data transfer, CUDA setup, adapter retrieval, and inference from the Mac over the GPU host's exposed port.

Install a CUDA-compatible PyTorch build for your driver first, then:

```bash
pip install -e '.[train]'
webagent train --config configs/train.json
```

Training loads a 4-bit NF4 base and trains rank-16 LoRA adapters. It checks chat-template prefix compatibility and masks all prompt tokens. Oversized examples fail explicitly instead of silently dropping labels: shorten observations or raise context length within memory limits. Validation loss selects the checkpoint; it does not establish browser task success. Budget VRAM using a measured smoke run before a full training run.

Outputs include the adapter, tokenizer, config, resolved base revision, dataset hashes, and peak allocated CUDA memory. Python dependency ranges are compatibility bounds, not a fully reproduced lockfile; save `pip freeze` with each actual training run. GPU training has not been validated by the fixture tests.

## 3. Serve and run locally

The policy talks to any OpenAI-compatible `/v1/chat/completions` endpoint that supports JSON responses. The recommended server is llama.cpp's `llama-server` with a GGUF export of the merged model:

```bash
PYTHON=.venv/bin/python bash scripts/export_gguf.sh artifacts/github-lora artifacts/gguf/github-agent-q8_0.gguf
llama-server -m artifacts/gguf/github-agent-q8_0.gguf --jinja -c 16384 -ngl 99 --parallel 1 --host 127.0.0.1 --port 8090
```

`scripts/export_gguf.sh` merges the adapter on CPU (`webagent export`) and runs llama.cpp's `convert_hf_to_gguf.py` (Q8_0 by default). For a baseline, pass the base model directory instead of the adapter. GGUF also runs on Apple Silicon with a Metal build of `llama-server`. See `GPU_TRAINING.md` for setup.

The built-in Transformers server is an alternative on an NVIDIA machine: `webagent serve --adapter artifacts/github-lora --quantize` (localhost:8080, serial; omit `--adapter` for the baseline).

In another terminal:

```bash
webagent run --task tasks/github/allra.json --output runs/allra/episode.json --max-steps 30 \
  --endpoint http://localhost:8090/v1/chat/completions
```

The default endpoint is the built-in server (`http://localhost:8080/...`); `--model MODEL_NAME` sets the request's model field. Model output is still parsed and validated locally. An extract that adds no new or changed record is rejected and ends the run as `failed`, so a model that repeats itself does not burn the step budget.

Optional full-weight export (requires enough CPU RAM for the full base and merge):

```bash
webagent export --adapter artifacts/github-lora --output artifacts/github-merged
```

## 4. Evaluate

```bash
webagent evaluate --dataset data/processed/test.jsonl
webagent evaluate --episode runs/allra/episode.json --expected tasks/github/allra-labelled.json
```

The second command needs a human-labelled task JSON with an `expected` array containing repository `name`, `url`, and `description`. The supplied Allra task deliberately has no current expected values: historical seed values are not a live ground truth.

Offline evaluation reports exact action match and invalid-response rate. Equivalent alternative actions can score as mismatches. End-to-end scoring reports record URL precision/recall, field accuracy, and task success (complete termination plus exact expected records). Evaluate the same held-out tasks with both the base model and adapter; never select checkpoints using test scores.

## Execution limits and current scope

Every navigation document request, including redirects, is checked against exact allowed hostnames. Browser subresources may use other hosts. Password inputs are excluded. Invalid actions stop the episode; blocked observations stop automatically; a step budget prevents endless loops. These checks do not sandbox arbitrary website behavior or guarantee factual extraction.

The observation is an outline rendered from Playwright's AI-mode ARIA snapshot: interactive elements with aria-ref IDs and absolute link URLs (unnamed links are labelled with all their inner text; disabled controls are marked `(disabled)` and cannot be used), merged visible text, scoped to the `main` landmark when present. The prompt lists already collected records only by short ID (last URL segment, latest 100), so it does not grow with every extracted record. Long outlines are split into windows of `max_chars`; `scroll` moves between windows (and wheels the page for lazy content). Episodes store the raw snapshot, so outline rules in `src/webagent/sites/*.json` can change without re-recording: `data build` re-renders every step and fails if a rule hides a recorded target or evidence. The rules hash is written to episodes, dataset manifests, and adapter manifests; keep them identical between training and runtime. virtualized lists and asynchronous navigation need additional live-site testing. Runtime does not solve access challenges, authenticate, submit purchases, or schedule crawls. Rate limiting across independent runs and richer per-site schemas are future extensions.

## References

- [Qwen3 4B instruction model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Transformers PEFT integration](https://huggingface.co/docs/transformers/peft)
- [Playwright Python](https://playwright.dev/python/docs/intro)
