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

## 1. Collect reviewed demonstrations

```bash
webagent record --task tasks/github/allra.json --headed --output data/episodes/allra-001.json
```

The recorder prints the page outline and asks for one action JSON. Lines such as `[e44] link "name" https://...` are elements you can act on; copy the ID from the current outline. Example actions:

```json
{"type":"click","target_id":"e44"}
{"type":"extract","records":[{"name":"example","url":"https://github.com/org/example","description":null,"evidence":"example public repository"}]}
{"type":"finish","status":"complete"}
```

Each extraction needs an exact excerpt of the outline text containing the repository name. Evidence validation checks this excerpt, not the factual correctness of every field; human review and expected-result evaluation remain necessary.

Review the full episode and final records, then set `reviewed` to `true` in its JSON. Only reviewed, complete episodes are accepted for training. Do not use success status as a substitute for review.

Capture varied organizations, instructions, searches, pagination, missing descriptions, and empty results. An empty result is represented by finishing without extracting any records. Runtime blocked/failed traces are saved for analysis but excluded from successful demonstration training.

```bash
webagent data validate --source data/episodes
webagent data build --source data/episodes --output data/processed
```

At least three independent organization groups are required. Group assignments are deterministic for a fixed set of groups and seed. Freeze the generated `manifest.json` with each experiment: adding groups can change assignments. All turns from an organization stay in the same split. Keep later capture dates for a separate drift evaluation.

## 2. Train on an NVIDIA GPU

For training on a different machine, follow [GPU_TRAINING.md](GPU_TRAINING.md). It covers source/data transfer, CUDA setup, adapter retrieval, and inference through an SSH tunnel.

Install a CUDA-compatible PyTorch build for your driver first, then:

```bash
pip install -e '.[train]'
webagent train --config configs/train.json
```

Training loads a 4-bit NF4 base and trains rank-16 LoRA adapters. It checks chat-template prefix compatibility and masks all prompt tokens. Oversized examples fail explicitly instead of silently dropping labels: shorten observations or raise context length within memory limits. Validation loss selects the checkpoint; it does not establish browser task success. Budget VRAM using a measured smoke run before a full training run.

Outputs include the adapter, tokenizer, config, resolved base revision, dataset hashes, and peak allocated CUDA memory. Python dependency ranges are compatibility bounds, not a fully reproduced lockfile; save `pip freeze` with each actual training run. GPU training has not been validated by the fixture tests.

## 3. Serve and run locally

On an NVIDIA training machine:

```bash
webagent serve --adapter artifacts/github-lora --quantize
```

For an unchanged-base baseline, omit `--adapter`. The server binds only to localhost and processes requests serially. The built-in server uses Transformers; Apple Silicon users should use a compatible external local model server (the CUDA training path does not support MLX).

In another terminal:

```bash
webagent run --task tasks/github/allra.json --output runs/allra/episode.json --max-steps 30
```

An external OpenAI-compatible local endpoint can be selected with `--endpoint http://localhost:PORT/v1/chat/completions --model MODEL_NAME`. It must support JSON responses. Model output is still parsed and validated locally.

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

The observation is an outline rendered from Playwright's AI-mode ARIA snapshot: interactive elements with aria-ref IDs and absolute link URLs, merged visible text, scoped to the `main` landmark when present. Long outlines are split into windows of `max_chars`; `scroll` moves between windows (and wheels the page for lazy content). Episodes store the raw snapshot, so outline rules in `src/webagent/sites/*.json` can change without re-recording: `data build` re-renders every step and fails if a rule hides a recorded target or evidence. The rules hash is written to episodes, dataset manifests, and adapter manifests; keep them identical between training and runtime. virtualized lists and asynchronous navigation need additional live-site testing. Runtime does not solve access challenges, authenticate, submit purchases, or schedule crawls. Rate limiting across independent runs and richer per-site schemas are future extensions.

## References

- [Qwen3 4B instruction model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Transformers PEFT integration](https://huggingface.co/docs/transformers/peft)
- [Playwright Python](https://playwright.dev/python/docs/intro)
