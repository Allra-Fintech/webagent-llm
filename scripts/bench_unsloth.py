"""Short side-by-side run: the current HF/peft QLoRA setup vs Unsloth.

Both backends see the same rows in the same order, the same collate
(logits_to_keep) and the same decision_loss, so differences come from the
backend alone. Reported per backend: the loss of a fixed batch before any
update (LoRA B starts at zero, so both should match the base model), the
per-step training losses, seconds per optimizer step (first step excluded),
peak CUDA memory, and greedy-margin metrics on a validation slice.

    PYTHONPATH=~/webagent-llm/src python scripts/bench_unsloth.py --backend hf --output hf.json
    PYTHONPATH=~/webagent-llm/src UNSLOTH_RETURN_LOGITS=1 python scripts/bench_unsloth.py --backend unsloth --output unsloth.json
    python scripts/bench_unsloth.py --compare hf.json unsloth.json

The Unsloth venv is separate (~/unsloth-bench/.venv) so the training venv stays untouched.
"""
import argparse
import functools
import json
import os
import random
import sys
import time
from pathlib import Path

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(backend, config):
    import torch
    if backend == "unsloth":
        from unsloth import FastLanguageModel  # must come before transformers
        model, _ = FastLanguageModel.from_pretrained(config["model"], revision=config["revision"],
            max_seq_length=config["max_length"], load_in_4bit=True, dtype=None, use_exact_model_name=True)
        model = FastLanguageModel.get_peft_model(model, r=config["rank"], lora_alpha=2*config["rank"],
            lora_dropout=0.05, target_modules=TARGETS, use_gradient_checkpointing="unsloth",
            random_state=config["seed"])
        return model, False
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype), device_map={"": 0})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=config["rank"], lora_alpha=2*config["rank"],
        lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
    return model, True


def run(args):
    backend = args.backend
    if backend == "unsloth":
        import unsloth  # noqa: F401  patch transformers before anything imports it
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, Trainer, TrainingArguments, TrainerCallback, set_seed
    from webagent.training import collate, decision_loss, encode_example, metric_functions

    config = json.loads(Path(args.config).read_text())
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    data = Path(args.data or config["data_dir"])
    train_rows = [json.loads(l) for l in (data / "train.jsonl").read_text().splitlines()]
    val_rows = [json.loads(l) for l in (data / "validation.jsonl").read_text().splitlines()]
    rng = random.Random(0)
    train_rows = rng.sample(train_rows, args.steps * config["gradient_accumulation"])
    val_rows = val_rows[:args.val]
    encode = lambda rows: [encode_example(tokenizer, r, config["max_length"]) for r in rows]
    train_set, val_set = Dataset.from_list(encode(train_rows)), Dataset.from_list(encode(val_rows))

    model, hf_checkpointing = load(backend, config)
    accumulation = config["gradient_accumulation"]
    base_loss = functools.partial(decision_loss, accumulation=accumulation, weight=config.get("decision_weight", 1.0))

    def loss_func(outputs, labels, num_items_in_batch=None):
        # Unsloth's trainer does not count num_items_in_batch for these gathered labels and passes
        # None, so decision_loss returns a per-micro-batch mean that nobody divides by the
        # accumulation (smoke run: logged loss ~8x the HF one). Divide here while training.
        loss = base_loss(outputs, labels, num_items_in_batch=num_items_in_batch)
        if num_items_in_batch is None and model.training:
            loss = loss / accumulation
        return loss

    pad = tokenizer.pad_token_id

    # loss of fixed examples before any update (eval mode, no grad, no accumulation scaling)
    model.eval()
    before = []
    with torch.no_grad():
        for feature in list(train_set)[:args.probe]:
            batch = collate([feature], pad)
            labels = batch.pop("labels")
            out = model(**{k: v.to(model.device) for k, v in batch.items()})
            before.append(float(decision_loss(out, labels)))
    model.train()

    step_times = []

    class Clock(TrainerCallback):
        def on_step_begin(self, *a, **k):
            torch.cuda.synchronize()
            self.t = time.perf_counter()

        def on_step_end(self, *a, **k):
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - self.t)

    preprocess, metrics = metric_functions(tokenizer)
    targs = TrainingArguments(output_dir=args.workdir, max_steps=args.steps, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=config["gradient_accumulation"],
        gradient_checkpointing=hf_checkpointing, learning_rate=config["learning_rate"],
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        save_strategy="no", eval_strategy="no", logging_steps=1, label_names=["labels"],
        prediction_loss_only=False, report_to="none", seed=config["seed"])
    trainer = Trainer(model=model, args=targs, train_dataset=train_set, eval_dataset=val_set,
        compute_loss_func=loss_func, preprocess_logits_for_metrics=preprocess, compute_metrics=metrics,
        data_collator=lambda f: collate(f, pad), callbacks=[Clock()])
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    evaluation = trainer.evaluate()
    result = {"backend": backend, "versions": versions(backend), "rows": len(train_rows),
        "steps": args.steps, "probe_loss_before": before,
        "train_loss": [h["loss"] for h in trainer.state.log_history if "loss" in h],
        "step_seconds": step_times, "seconds_per_step_after_first": sum(step_times[1:]) / max(len(step_times) - 1, 1),
        "train_wall_seconds": wall, "cuda_peak_gib": peak / 2**30,
        "eval": {k: v for k, v in evaluation.items() if k.startswith("eval_")},
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("backend", "seconds_per_step_after_first", "cuda_peak_gib", "eval")}, indent=2))


def versions(backend):
    import importlib.metadata as md
    names = ["torch", "transformers", "peft", "bitsandbytes"] + (["unsloth", "unsloth_zoo"] if backend == "unsloth" else [])
    return {n: md.version(n) for n in names}


def compare(a_path, b_path):
    a, b = (json.loads(Path(p).read_text()) for p in (a_path, b_path))
    print(f"{'':28}{a['backend']:>12}{b['backend']:>12}")
    row = lambda name, x, y, f="{:.3f}": print(f"{name:28}{f.format(x):>12}{f.format(y):>12}")
    row("seconds/step (after 1st)", a["seconds_per_step_after_first"], b["seconds_per_step_after_first"], "{:.1f}")
    row("speedup", 1.0, a["seconds_per_step_after_first"] / b["seconds_per_step_after_first"], "{:.2f}x")
    row("peak CUDA GiB", a["cuda_peak_gib"], b["cuda_peak_gib"], "{:.2f}")
    row("trainable params (M)", a["trainable_parameters"] / 1e6, b["trainable_parameters"] / 1e6, "{:.2f}")
    diffs = [abs(x - y) for x, y in zip(a["probe_loss_before"], b["probe_loss_before"])]
    row("probe loss before (mean)", sum(a["probe_loss_before"]) / len(diffs), sum(b["probe_loss_before"]) / len(diffs), "{:.4f}")
    print(f"{'max |probe diff|':28}{max(diffs):>24.4f}")
    for name, k in (("first 5 step losses", slice(0, 5)), ("last 5 step losses", slice(-5, None))):
        print(f"{name:28}{' '.join(f'{x:.3f}' for x in a['train_loss'][k])}  |  {' '.join(f'{x:.3f}' for x in b['train_loss'][k])}")
    for key in ("eval_exact", "eval_action_accuracy", "eval_margin_loss", "eval_loss"):
        if key in a["eval"] and key in b["eval"]:
            row(key, a["eval"][key], b["eval"][key], "{:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["hf", "unsloth"])
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--data")
    parser.add_argument("--steps", type=int, default=40, help="optimizer steps (x gradient_accumulation rows)")
    parser.add_argument("--val", type=int, default=40, help="validation rows for the margin metrics")
    parser.add_argument("--probe", type=int, default=8, help="rows whose loss is compared before training")
    parser.add_argument("--workdir", default="/tmp/bench-unsloth")
    parser.add_argument("--output")
    parser.add_argument("--compare", nargs=2)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.backend and args.output:
        run(args)
    else:
        parser.error("--backend and --output, or --compare A B")
        sys.exit(2)
