"""CUDA QLoRA SFT with explicit assistant token masking."""
import hashlib
import functools
import json
from pathlib import Path


def encode_example(tokenizer, row, max_length):
    prompt = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False)
    if full[:len(prompt)] != prompt:
        raise ValueError("Chat template prefix mismatch: cannot safely mask assistant loss")
    if len(full) > max_length:
        raise ValueError("Training example exceeds max_length; reduce observation size, do not truncate labels")
    labels = [-100]*len(prompt) + full[len(prompt):]
    if not any(label != -100 for label in labels):
        raise ValueError("No assistant tokens to train")
    return {"input_ids": full, "attention_mask": [1]*len(full), "labels": labels}


def collate(features, pad_id):
    """Pad a batch and keep only positions whose next token is supervised.

    Prompts are fully masked, so materialising vocabulary logits for every
    position wastes most of the activation memory. `logits_to_keep` makes the
    model project only the hidden states that predict assistant tokens, and
    `labels` is gathered to the same positions (already shifted by one).
    """
    import torch
    length = max(len(f["input_ids"]) for f in features)
    batch = {key: torch.tensor([f[key] + [pad]*(length-len(f[key])) for f in features])
             for key, pad in (("input_ids", pad_id), ("attention_mask", 0), ("labels", -100))}
    keep = batch["labels"][:, 1:].ne(-100).any(dim=0).nonzero().squeeze(1)
    batch["logits_to_keep"] = keep
    batch["labels"] = batch["labels"][:, keep + 1]
    return batch


def answer_loss(outputs, labels, num_items_in_batch=None):
    """Token-summed cross entropy normalised over the whole accumulated batch."""
    import torch
    logits = outputs.logits.float()
    labels = labels.to(logits.device)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                             ignore_index=-100, reduction="sum")
    return loss / (num_items_in_batch if num_items_in_batch is not None else labels.ne(-100).sum())


DECISION_TOKENS = 6  # '{"', 'type', '":', ' "', <action>, '",' for every action under Qwen3's tokenizer


def decision_loss(outputs, labels, num_items_in_batch=None, accumulation=1, weight=1.0):
    """Token loss plus an equally weighted loss on each example's action choice.

    With plain token-summed loss, long extract answers (thousands of copied
    tokens, ~98% of answer tokens in the v4 data) drown the one token that
    decides the action, so the model copies lists well but chooses badly.
    Averaging per example instead (v5) flips the bias: the decision token is
    1/10 of a finish answer but 1/750 of an extract answer, and the model
    stopped extracting. Here the copy loss stays token-weighted and the first
    DECISION_TOKENS of every answer get an extra per-example term.
    """
    import torch
    logits = outputs.logits.float()
    labels = labels.to(logits.device)
    per_token = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                                  ignore_index=-100, reduction="none").view(labels.shape)
    supervised = labels.ne(-100)
    tokens = per_token.sum() / (num_items_in_batch if num_items_in_batch is not None else supervised.sum())
    first = supervised & (supervised.cumsum(dim=1) <= DECISION_TOKENS)
    rows = first.any(dim=1)
    decision = ((per_token * first).sum(dim=1)[rows] / first.sum(dim=1)[rows]).mean()
    if num_items_in_batch is not None:  # training: the Trainer does not divide by accumulation for us
        decision = decision / accumulation
    return tokens + weight * decision


ACTION_INDEX = DECISION_TOKENS - 2  # answer token that names the action type


def margins(logits, labels):
    """Per example: the smallest greedy margin over the answer, and the action-type margin.

    margin = logit(gold token) - max logit of any other token. A negative value
    means greedy decoding emits a different token there, so the example's action
    is reproduced exactly iff its smallest margin is positive. Padding gives +inf.
    """
    import torch
    logits = logits.float()
    top = logits.topk(2, dim=-1)
    gold = logits.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    other = torch.where(top.indices[..., 0] == labels, top.values[..., 1], top.values[..., 0])
    supervised = labels.ne(-100)
    margin = (gold - other).masked_fill(~supervised, float("inf"))
    at_action = supervised & (supervised.cumsum(dim=1) == ACTION_INDEX + 1)
    return margin.min(dim=1).values, margin.masked_fill(~at_action, float("inf")).min(dim=1).values


def margin_summary(smallest, action, kinds):
    """exact: share of examples greedy reproduces; margin_loss: macro mean over action
    kinds of softplus(1 - smallest margin), continuous and sensitive to near misses."""
    import math
    groups = {}
    for m, a, kind in zip(smallest, action, kinds):
        groups.setdefault(kind, []).append((m, a))
    soft = lambda m: math.log1p(math.exp(min(1 - m, 50))) + max(1 - m - 50, 0)
    n = len(kinds)
    return {"exact": sum(m > 0 for m in smallest) / n,
            "action_accuracy": sum(a > 0 for a in action) / n,
            "margin_loss": sum(sum(soft(m) for m, _ in g) / len(g) for g in groups.values()) / len(groups),
            "exact_by_action": {k: round(sum(m > 0 for m, _ in g) / len(g), 3) for k, g in sorted(groups.items())},
            "count_by_action": {k: len(g) for k, g in sorted(groups.items())}}


def metric_functions(tokenizer):
    """Trainer hooks: reduce eval logits to per-example margins, then summarise them."""
    import torch

    def preprocess(logits, labels):
        smallest, action = margins(logits, labels)
        supervised = labels.ne(-100)
        at_action = supervised & (supervised.cumsum(dim=1) == ACTION_INDEX + 1)
        token = labels.masked_fill(~at_action, -1).max(dim=1).values
        return torch.stack([smallest, action, token.float()], dim=1)

    def metrics(prediction):
        values = prediction.predictions
        kinds = [tokenizer.decode([int(t)]).strip() for t in values[:, 2]]
        summary = margin_summary(values[:, 0].tolist(), values[:, 1].tolist(), kinds)
        return {k: v for k, v in summary.items() if not isinstance(v, dict)}

    return preprocess, metrics


def train(config_path):
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    config = json.loads(Path(config_path).read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires an NVIDIA CUDA GPU; inference can use a local server on other hardware")
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    datasets = {}
    hashes = {}
    for split in ("train", "validation"):
        path = Path(config["data_dir"]) / (split + ".jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows:
            raise ValueError("Empty " + split + " dataset")
        datasets[split] = Dataset.from_list([encode_example(tokenizer, row, config["max_length"]) for row in rows])
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype), device_map={"": 0})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    if config.get("init_adapter"):
        # Continue from an earlier run's adapter (warm start on a small data delta plus
        # replayed rows) instead of a fresh LoRA; rank and targets come from that adapter.
        from peft import PeftConfig, PeftModel
        previous = PeftConfig.from_pretrained(config["init_adapter"])
        if previous.base_model_name_or_path != config["model"]:
            raise ValueError("init_adapter was trained on " + previous.base_model_name_or_path)
        model = PeftModel.from_pretrained(model, config["init_adapter"], is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=config["rank"], lora_alpha=2*config["rank"],
            revision=getattr(model.config, "_commit_hash", None) or config["revision"], lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))

    # Evaluate by greedy margins (see margins()), not eval_loss: the loss averages over
    # copied names/URLs and stayed tiny while the agent's action choice got worse.
    steps = config.get("eval_steps")
    strategy = "steps" if steps else "epoch"

    preprocess, metrics = metric_functions(tokenizer)

    args = TrainingArguments(output_dir=config["output_dir"], num_train_epochs=config["epochs"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation"], gradient_checkpointing=True,
        learning_rate=config["learning_rate"], bf16=bf16, fp16=not bf16,
        eval_strategy=strategy, save_strategy=strategy, eval_steps=steps, save_steps=steps,
        load_best_model_at_end=True, metric_for_best_model="exact", greater_is_better=True,
        save_total_limit=None, logging_steps=1, label_names=["labels"], prediction_loss_only=False,
        report_to="none", seed=config["seed"])
    if config.get("loss", "token") == "decision":
        loss_func = functools.partial(decision_loss, accumulation=config["gradient_accumulation"],
                                      weight=config.get("decision_weight", 1.0))
    else:
        loss_func = answer_loss
    trainer = Trainer(model=model, args=args, train_dataset=datasets["train"],
        eval_dataset=datasets["validation"], compute_loss_func=loss_func,
        preprocess_logits_for_metrics=preprocess, compute_metrics=metrics,
        data_collator=lambda features: collate(features, tokenizer.pad_token_id))
    # "resume_from_checkpoint": "last" continues an interrupted run from its newest checkpoint
    # (v30 died at step 1790/2894 on a GPU MMU fault, Xid 31) with the same optimizer state.
    resume = config.get("resume_from_checkpoint")
    if resume == "last":
        from transformers.trainer_utils import get_last_checkpoint
        resume = get_last_checkpoint(config["output_dir"])
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    data_manifest = Path(config["data_dir"], "manifest.json")
    outline_hash = json.loads(data_manifest.read_text()).get("outline_hash") if data_manifest.exists() else None
    Path(config["output_dir"], "manifest.json").write_text(json.dumps({"config": config,
        "outline_hash": outline_hash,
        "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        "data_sha256": hashes, "cuda_peak_bytes": torch.cuda.max_memory_allocated()}, indent=2))


def select(checkpoints, data_path, max_length=8192, output=None):
    """Score adapter checkpoints on next-action prediction with teacher forcing.

    One forward pass per example (see margins/margin_summary): `exact` is the
    share of examples whose every answer token is the argmax given the gold
    prefix, i.e. greedy decoding reproduces the reference action; ties are broken
    by the lower `margin_loss`. Much faster than exporting and serving each one.
    """
    import torch
    from peft import PeftModel, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftConfig
    checkpoints = [Path(c) for c in checkpoints]
    config = PeftConfig.from_pretrained(checkpoints[0])
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path, revision=config.revision)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path, revision=config.revision,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype), device_map={"": 0})
    model = PeftModel.from_pretrained(base, checkpoints[0]).eval()
    rows = [json.loads(line) for line in Path(data_path).read_text().splitlines()]
    features = [encode_example(tokenizer, row, max_length) for row in rows]
    results = []
    for checkpoint in checkpoints:
        set_peft_model_state_dict(model, load_file(str(checkpoint / "adapter_model.safetensors")))
        smallest, action, kinds = [], [], []
        for feature, row in zip(features, rows):
            batch = collate([feature], tokenizer.pad_token_id)
            labels = batch.pop("labels").to(model.device)
            with torch.no_grad():
                logits = model(**{k: v.to(model.device) for k, v in batch.items()}).logits
            m, a = margins(logits, labels)
            smallest.append(m.item())
            action.append(a.item())
            kinds.append(json.loads(row["messages"][-1]["content"]).get("type", "?"))
        results.append({"checkpoint": str(checkpoint), "examples": len(features),
                        **margin_summary(smallest, action, kinds)})
        print(json.dumps(results[-1]), flush=True)
    best = max(results, key=lambda r: (r["exact"], -r["margin_loss"]))
    summary = {"data": str(data_path), "results": results, "best": best["checkpoint"]}
    if output:
        Path(output).write_text(json.dumps(summary, indent=2))
    return summary


def export(adapter, output):
    """Merge the adapter into full precision base weights on CPU."""
    from peft import PeftModel, PeftConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    config = PeftConfig.from_pretrained(adapter)
    base = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path,
        revision=config.revision, device_map="cpu", torch_dtype="auto")
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.save_pretrained(output, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(output)
