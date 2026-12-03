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
    model = get_peft_model(model, LoraConfig(r=config["rank"], lora_alpha=2*config["rank"],
        revision=getattr(model.config, "_commit_hash", None) or config["revision"], lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))

    args = TrainingArguments(output_dir=config["output_dir"], num_train_epochs=config["epochs"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation"], gradient_checkpointing=True,
        learning_rate=config["learning_rate"], bf16=bf16, fp16=not bf16,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", save_total_limit=2, logging_steps=1,
        label_names=["labels"], prediction_loss_only=True,
        report_to="none", seed=config["seed"])
    if config.get("loss", "token") == "decision":
        loss_func = functools.partial(decision_loss, accumulation=config["gradient_accumulation"],
                                      weight=config.get("decision_weight", 1.0))
    else:
        loss_func = answer_loss
    trainer = Trainer(model=model, args=args, train_dataset=datasets["train"],
        eval_dataset=datasets["validation"], compute_loss_func=loss_func,
        data_collator=lambda features: collate(features, tokenizer.pad_token_id))
    trainer.train()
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

    One forward pass per example: `greedy_match` is true when every answer
    token is the argmax given the gold prefix, i.e. greedy decoding would
    reproduce the reference action exactly. `action_accuracy` checks only the
    action-type token. Much faster than exporting and serving each checkpoint.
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
        greedy = action = 0
        for feature in features:
            batch = collate([feature], tokenizer.pad_token_id)
            labels = batch.pop("labels")[0].to(model.device)
            with torch.no_grad():
                logits = model(**{k: v.to(model.device) for k, v in batch.items()}).logits[0]
            predicted = logits.argmax(-1)
            supervised = labels.ne(-100)
            greedy += bool((predicted[supervised] == labels[supervised]).all())
            action += bool(predicted[supervised][DECISION_TOKENS - 2] == labels[supervised][DECISION_TOKENS - 2])
        results.append({"checkpoint": str(checkpoint), "examples": len(features),
                        "greedy_match": greedy / len(features), "action_accuracy": action / len(features)})
        print(json.dumps(results[-1]), flush=True)
    best = max(results, key=lambda r: (r["greedy_match"], r["action_accuracy"]))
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
