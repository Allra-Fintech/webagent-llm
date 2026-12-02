"""CUDA QLoRA SFT with explicit assistant token masking."""
import hashlib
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

    def collate(features):
        length = max(len(f["input_ids"]) for f in features)
        result = {}
        for key, padding in (("input_ids", tokenizer.pad_token_id), ("attention_mask", 0), ("labels", -100)):
            result[key] = torch.tensor([f[key]+[padding]*(length-len(f[key])) for f in features])
        return result

    args = TrainingArguments(output_dir=config["output_dir"], num_train_epochs=config["epochs"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation"], gradient_checkpointing=True,
        learning_rate=config["learning_rate"], bf16=bf16, fp16=not bf16,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", save_total_limit=2, logging_steps=1,
        report_to="none", seed=config["seed"])
    trainer = Trainer(model=model, args=args, train_dataset=datasets["train"],
        eval_dataset=datasets["validation"], data_collator=collate)
    trainer.train()
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    Path(config["output_dir"], "manifest.json").write_text(json.dumps({"config": config,
        "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        "data_sha256": hashes, "cuda_peak_bytes": torch.cuda.max_memory_allocated()}, indent=2))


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
