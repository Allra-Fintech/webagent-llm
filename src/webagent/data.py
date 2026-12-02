"""Reviewed episodes become group-disjoint reproducible SFT datasets."""
import hashlib
import json
from pathlib import Path
from .contracts import allowed_url, messages, validate_action


def validate_episode(episode):
    if episode.get("version") != 1 or not episode.get("group") or not episode.get("task"):
        raise ValueError("Missing episode version, group or task")
    if not episode.get("reviewed") or episode.get("status") != "complete":
        raise ValueError("Training requires human-reviewed complete episodes")
    if not episode.get("steps") or episode["steps"][-1]["action"] != {"type": "finish", "status": "complete"}:
        raise ValueError("Complete episode must end with a complete action")
    accumulated = {}
    for step in episode["steps"]:
        if not allowed_url(step["observation"]["url"], episode["domains"]):
            raise ValueError("Observation outside allowed domains")
        if step["records_before"] != list(accumulated.values()):
            raise ValueError("Episode record history is inconsistent")
        validate_action(step["action"], step["observation"], episode["domains"])
        if step["action"]["type"] == "extract":
            for record in step["action"]["records"]:
                accumulated[record["url"].rstrip("/")] = dict(record, source_url=step["observation"]["url"])
    if episode["records"] != list(accumulated.values()):
        raise ValueError("Final episode records are inconsistent")


def build(source, output, seed="42"):
    episodes = [(p, json.loads(p.read_text())) for p in sorted(Path(source).glob("*.json"))]
    if not episodes:
        raise ValueError("No episode JSON files found")
    for _, episode in episodes:
        validate_episode(episode)
    groups = sorted({e["group"] for _, e in episodes}, key=lambda g: hashlib.sha256((seed + g).encode()).hexdigest())
    if len(groups) < 3:
        raise ValueError("Need at least three independent groups for train/validation/test")
    n_test = max(1, len(groups) // 10)
    n_valid = max(1, len(groups) // 10)
    assignment = {g: ("test" if i < n_test else "validation" if i < n_test+n_valid else "train") for i, g in enumerate(groups)}
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    rows = {split: [] for split in ("train", "validation", "test")}
    manifest = []
    for path, episode in episodes:
        split = assignment[episode["group"]]
        manifest.append({"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "group": episode["group"], "split": split})
        for step in episode["steps"]:
            prompt = messages(episode["task"], step["observation"], step["records_before"], episode["domains"])
            prompt.append({"role": "assistant", "content": json.dumps(step["action"], ensure_ascii=False)})
            rows[split].append({"messages": prompt})
    for split, items in rows.items():
        (target / (split + ".jsonl")).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items))
    (target / "manifest.json").write_text(json.dumps({"seed": seed, "episodes": manifest}, indent=2) + "\n")
    return {split: len(items) for split, items in rows.items()}
