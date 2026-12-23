"""Reviewed episodes become group-disjoint reproducible SFT datasets."""
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from .contracts import allowed_url, check_answer_urls, check_note, describe_action, messages, page_urls, require_progress, resolve_records, to_model, validate_action
from .legacy import upgrade
from .outline import render, rules_hash


# Signed-in pages are training data only on repositories the user chose for it (their own private
# repository, 2026-12-11): every page of such an episode must be that repository or a code search
# scoped to it. Signed in anywhere else (the dashboard, other repositories, work organizations) the
# episode is refused, as all signed-in episodes were before.
SIGNED_IN_REPOS = ("nerdyfactory/nerdyfactory.site",)


def signed_in_trainable(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != "github.com":
        return False
    path = parts.path.rstrip("/")
    if path == "/search":
        query = parse_qs(parts.query).get("q", [""])[0].split()
        repos = [w[5:] for w in query if w.startswith("repo:")]
        return bool(repos) and all(r in SIGNED_IN_REPOS for r in repos) and not any(
            w.startswith(("org:", "user:", "owner:")) for w in query)
    return any(path == f"/{r}" or path.startswith(f"/{r}/") for r in SIGNED_IN_REPOS)


def validate_episode(episode):
    """Re-render every step with the current outline rules and replay validation.

    A rule that hides a recorded click target or extraction evidence fails here.
    Returns the rendered observation, the notes and the previous actions shown at each step.
    """
    if episode.get("version") not in (2, 3) or not episode.get("group") or not episode.get("task"):
        raise ValueError("Missing episode version 2/3, group or task")
    steps = episode.get("steps") or []
    if episode.get("signed_in") and not (steps and all(signed_in_trainable(s["snapshot"]["url"]) for s in steps)):
        raise ValueError("Episodes recorded with a signed-in session are training data only inside SIGNED_IN_REPOS")
    # A reviewed refusal (finish blocked/failed where that is the right answer) is training data too.
    if not episode.get("reviewed") or episode.get("status") not in ("complete", "blocked", "failed"):
        raise ValueError("Training requires human-reviewed finished episodes")
    if not episode.get("steps") or {k: v for k, v in episode["steps"][-1]["action"].items() if k != "answer"} \
            != {"type": "finish", "status": episode["status"]}:
        raise ValueError("Episode must end with a finish action of its status")
    accumulated, observations, seen, notes, done = {}, [], set(), [], []
    for number, step in enumerate(episode["steps"]):
        if not allowed_url(step["snapshot"]["url"], episode["domains"]):
            raise ValueError("Observation outside allowed domains")
        if step["records_before"] != list(accumulated.values()):
            raise ValueError("Episode record history is inconsistent")
        observation = render(step["snapshot"], step["window"])
        if observation["window"] != step["window"]:
            raise ValueError(f"Step {number}: outline window no longer exists under current rules")
        extracted = []
        seen |= page_urls(observation)
        try:
            validate_action(step["action"], observation, episode["domains"], episode.get("record_type"))
            if step["action"]["type"] == "finish":
                check_answer_urls(step["action"].get("answer"), seen)
            if step["action"]["type"] == "note":
                check_note(step["action"]["text"], notes, seen)
            if step["action"]["type"] == "extract":
                extracted = resolve_records(step["action"], observation, episode["domains"], episode.get("record_type"))
                require_progress(extracted, step["records_before"])
        except ValueError as exc:
            raise ValueError(f"Step {number}: {exc} (under current outline rules)") from exc
        observations.append((observation, list(notes), list(done)))
        done.append(describe_action(step["action"], observation))
        if step["action"]["type"] == "note":
            notes.append(step["action"]["text"])
        for record in extracted:
            accumulated[record["url"].rstrip("/")] = dict(record, source_url=observation["url"])
    if episode["records"] != list(accumulated.values()):
        raise ValueError("Final episode records are inconsistent")
    return observations


# Use-case demos come only from training organizations, so the group split left validation with 18
# steps and none of them use cases: v20's selection could not tell checkpoint-780 (existing 22/27)
# from checkpoint-1798 (25/27). One in HOLDOUT_EVERY use-case episodes (by file name) moves to
# validation. They share organizations with training, so validation only ranks checkpoints;
# tasks/eval stays the honest check.
HOLDOUT_PREFIXES = ("g3-", "g3b-", "g4-", "g5-", "g6-", "g7-", "g8-", "g9-", "g10-", "g11-", "g12-", "g13-", "g15-")
HOLDOUT_EVERY = 40


def held_out(name, seed="42"):
    return name.startswith(HOLDOUT_PREFIXES) and int(hashlib.sha256((seed + name).encode()).hexdigest(), 16) % HOLDOUT_EVERY == 0


def build(source, output, seed="42"):
    # version 2 episodes (records copied by the model) are re-planned into ref extracts
    episodes = [(p, upgrade(json.loads(p.read_text()))) for p in sorted(Path(source).glob("*.json"))]
    if not episodes:
        raise ValueError("No episode JSON files found")
    observations = {str(path): validate_episode(episode) for path, episode in episodes}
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
        held = split == "train" and held_out(path.name, seed)
        if held:
            split = "validation"
        manifest.append({"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "group": episode["group"],
                         "split": split, **({"holdout": True} if held else {})})
        for step, (observation, notes, done) in zip(episode["steps"], observations[str(path)]):
            prompt = messages(episode["task"], observation, step["records_before"], episode["domains"],
                              episode.get("record_type"), episode.get("today"), notes, done)
            action = to_model(step["action"], observation)
            prompt.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
            # observation/domains let offline evaluation validate predictions; training reads only messages.
            rows[split].append({"messages": prompt, "observation": observation, "domains": episode["domains"],
                                "record_type": episode.get("record_type")})
    for split, items in rows.items():
        (target / (split + ".jsonl")).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items))
    (target / "manifest.json").write_text(json.dumps({"seed": seed, "outline_hash": rules_hash(), "episodes": manifest}, indent=2) + "\n")
    return {split: len(items) for split, items in rows.items()}
