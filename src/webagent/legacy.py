"""Re-plan version 2 episodes (records copied by the model) as version 3 ref extracts.

Version 2 extract actions carry whole records; version 3 ones name each record's link by
``ref`` and add only the model-written fields. Windows also changed (list items are never
split, item bodies are collapsed), so the old scroll steps no longer line up. Each page visit
is therefore re-planned on its last snapshot (the most loaded one; aria refs are stable within
a page): extract the visit's records visible in each window, scroll while records remain, keep
scrolling to the end only if the original did after its last extract, then repeat the visit's
closing action (click, fill, navigate or finish), scrolling until its target is in view. The
re-derived records must equal the recorded ones field for field.
"""
import copy

from .outline import elements, render
from .schemas import from_link, schema

CLOSING = {"click", "fill", "navigate", "finish"}


def _visits(steps):
    visit = []
    for step in steps:
        visit.append(step)
        if step["action"]["type"] in CLOSING:
            yield visit
            visit = []
    if visit:
        raise ValueError("episode does not end with a closing action")


def _link_for(record, found, label):
    url = record["url"].rstrip("/")
    links = [(ref, e) for ref, e in found.items() if e["url"] and e["url"].rstrip("/") == url]
    exact = [(ref, e) for ref, e in links if e["line"] == record.get("evidence")]
    named = [(ref, e) for ref, e in links if e["name"] == str(record.get(label))]
    return (exact or named or links or [None])[0]


def _same(derived, recorded, record_type):
    return all(derived[f] == recorded[f] for f in schema(record_type)["fields"])


def upgrade(episode):
    """Current form of a stored episode: version 2 re-planned (``_replan``), and ``fill``
    actions recorded before ``submit`` existed get ``"submit": false`` (they typed, then
    clicked a Search button)."""
    episode = _replan(episode)
    if any(s["action"].get("type") == "fill" and "submit" not in s["action"] for s in episode.get("steps", [])):
        episode = copy.deepcopy(episode)
        for step in episode["steps"]:
            if step["action"].get("type") == "fill":
                step["action"].setdefault("submit", False)
    return episode


def _replan(episode):
    """Version 3 copy of a reviewed, complete version 2 episode; anything else is returned as is."""
    if episode.get("version") != 2 or not episode.get("reviewed") or episode.get("status") != "complete":
        return episode
    record_type = episode.get("record_type")
    spec = schema(record_type)
    steps, records = [], {}

    def emit(snapshot, window, action):
        steps.append({"snapshot": snapshot, "window": window, "action": action,
                      "records_before": list(records.values())})

    for visit in _visits(episode["steps"]):
        closing = visit[-1]
        snapshot = closing["snapshot"]
        targets = [r for s in visit if s["action"]["type"] == "extract" for r in s["action"]["records"]]
        kinds = [s["action"]["type"] for s in visit]
        last_extract = max((i for i, k in enumerate(kinds) if k == "extract"), default=-1)
        to_end = "scroll" in kinds[last_extract + 1:]
        windows = render(snapshot, 0)["windows"]
        window = 0
        while True:
            observation = render(snapshot, window)
            found = elements(observation)
            chosen, extracted = [], []
            for record in targets:
                hit = _link_for(record, found, spec["label"])
                if hit is None:
                    continue
                ref, link = hit
                derived = from_link(link, record, record_type)
                if not _same(derived, record, record_type):
                    raise ValueError(f"re-derived record differs from the recorded one: {derived} vs {record}")
                chosen.append(record)
                extracted.append(({"ref": ref, **{f: record[f] for f in spec["model"]}}, derived))
            if extracted:
                emit(snapshot, window, {"type": "extract", "records": [item for item, _ in extracted]})
                for _, derived in extracted:
                    records[derived["url"].rstrip("/")] = dict(derived, source_url=snapshot["url"])
                targets = [r for r in targets if r not in chosen]
            action = closing["action"]
            needs_target = action["type"] in ("click", "fill") and action["target_id"] not in found
            if window < windows - 1 and (targets or needs_target or (to_end and action["type"] == "finish")):
                emit(snapshot, window, {"type": "scroll", "direction": "down"})
                window += 1
                continue
            if targets:
                raise ValueError(f"records not found on {snapshot['url']}: {[r['url'] for r in targets]}")
            if needs_target:
                raise ValueError(f"{action['type']} target {action['target_id']} not in any window")
            emit(snapshot, window, copy.deepcopy(action))
            break

    recorded = {r["url"].rstrip("/"): r for r in episode["records"]}
    if set(recorded) != set(records) or not all(_same(records[u], recorded[u], record_type) for u in records):
        raise ValueError("re-planned records differ from the recorded ones")
    return {**episode, "version": 3, "steps": steps, "records": list(records.values()),
            "upgraded_from": 2}
