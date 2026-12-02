"""Offline action scoring and end-to-end repository metrics."""
import json
from pathlib import Path


def score_records(actual, expected):
    def keyed(records):
        return {r["url"].rstrip("/"): r for r in records}
    a, e = keyed(actual), keyed(expected)
    common = set(a) & set(e)
    matches = sum(a[url].get(field) == e[url].get(field) for url in common for field in ("name", "description"))
    return {"precision": len(common)/len(a) if a else float(not e),
            "recall": len(common)/len(e) if e else 1.0,
            "field_accuracy": matches/(2*len(e)) if e else float(not a),
            "exact_records": set(a) == set(e) and matches == 2*len(e)}


def offline(dataset, policy):
    total, exact, invalid = 0, 0, 0
    from .contracts import validate_action
    for line in Path(dataset).read_text().splitlines():
        row = json.loads(line)
        prompt, expected = row["messages"][:-1], json.loads(row["messages"][-1]["content"])
        total += 1
        try:
            state = json.loads(prompt[-1]["content"])
            actual = validate_action(policy.predict(prompt), state["observation"], state["allowed_domains"])
            exact += actual == expected
        except Exception:
            invalid += 1
    if not total:
        raise ValueError("Empty evaluation dataset")
    return {"examples": total, "action_exact_match": exact/total, "invalid_rate": invalid/total}
