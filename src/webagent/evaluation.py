"""Offline action scoring and end-to-end record metrics."""
import json
from pathlib import Path
from .schemas import compared_fields, identity


def score_records(actual, expected, record_type=None):
    def keyed(records):
        return {identity(r, record_type): r for r in records}
    a, e = keyed(actual), keyed(expected)
    common = set(a) & set(e)
    fields = compared_fields(record_type)
    matches = sum(a[url].get(field) == e[url].get(field) for url in common for field in fields)
    return {"precision": len(common)/len(a) if a else float(not e),
            "recall": len(common)/len(e) if e else 1.0,
            "field_accuracy": matches/(len(fields)*len(e)) if e else float(not a),
            "exact_records": set(a) == set(e) and matches == len(fields)*len(e)}


def offline(dataset, policy):
    total, exact, invalid = 0, 0, 0
    from .contracts import to_model, to_page, validate_action
    for line in Path(dataset).read_text().splitlines():
        row = json.loads(line)
        prompt, expected = row["messages"][:-1], json.loads(row["messages"][-1]["content"])
        total += 1
        try:
            actual = validate_action(to_page(policy.predict(prompt), row["observation"]), row["observation"],
                                     row["domains"], row.get("record_type"))
            exact += to_model(actual, row["observation"]) == expected
        except Exception:
            invalid += 1
    if not total:
        raise ValueError("Empty evaluation dataset")
    return {"examples": total, "action_exact_match": exact/total, "invalid_rate": invalid/total}
