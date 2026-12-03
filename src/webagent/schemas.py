"""Record types a task can ask for. A task selects one with ``record_type``.

Field kinds: ``text`` (non-empty string), ``text?`` (string or null),
``int`` (non-negative integer), ``url`` (allowed-domain URL), or a list of
allowed string values. Every record also carries ``evidence``: exact outline
text that contains the value of the ``label`` field. ``url`` identifies a record.
"""
import json

# url comes first in every schema, so the model picks the item by copying its URL from the
# outline. With the label first, a quoted instruction prefix ("excalidraw-") ends in a bare
# "-" token; copying it made only names that tokenize as "-"+rest reachable (v9/v10 got 1/13).
SCHEMAS = {
    "repository": {"label": "name", "fields": {"url": "url", "name": "text", "description": "text?"}},
    "issue": {"label": "title", "fields": {"url": "url", "number": "int", "title": "text",
                                           "state": ["open", "closed"]}},
    "pull_request": {"label": "title", "fields": {"url": "url", "number": "int", "title": "text",
                                                  "state": ["open", "closed", "merged"]}},
    "release": {"label": "tag", "fields": {"url": "url", "tag": "text", "title": "text?"}},
    "file": {"label": "name", "fields": {"url": "url", "name": "text", "type": ["file", "folder"]}},
}
DEFAULT = "repository"


def ordered(record, record_type=None):
    """The record with its keys in schema order, evidence last (as the model should write it)."""
    keys = list(schema(record_type)["fields"]) + ["evidence"]
    return {**{k: record[k] for k in keys if k in record}, **{k: v for k, v in record.items() if k not in keys}}


def schema(record_type=None):
    try:
        return SCHEMAS[record_type or DEFAULT]
    except KeyError:
        raise ValueError(f"Unknown record_type {record_type!r}; expected one of {', '.join(SCHEMAS)}") from None


def describe(record_type=None):
    """Prompt lines: an extract example and the field rules for this record type."""
    spec = schema(record_type)
    example, rules = {}, []
    for field, kind in spec["fields"].items():
        if isinstance(kind, list):
            example[field] = kind[0]
            rules.append(f"{field} ({'|'.join(kind)})")
        else:
            example[field] = {"text": "...", "text?": None, "int": 123, "url": "https://..."}[kind]
            rules.append(field + {"text": "", "text?": " (null if not displayed)", "int": " (integer)", "url": ""}[kind])
    example["evidence"] = f"exact outline text containing {spec['label']}"
    action = json.dumps({"type": "extract", "records": [example]}, ensure_ascii=False, separators=(",", ":"))
    return action, f"Record fields: {', '.join(rules)}, evidence."


def check_record(record, record_type, allowed_url):
    spec = schema(record_type)
    if set(record) != set(spec["fields"]) | {"evidence"}:
        raise ValueError(f"Incorrect {record_type or DEFAULT} record fields")
    for field, kind in spec["fields"].items():
        value = record[field]
        if kind == "text" and not (isinstance(value, str) and value):
            raise ValueError(f"Missing {field}")
        if kind == "text?" and value is not None and not isinstance(value, str):
            raise ValueError(f"{field} must be text or null")
        if kind == "int" and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError(f"{field} must be a non-negative integer")
        if kind == "url" and not (isinstance(value, str) and allowed_url(value)):
            raise ValueError("Record URL outside allowed domains")
        if isinstance(kind, list) and value not in kind:
            raise ValueError(f"{field} must be one of {', '.join(kind)}")
    if not isinstance(record["evidence"], str) or not record["evidence"]:
        raise ValueError("Missing evidence")
    label = str(record[spec["label"]])
    # Outline element names are JSON-quoted, so a title with " appears as \" in evidence.
    if label not in record["evidence"] and json.dumps(label, ensure_ascii=False)[1:-1] not in record["evidence"]:
        raise ValueError(f"{spec['label'].capitalize()} absent from evidence")


def compared_fields(record_type=None):
    """Fields scored against expected records (identity is the URL)."""
    return [f for f in schema(record_type)["fields"] if f != "url"]
