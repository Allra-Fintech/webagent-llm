"""Record types a task can ask for. A task selects one with ``record_type``.

Field kinds: ``text`` (non-empty string), ``text?`` (string or null),
``int`` (non-negative integer), ``url`` (allowed-domain URL), or a list of
allowed string values. ``url`` identifies a record.

The model picks a record by the ID of its link in the outline (``ref``) and writes only
the ``model`` fields; the runtime reads the rest from that link (``from_link``). Copying
names and URLs token by token went wrong in ways the page did not explain: a quoted prefix
"excalidraw-" ends in a bare "-" token, and copying it reached only excalidraw-embed (v9-v15);
after collected tags "v8.4.1", "v8.4.0" the next copied tag was another v8 one, skipping
create-vite@9.4.0. Stored records keep every field plus ``evidence``: the link's outline line.
"""
import json
import re
from urllib.parse import unquote

SCHEMAS = {
    "repository": {"label": "name", "fields": {"url": "url", "name": "text", "description": "text?"},
                   "model": ["description"]},
    "issue": {"label": "title", "fields": {"url": "url", "number": "int", "title": "text",
                                           "state": ["open", "closed"]}, "model": ["state"]},
    "pull_request": {"label": "title", "fields": {"url": "url", "number": "int", "title": "text",
                                                  "state": ["open", "closed", "merged"]}, "model": ["state"]},
    "release": {"label": "tag", "fields": {"url": "url", "tag": "text", "title": "text?"}, "model": []},
    "file": {"label": "name", "fields": {"url": "url", "name": "text", "type": ["file", "folder"]}, "model": []},
    # Commit titles are split into several links around "(#123)"; only the SHA is scored.
    "commit": {"label": "sha", "fields": {"url": "url", "sha": "text", "title": "text"}, "model": [],
               "compare": ["sha"]},
    # A file in a commit or pull request diff; its link is the file tree's "#diff-<sha256(path)>" anchor.
    "changed_file": {"label": "name", "fields": {"url": "url", "name": "text"}, "model": [],
                     "identity": r"#diff-[0-9a-f]{64}$"},  # the commit may be in the URL as a short or full SHA
    "project": {"label": "name", "fields": {"url": "url", "number": "int", "name": "text"}, "model": []},
}
DEFAULT = "repository"


def ordered(record, record_type=None):
    """The record with its keys in schema order, evidence last."""
    keys = list(schema(record_type)["fields"]) + ["evidence"]
    return {**{k: record[k] for k in keys if k in record}, **{k: v for k, v in record.items() if k not in keys}}


def strip_kind(name):
    """GitHub file lists name links like "setup.py, (File)"; split off the kind hint."""
    match = re.fullmatch(r"(.*), \((File|Directory)\)", name)
    if not match:
        return name, None
    return match[1], "file" if match[2] == "File" else "folder"


def from_link(link, given, record_type=None):
    """Full record from an outline link (``elements()`` entry) and the model-written fields."""
    kind = record_type or DEFAULT
    url, name = link["url"], link["name"]
    if not url:
        raise ValueError("ref is not a link with a URL")
    record = {"url": url}
    if kind == "repository":
        # The name comes from the URL: search results split link names at highlights ("pallets/ click").
        path = re.fullmatch(r"https?://[^/]+/([^/?#]+)/([^/?#]+)/?", url)
        if not path or path[1] in ("orgs", "users", "search", "topics", "settings", "sponsors"):
            raise ValueError("ref is not a repository link")
        record.update(name=unquote(path[2]), description=given["description"])
    elif kind == "release":
        tag = re.search(r"/releases/tag/([^/?#]+)", url)
        if not tag:
            raise ValueError("ref is not a release link")
        record.update(tag=unquote(tag[1]), title=name)  # release links show the title; the tag is in the URL
    elif kind in ("issue", "pull_request"):
        number = re.search(r"/(\d+)(?:[/?#]|$)", url)
        if not number:
            raise ValueError(f"ref is not a numbered {kind.replace('_', ' ')} link")
        record.update(number=int(number[1]), title=name, state=given["state"])
    elif kind == "commit":
        sha = re.search(r"/commit/([0-9a-f]{7,40})(?:[/?#]|$)", url)
        if not sha:
            raise ValueError("ref is not a commit link")
        record.update(sha=sha[1], title=name.strip().removesuffix("(").strip() or sha[1][:7])
    elif kind == "changed_file":
        if not re.search(r"/(commit/[0-9a-f]+|pull/\d+/files)#diff-[0-9a-f]{64}$", url):
            raise ValueError("ref is not a changed-file link")
        record.update(name=name)
    elif kind == "project":
        number = re.search(r"/projects/(\d+)/?$", url)
        if not number:
            raise ValueError("ref is not a project link")
        record.update(number=int(number[1]), name=name)
    elif kind == "file":
        base, hint = strip_kind(name)
        if not hint:
            raise ValueError("ref is not a file or folder link")
        record.update(name=base, type=hint)
    record["evidence"] = link["line"]
    return ordered(record, record_type)


def schema(record_type=None):
    try:
        return SCHEMAS[record_type or DEFAULT]
    except KeyError:
        raise ValueError(f"Unknown record_type {record_type!r}; expected one of {', '.join(SCHEMAS)}") from None


def describe(record_type=None):
    """Prompt lines: an extract example and the field rules for this record type."""
    spec = schema(record_type)
    example, rules = {"ref": "e12"}, []
    for field in spec["model"]:
        kind = spec["fields"][field]
        if isinstance(kind, list):
            example[field] = kind[0]
            rules.append(f"{field} ({'|'.join(kind)})")
        else:
            example[field] = {"text": "...", "text?": None, "int": 123}[kind]
            rules.append(field + {"text": "", "text?": " (exact page text, null if not displayed)", "int": " (integer)"}[kind])
    action = json.dumps({"type": "extract", "records": [example]}, ensure_ascii=False, separators=(",", ":"))
    derived = [f for f in spec["fields"] if f not in spec["model"]]
    return action, (f"Record fields: ref (ID of the item's link){''.join(', ' + r for r in rules)}; "
                    f"{', '.join(derived)} are read from that link.")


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


def identity(record, record_type=None):
    """What makes two records the same item when scoring: the URL, or the part of it a schema names."""
    url = record["url"].rstrip("/")
    pattern = schema(record_type).get("identity")
    match = pattern and re.search(pattern, url)
    return match[0] if match else url


def compared_fields(record_type=None):
    """Fields scored against expected records (identity is the URL)."""
    spec = schema(record_type)
    return spec.get("compare") or [f for f in spec["fields"] if f != "url"]
