"""Render a raw Playwright AI-mode ARIA snapshot into a compact page outline.

Episodes store the raw snapshot; the outline is derived from it with base
rules plus optional per-site noise rules (``sites/*.json``). Changing rules
therefore needs no re-recording, only a dataset rebuild, and ``rules_hash``
ties datasets and adapters to the rules they were built with.
"""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urljoin, urlsplit

VERSION = 3  # bump whenever rendering changes what the model sees
INTERACTIVE = {"link", "button", "textbox", "searchbox", "combobox", "checkbox", "radio",
               "switch", "tab", "menuitem", "option", "spinbutton", "slider"}
FILLABLE = {"textbox", "searchbox", "combobox", "spinbutton"}
BASE = {"scope": "main", "drop_role": ["img", "separator", "presentation", "none"],
        "drop_name": [], "drop_url": [], "max_chars": 6000}
SITES = Path(__file__).with_name("sites")

_KEY = re.compile(r'(?P<role>[\w/-]+)(?: "(?P<name>(?:[^"\\]|\\.)*)")?(?P<attrs>(?: \[[^\]]*\])*)')
_ELEMENT = re.compile(r'^\[(?P<id>[\w-]+)\] (?P<role>\w+) "(?P<name>(?:[^"\\]|\\.)*)"(?P<disabled> \(disabled\))?', re.M)
_PUNCT = re.compile(r"^[\W_]*$")
_MAX_LINE = 600


@lru_cache(maxsize=None)
def _site_files():
    return tuple((p.name, json.loads(p.read_text())) for p in sorted(SITES.glob("*.json")))


def rules_for(url):
    host = urlsplit(url).hostname or ""
    rules = dict(BASE, drop_role=list(BASE["drop_role"]))
    for _, site in _site_files():
        if host in site.get("hosts", []):
            for key, value in site.items():
                if key == "hosts":
                    continue
                rules[key] = rules.get(key, []) + value if isinstance(value, list) else value
    return rules


def rules_hash():
    payload = json.dumps({"version": VERSION, "base": BASE, "sites": _site_files()}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        try:
            return json.loads(value)
        except ValueError:
            return value[1:-1]
    return value


def _split_entry(entry):
    """Split ``KEY[: inline]`` where KEY may be YAML single-quoted."""
    if entry.startswith("'"):
        end = 1
        while True:
            end = entry.index("'", end)
            if entry[end:end+2] == "''":
                end += 2
                continue
            break
        key, rest = entry[1:end].replace("''", "'"), entry[end+1:]
    else:
        match = _KEY.match(entry)
        key, rest = entry[:match.end()], entry[match.end():]
    if rest.startswith(":"):
        return key, _unquote(rest[1:]) if rest[1:].strip() else None
    return key, None


def parse(snapshot):
    root = {"role": "root", "name": "", "ref": None, "inline": None, "url": None, "children": []}
    stack = [(-1, root)]
    for raw in snapshot.splitlines():
        stripped = raw.lstrip()
        if not stripped.startswith("- "):
            continue
        indent = len(raw) - len(stripped)
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        key, inline = _split_entry(stripped[2:])
        if key.startswith("/"):
            if key == "/url":
                parent["url"] = inline
            continue
        match = _KEY.fullmatch(key)
        if not match:
            continue
        name = (match["name"] or "").replace('\\"', '"').replace("\\\\", "\\")
        ref = re.search(r"\[ref=([\w-]+)\]", match["attrs"] or "")
        node = {"role": match["role"], "name": name, "ref": ref.group(1) if ref else None,
                "inline": inline, "url": None, "children": [], "disabled": "[disabled]" in (match["attrs"] or "")}
        parent["children"].append(node)
        stack.append((indent, node))
    return root


def _find(node, role):
    if node["role"] == role:
        return node
    for child in node["children"]:
        found = _find(child, role)
        if found:
            return found
    return None


def _inner_text(node):
    """Label for unnamed controls: all descendant text joined, e.g. an issue title
    split around a ``code`` element, or an avatar link named only by its image."""
    parts = []
    for child in node["children"]:
        own = child["name"] if not child["children"] else ""
        text = own or child["inline"] or _inner_text(child)
        if text:
            parts.append(text)
    return " ".join(" ".join(parts).split())[:200]


def _lines(node, rules, base_url, out):
    label = node["name"] or (node["inline"] or "")
    if node["role"] in rules["drop_role"] or any(re.search(p, label) for p in rules["drop_name"]):
        return
    if node["url"] and any(re.search(p, node["url"]) for p in rules["drop_url"]):
        return
    if node["role"] in INTERACTIVE and node["ref"]:
        name = node["name"] or node["inline"] or _inner_text(node)
        line = f'[{node["ref"]}] {node["role"]} {json.dumps(name, ensure_ascii=False)}'
        if node.get("disabled"):
            line += " (disabled)"
        if node["url"]:
            line += " " + urljoin(base_url, node["url"])
        if node["role"] in FILLABLE and node["inline"]:
            line += " value=" + json.dumps(node["inline"], ensure_ascii=False)
        out.append(("element", line))
        return
    if not node["children"]:
        text = node["inline"] if node["role"] == "text" else label
        if text and not _PUNCT.match(text):
            out.append(("heading" if node["role"] == "heading" else "text",
                        ("# " if node["role"] == "heading" else "") + " ".join(text.split())))
        return
    for child in node["children"]:
        _lines(child, rules, base_url, out)


def outline_lines(snapshot, url, rules):
    tree = parse(snapshot["aria"] if isinstance(snapshot, dict) else snapshot)
    scope = (rules.get("scope") and _find(tree, rules["scope"])) or tree
    items = []
    _lines(scope, rules, url, items)
    merged = []
    for kind, line in items:
        if kind == "text" and merged and merged[-1][0] == "text" and len(merged[-1][1]) + len(line) < _MAX_LINE:
            merged[-1] = ("text", merged[-1][1] + " · " + line)
        else:
            merged.append((kind, line))
    return [line for _, line in merged]


def render(snapshot, window=0):
    """Return the model-facing observation for one window of the outline."""
    rules = rules_for(snapshot["url"])
    lines = outline_lines(snapshot, snapshot["url"], rules)
    chunks, current, size = [], [], 0
    for line in lines:
        if current and size + len(line) + 1 > rules["max_chars"]:
            chunks.append(current)
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    chunks.append(current)
    window = max(0, min(window, len(chunks) - 1))
    above = sum(len(c) for c in chunks[:window])
    below = sum(len(c) for c in chunks[window+1:])
    body = ([f"… {above} lines above (scroll up)"] if above else []) + chunks[window] + \
           ([f"… {below} more lines below (scroll down)"] if below else [])
    return {"url": snapshot["url"], "text": "\n".join(body), "window": window, "windows": len(chunks)}


def elements(observation):
    return {m["id"]: {"role": m["role"], "name": json.loads('"' + m["name"] + '"'), "disabled": bool(m["disabled"])}
            for m in _ELEMENT.finditer(observation["text"])}
