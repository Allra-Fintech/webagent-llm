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

VERSION = 11  # bump whenever rendering changes what the model sees
INTERACTIVE = {"link", "button", "textbox", "searchbox", "combobox", "checkbox", "radio",
               "switch", "tab", "menuitem", "option", "spinbutton", "slider"}
FILLABLE = {"textbox", "searchbox", "combobox", "spinbutton"}
# Repeated sibling containers of these roles are list items (records): a GitHub repository
# list is list > listitem, a releases page is a run of region elements, a file table is rows.
ITEM_ROLES = {"listitem", "region", "article", "row"}
MIN_ITEMS = 3
BASE = {"scope": "main", "drop_role": ["img", "separator", "presentation", "none"],
        "drop_name": [], "drop_url": [], "max_chars": 6000, "item_lines": 4}
SITES = Path(__file__).with_name("sites")

_KEY = re.compile(r'(?P<role>[\w/-]+)(?: "(?P<name>(?:[^"\\]|\\.)*)")?(?P<attrs>(?: \[[^\]]*\])*)')
_ELEMENT = re.compile(r'^(?:\d+\. |   )?\[(?P<id>[\w-]+)\] (?P<role>\w+) "(?P<name>(?:[^"\\]|\\.)*)"'
                      r'(?P<disabled> \(disabled\))?(?P<rest>.*)$', re.M)
_URL = re.compile(r" (https?://\S+)")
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


def _lines(node, rules, base_url, out, in_nav=False, in_item=False):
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
    in_nav = in_nav or node["role"] == "navigation"  # menus and tabs are not records
    roles = [child["role"] for child in node["children"]]
    item_roles = set() if in_nav else {r for r in ITEM_ROLES if roles.count(r) >= MIN_ITEMS}
    if in_item and not in_nav and node["role"] == "list" and "listitem" in roles:
        # Inside an item a short list still holds items: a day with only 2 commits is not 2
        # lines of its day group (the second commit was folded into "… N more lines").
        item_roles.add("listitem")
    number = 0
    for child in node["children"]:
        if child["role"] in item_roles:
            inner = []
            _lines(child, rules, base_url, inner, in_item=True)
            if any(k == "item" for k, _ in inner) and not any(k == "element" for k, _ in inner):
                # A bare group of items (commits of one day under a heading): its items are the items.
                out.extend(inner)
            elif inner:
                number += 1
                out.append(("item", (number, inner)))
        else:
            _lines(child, rules, base_url, out, in_nav, in_item)


def _merge(entries):
    merged = []
    for kind, line in entries:
        if kind == "text" and merged and merged[-1][0] == "text" and len(merged[-1][1]) + len(line) < _MAX_LINE:
            merged[-1] = ("text", merged[-1][1] + " · " + line)
        else:
            merged.append((kind, line))
    return merged


def _flatten(entries):
    """Lists inside an item (bullets in release notes) become the item's own lines."""
    out = []
    for kind, value in entries:
        out.extend(_flatten(value[1]) if kind == "item" else [(kind, value)])
    return out


def _item_block(number, entries, rules):
    """One list item as a numbered block: first line numbered, the rest indented.

    A heading that repeats a link name in the item (a release's "# v1.2" over its link) is
    dropped, and lines past ``item_lines`` are collapsed: records are read from the item's
    link and the text right after it, while release notes and the like only push the next
    items out of the window.
    """
    entries = _flatten(entries)
    names = {m["name"] for kind, line in entries if kind == "element" for m in [_ELEMENT.match(line)] if m}
    lines = [line for kind, line in _merge(entries)
             if not (kind == "heading" and json.dumps(line[2:], ensure_ascii=False)[1:-1] in names)]
    limit = rules["item_lines"]
    if len(lines) > limit:
        lines = lines[:limit] + [f"… {len(lines) - limit} more lines in this item"]
    return [f"{number}. {lines[0]}"] + ["   " + line for line in lines[1:]]


def outline_blocks(snapshot, url, rules):
    """Outline as blocks that windows never split: one per list item, one per other line."""
    tree = parse(snapshot["aria"] if isinstance(snapshot, dict) else snapshot)
    scope = (rules.get("scope") and _find(tree, rules["scope"])) or tree
    entries = []
    _lines(scope, rules, url, entries)
    blocks, loose = [], []
    for kind, value in entries + [("end", None)]:
        if kind in ("item", "end"):
            blocks.extend([line] for _, line in _merge(loose))
            loose = []
            if kind == "item":
                blocks.append(_item_block(*value, rules))
        else:
            loose.append((kind, value))
    return blocks


def outline_lines(snapshot, url, rules):
    return [line for block in outline_blocks(snapshot, url, rules) for line in block]


SIGN_IN = re.compile(r"(sign|log) ?in", re.I)


def _sign_in_link(node):
    if node["role"] in ("link", "button") and node["ref"] and SIGN_IN.fullmatch(node["name"].strip()):
        return node
    return next((found for child in node["children"] for found in [_sign_in_link(child)] if found), None)


def session_lines(snapshot, url, rules):
    """A signed-out page's header "Sign in" link, which the ``main`` scope hides: "# Not signed in" plus the
    link. Logged out, GitHub answers ``review-requested:@me`` with "Open (0)", so the model has to see
    that it is not signed in to ask the user to sign in instead of answering "none"."""
    tree = parse(snapshot["aria"] if isinstance(snapshot, dict) else snapshot)
    scope = rules.get("scope") and _find(tree, rules["scope"])
    banner = _find(tree, "banner")
    link = scope and banner and _sign_in_link(banner)
    if not link:
        return []
    out = []
    _lines(link, dict(rules, drop_name=[], drop_url=[]), url, out)
    return ["# Not signed in"] + [line for _, line in out]


def _find_named(node, role, name):
    if node["role"] == role and node["name"] == name:
        return node
    return next((found for child in node["children"] for found in [_find_named(child, role, name)] if found), None)


def _contains(node, target):
    return node is target or any(_contains(child, target) for child in node["children"])


def _error_image(node, pattern):
    if node["role"] == "img" and re.search(pattern, node["name"]):
        return True
    return any(_error_image(child, pattern) for child in node["children"])


def not_found_lines(snapshot, url, rules):
    """"# Page not found (404)" when the page says so only in a picture (``not_found_img``: regex on its name).
    Images are dropped, so GitHub's 404 page was just a search box and the model answered from it ("no archived
    repositories") as if it were the page it asked for."""
    if not rules.get("not_found_img"):
        return []
    tree = parse(snapshot["aria"] if isinstance(snapshot, dict) else snapshot)
    scope = rules.get("scope") and _find(tree, rules["scope"])
    return ["# Page not found (404)"] if _error_image(scope or tree, rules["not_found_img"]) else []


def _outer_menus(node, scope, hidden):
    """Outermost named ``navigation`` landmarks outside ``scope`` and the page footer, in page order."""
    if node is scope or node["role"] == "contentinfo":
        return []
    if node["role"] == "navigation" and node["name"]:
        return [] if node["name"] in hidden else [node]
    return [menu for child in node["children"] for menu in _outer_menus(child, scope, hidden)]


def pinned_lines(snapshot, url, rules):
    """Landmarks outside the ``main`` scope that every window shows on top.

    On a site with ``hidden_menus`` that is every navigation menu except the ones named there. Listing the
    menus to show instead kept missing some: GitHub's repository tabs (the model answered "Actions status"
    from /settings), then the filters of an organization's repository list (it made up ``?type=archived``).
    ``pinned`` adds landmarks of other roles as [role, name] pairs."""
    if "hidden_menus" not in rules and not rules.get("pinned"):
        return []
    tree = parse(snapshot["aria"] if isinstance(snapshot, dict) else snapshot)
    scope = rules.get("scope") and _find(tree, rules["scope"])
    nodes = _outer_menus(tree, scope, rules["hidden_menus"]) if scope and "hidden_menus" in rules else []
    for role, name in rules.get("pinned", []):
        node = _find_named(tree, role, name)
        if node and not (scope and _contains(scope, node)):
            nodes.append(node)
    out = []
    for node in nodes:
        entries = []
        _lines(node, rules, url, entries, in_nav=True)  # a pinned list is a menu, not numbered records
        lines = [line for _, line in _merge(entries)]
        if lines:
            out += [f"# {node['name']} {node['role']}"] + lines
    return out


def render(snapshot, window=0):
    """Return the model-facing observation for one window of the outline.

    Session and pinned lines sit above every window and outside its size budget, so they never move window breaks."""
    rules = rules_for(snapshot["url"])
    chunks, current, size = [], [], 0
    for block in outline_blocks(snapshot, snapshot["url"], rules):
        length = sum(len(line) + 1 for line in block)
        if current and size + length > rules["max_chars"]:
            chunks.append(current)
            current, size = [], 0
        current.extend(block)
        size += length
    chunks.append(current)
    window = max(0, min(window, len(chunks) - 1))
    above = sum(len(c) for c in chunks[:window])
    below = sum(len(c) for c in chunks[window+1:])
    body = not_found_lines(snapshot, snapshot["url"], rules) + \
           session_lines(snapshot, snapshot["url"], rules) + pinned_lines(snapshot, snapshot["url"], rules) + \
           ([f"… {above} lines above (scroll up)"] if above else []) + chunks[window] + \
           ([f"… {below} more lines below (scroll down)"] if below else [])
    return {"url": snapshot["url"], "text": "\n".join(body), "window": window, "windows": len(chunks)}


def elements(observation):
    """Elements in the view by ID: role, name, disabled, url (or None) and their line
    without the ID prefix (``link "name" https://...``)."""
    found = {}
    for m in _ELEMENT.finditer(observation["text"]):
        url = _URL.match(m["rest"])
        found[m["id"]] = {"role": m["role"], "name": json.loads('"' + m["name"] + '"'), "disabled": bool(m["disabled"]),
                          "url": url[1] if url else None,
                          "line": m.group(0)[m.group(0).index("] ") + 2:]}
    return found


_QUOTED = re.compile(r'"([^"]{4,})"|“([^”]{4,})”')
_RECORD_URL = re.compile(r"^https://github\.com/[\w.-]+/([\w.-]+)(/(?:pull|issues|commit)/\w+)?/?$")


def _names_link(task, quoted, element):
    """Whether the instruction names this repository, pull request, issue or commit link."""
    match = _RECORD_URL.match(element["url"] or "") if element["role"] == "link" else None
    if not match:
        return False
    name = " ".join(element["name"].lower().split())
    if match[2]:
        # A quoted single word is often a label or a search term: it has to be the whole name.
        return any(q == name or (" " in q and q in name) for q in quoted) or (len(name.split()) >= 3 and name in task)
    repo = re.escape(match[1].lower())
    if not re.search(rf"(?<![\w./-]){repo}(?![\w/-])", task):
        return False
    # "click" or "history" is also a plain word: then only "click repo" / "repository click" names it.
    return bool(re.search(r"[-_]", match[1]) or re.search(rf"(?<![\w./-]){repo} repo|repo(?:sitory)? {repo}(?![\w/-])", task))


def start_window(snapshot, task):
    """Window to show first: the one with a link the instruction names, when the top window has none.

    The model clicks a named link it sees, but searched GitHub instead of scrolling when the link was
    further down the open page (v31: 1 of 18)."""
    task = " ".join(task.lower().split())
    quoted = [" ".join((a or b).split()) for a, b in _QUOTED.findall(task)]
    window, windows = 0, 1
    while window < windows:
        observation = render(snapshot, window)
        windows = observation["windows"]
        if any(_names_link(task, quoted, e) for e in elements(observation).values()):
            return window
        window += 1
    return 0


def item_pieces(observation, ref):
    """Text pieces of the list item holding element ref (its lines split at " · "); for an
    element outside a list, the line after it."""
    lines = observation["text"].splitlines()
    at = next((n for n, l in enumerate(lines) if re.match(rf"^(?:\d+\. |   )?\[{re.escape(ref)}\] ", l)), None)
    if at is None:
        return []
    if lines[at].startswith("   ") or re.match(r"^\d+\. ", lines[at]):
        start = at
        while start > 0 and lines[start].startswith("   "):
            start -= 1
        end = start + 1
        while end < len(lines) and lines[end].startswith("   "):
            end += 1
        block = [l.strip() for l in lines[start:end]]
    else:
        block = lines[at + 1:at + 2]
    return [piece for line in block for piece in line.split(" · ") if piece]


def mark_collected(text, urls):
    """Append " (collected)" to element lines whose URL is a collected record's."""
    def mark(m):
        url = _URL.match(m["rest"])
        return m.group(0) + " (collected)" if url and url[1].rstrip("/") in urls else m.group(0)
    return _ELEMENT.sub(mark, text) if urls else text
