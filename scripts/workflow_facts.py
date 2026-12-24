"""What a GitHub Actions workflow file does, read with regexes (no YAML dependency): triggers, jobs, steps."""
import re


def block(text, key):
    """Lines under a top-level ``key:``, without comments and blanks."""
    lines, inside = [], False
    for line in text.splitlines():
        if re.match(rf"""["']?{key}["']?:""", line):
            inside = True
            continue
        if inside and line.strip() and not line.lstrip().startswith("#"):
            if not line.startswith((" ", "\t", "-")):
                break
            lines.append(line)
    return lines


def children(lines):
    """Keys (or list items) at the first indentation of a block."""
    if not lines:
        return []
    depth = len(lines[0]) - len(lines[0].lstrip())
    out = []
    for line in lines:
        m = re.match(rf"^\s{{{depth}}}(?:- *)?[\"']?([\w-]+)[\"']?\s*(?::.*)?(?:#.*)?$", line)
        if m:
            out.append(m.group(1))
    return out


def parse(text):
    """{"triggers", "jobs", "steps"} of a workflow file, or None when it is not written in the usual layout."""
    inline = re.search(r"""^["']?on["']?:[ \t]*([^\s#].*)$""", text, re.M)
    triggers = re.findall(r"[a-z_]+", inline.group(1)) if inline else children(block(text, "on"))
    jobs = children(block(text, "jobs"))
    if not triggers or not jobs:
        return None
    steps = []
    for m in re.finditer(r"^\s*- +(name|uses|run): *(.+?)\s*$|^\s+- +name: *(.+?)\s*$", text[text.index("jobs:"):], re.M):
        kind, value = m.group(1), (m.group(2) or m.group(3)).split(" #")[0].strip().strip("\"'")
        if kind == "uses":
            value = value.split("@")[0]
        if value and value not in ("|", ">", "|-", ">-") and "${{" not in value and value not in steps:
            steps.append(value)
    return {"triggers": list(dict.fromkeys(triggers)), "jobs": jobs, "steps": steps}
