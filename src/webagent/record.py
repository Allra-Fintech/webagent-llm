"""Guided demonstration recorder: one question per field, validated on entry.

The agent loop calls ``set_context`` before ``predict`` so the recorder can
offer element lists and defaults from the exact outline the model would see.
Every action is still checked with ``validate_action`` before it is returned.
"""
import json
import re
from urllib.parse import unquote, urlsplit
from .contracts import allowed_url, require_progress, validate_action
from .outline import FILLABLE, elements
from .schemas import schema

MENU = "[c]lick  [f]ill  [n]avigate  [s]croll  [e]xtract  [d]one  [q]uit  [j]son"


class Retry(Exception):
    """Invalid answer; ask the same question again."""


class GuidedRecorder:
    def __init__(self, ask=input, say=print):
        self.ask, self.say = ask, say
        self.observation, self.domains, self.records, self.step = None, [], [], 0
        self.record_type = None

    def set_context(self, observation, domains, records, record_type=None):
        self.observation, self.domains, self.records = observation, domains, records
        self.record_type = record_type

    # -- prompting helpers -------------------------------------------------
    def _field(self, question, check, default=None):
        """Ask until ``check`` accepts the answer; Enter takes ``default``."""
        suffix = f" [{default}]" if default not in (None, "") else ""
        while True:
            answer = self.ask(f"{question}{suffix}: ").strip()
            if not answer and default is not None:
                answer = default
            try:
                return check(answer)
            except Retry as exc:
                self.say(f"  ✗ {exc}")

    def _confirm(self, question="OK?"):
        return self._field(f"{question} (Y/n)", lambda a: _yes_no(a), default="y")

    def _element(self, question, roles=None):
        found = elements(self.observation)

        def check(answer):
            target = found.get(answer.strip("[]"))
            if target is None:
                raise Retry(f"'{answer}' is not an element ID in the current view")
            if roles and target["role"] not in roles:
                raise Retry(f"{answer} is a {target['role']}, expected one of: {', '.join(sorted(roles))}")
            return answer.strip("[]")
        return self._field(question, check)

    # -- actions -----------------------------------------------------------
    def _click(self):
        return {"type": "click", "target_id": self._element("Element ID to click")}

    def _fill(self):
        target = self._element("Input element ID", FILLABLE)
        text = self._field("Text to type", lambda a: a)
        return {"type": "fill", "target_id": target, "text": text}

    def _navigate(self):
        def check(url):
            if not allowed_url(url, self.domains):
                raise Retry(f"URL must be http(s) on: {', '.join(self.domains)}")
            return url
        return {"type": "navigate", "url": self._field("URL", check)}

    def _scroll(self):
        def check(answer):
            if answer.lower() in ("d", "down"):
                return "down"
            if answer.lower() in ("u", "up"):
                return "up"
            raise Retry("type d (down) or u (up)")
        direction = self._field("Direction d/u", check, default="d")
        window, windows = self.observation.get("window", 0), self.observation.get("windows", 1)
        if (direction == "down" and window >= windows - 1) or (direction == "up" and window == 0):
            where = "below" if direction == "down" else "above"
            self.say(f"  ! No more outline lines {where}: everything on this page is already shown.")
            if not self._field("Scroll anyway, only to load lazy content? (y/N)", _yes_no, default="n"):
                raise Retry("scroll cancelled")
        return {"type": "scroll", "direction": direction}

    def _finish(self, status=None):
        def check(answer):
            for value in ("complete", "blocked", "failed"):
                if answer.lower() in (value, value[0]):
                    return value
            raise Retry("type c (complete), b (blocked) or f (failed)")
        status = status or self._field("Status c/b/f", check, default="c")
        if status == "complete":
            self.say(f"  {len(self.records)} records collected. Finish only after every result page was checked.")
        return {"type": "finish", "status": status}

    def _json(self):
        def check(answer):
            try:
                return json.loads(answer)
            except ValueError as exc:
                raise Retry(f"invalid JSON: {exc}")
        return self._field("Action JSON", check)

    def _extract(self):
        spec = schema(self.record_type)
        lines = self.observation["text"].splitlines()
        links = [(i, e) for i, e in elements(self.observation).items() if e["role"] == "link"]
        if not links:
            raise Retry("no links in this view")
        self.say("  Links in this view:")
        for number, (ref, item) in enumerate(links, 1):
            self.say(f"  {number:>3}. [{ref}] {item['name']}")
        kind = (self.record_type or "repository").replace("_", " ")
        chosen = self._field(f"Which links are {kind} records? (e.g. 1-10,12)", lambda a: _numbers(a, len(links)))
        chosen = self._add_similar(links, lines, chosen)
        shared = {}
        for field, options in spec["fields"].items():
            if isinstance(options, list):
                shared[field] = self._field(f"{field} for all selected ({'/'.join(options)}, or 'each' to ask per item)",
                                            lambda a, o=options: _choice(a, o + ["each"]), default=options[0])
        return {"type": "extract", "records": [self._record(spec, links[n - 1], lines, shared) for n in chosen]}

    def _record(self, spec, link, lines, shared):
        ref, item = link
        index, line = next((n, l) for n, l in enumerate(lines) if l.startswith(f"[{ref}] "))
        name, hint = _strip_kind(item["name"])
        url = _link_url(lines, ref)
        record = {}
        tag = re.search(r"/releases/tag/([^/?#]+)", url)
        if self.record_type == "release" and tag:
            # GitHub release links show the release title; the tag is in the URL.
            record["tag"], record["title"] = unquote(tag[1]), name
        for field, kind in spec["fields"].items():
            if field in record:
                continue
            if field == spec["label"]:
                record[field] = name
            elif kind == "url":
                record[field] = url if allowed_url(url, self.domains) else self._field(f"  URL for {name}", self._url_check)
            elif kind == "int":
                found = re.search(r"/(\d+)(?:[/?#]|$)", url)
                record[field] = int(found[1]) if found else self._field(f"  {field} for {name}", _integer)
            elif isinstance(kind, list):
                value = shared[field]
                if value == "each":
                    guess = hint if hint in kind else kind[0]
                    value = self._field(f"  {field} for {name} ({'/'.join(kind)})", lambda a, o=kind: _choice(a, o), default=guess)
                record[field] = value
            else:
                record[field] = self._text_piece(name, field, lines, index, optional=kind == "text?")
        record["evidence"] = line.split("] ", 1)[1]
        return {field: record[field] for field in [*spec["fields"], "evidence"]}

    def _add_similar(self, links, lines, chosen):
        """Offer unselected links shaped like the chosen ones (same host and parent path).

        Demonstrations should extract every visible item in one action; one-per-step
        extraction teaches the model to exhaust the step budget on long lists.
        """
        def shape(number):
            url = _link_url(lines, links[number - 1][0])
            if not url:
                return None
            parts = urlsplit(url)
            segments = [s for s in parts.path.split("/") if s]
            return parts.hostname, tuple(segments[:-1]), bool(parts.fragment)
        collected = {r["url"].rstrip("/") for r in self.records}
        shapes = {shape(n) for n in chosen} - {None}
        similar = [n for n in range(1, len(links) + 1)
                   if n not in chosen and shape(n) in shapes
                   and _link_url(lines, links[n - 1][0]).rstrip("/") not in collected]
        if not similar:
            return chosen
        names = ", ".join(links[n - 1][1]["name"] for n in similar[:8]) + (" …" if len(similar) > 8 else "")
        self.say(f"  ! {len(similar)} similar links on this view are not selected: {names}")
        self.say("    Extract every visible item in one action, not one per step.")
        if self._field("Add them to this extract? (Y/n)", _yes_no, default="y"):
            return sorted(chosen + similar)
        return chosen

    def _url_check(self, url):
        if not allowed_url(url, self.domains):
            raise Retry(f"URL must be http(s) on: {', '.join(self.domains)}")
        return url

    def _text_piece(self, name, field, lines, index, optional):
        """Offer the text pieces following the link line; Enter means none when optional."""
        following = lines[index + 1] if index + 1 < len(lines) else ""
        pieces = [] if following.startswith(("[", "#", "…")) else following.split(" · ")
        self.say(f"  {name}: " + "  ".join(f"{n}) {p}" for n, p in enumerate(pieces, 1)) if pieces else f"  {name}: (no text after link)")

        def check(answer):
            if answer in ("", "-"):
                if optional:
                    return None
                raise Retry(f"{field} is required")
            if answer.isdigit() and pieces:
                if not 1 <= int(answer) <= len(pieces):
                    raise Retry(f"choose 1-{len(pieces)}")
                return pieces[int(answer) - 1]
            if answer not in self.observation["text"]:
                raise Retry(f"typed {field} must appear exactly in the page")
            return answer
        hint = "number, exact text, or Enter for none" if optional else "number or exact text"
        return self._field(f"    {field.capitalize()}: {hint}", check, default="" if optional else None)

    # -- policy interface --------------------------------------------------
    def predict(self, messages):
        if self.observation is None:
            raise RuntimeError("GuidedRecorder needs set_context() before predict()")
        self.step += 1
        view = ""
        if "… " in self.observation["text"]:
            view = " (more lines above/below: use scroll)"
        self.say(f"\n=== Step {self.step} · {self.observation['url']}{view} ===")
        self.say(self.observation["text"])
        self.say(f"--- {len(self.records)} records collected so far")
        handlers = {"c": self._click, "f": self._fill, "n": self._navigate, "s": self._scroll,
                    "e": self._extract, "d": self._finish, "j": self._json,
                    "q": lambda: self._finish("failed")}
        while True:
            key = self._field(MENU, lambda a: a[:1].lower() if a[:1].lower() in handlers else _retry("unknown choice"))
            try:
                action = handlers[key]()
                validate_action(action, self.observation, self.domains, self.record_type)
                require_progress(action, self.records)
            except (Retry, ValueError) as exc:
                self.say(f"  ✗ {exc}")
                continue
            self.say("  → " + json.dumps(action, ensure_ascii=False))
            if self._confirm():
                return action


def _link_url(lines, ref):
    line = next((l for l in lines if l.startswith(f"[{ref}] ")), "")
    last = line.rsplit(" ", 1)[-1]
    return last if last.startswith("http") else ""


def _strip_kind(name):
    """GitHub file lists name links like "setup.py, (File)"; split off the kind hint."""
    match = re.fullmatch(r"(.*), \((File|Directory)\)", name)
    if not match:
        return name, None
    return match[1], "file" if match[2] == "File" else "folder"


def _choice(answer, options):
    """Accept an option by full name or by an unambiguous prefix (c → closed)."""
    answer = answer.lower()
    if answer in options:
        return answer
    matches = [o for o in options if answer and o.startswith(answer)]
    if len(matches) == 1:
        return matches[0]
    raise Retry(f"choose one of: {', '.join(options)}")


def _integer(answer):
    if not answer.isdigit():
        raise Retry("type a whole number")
    return int(answer)


def _retry(message):
    raise Retry(message)


def _yes_no(answer):
    if answer.lower() in ("y", "yes"):
        return True
    if answer.lower() in ("n", "no"):
        return False
    raise Retry("type y or n")


def _numbers(answer, limit):
    chosen = []
    for part in filter(None, re.split(r"[,\s]+", answer)):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            raise Retry(f"'{part}' is not a number or range")
        start, end = int(match[1]), int(match[2] or match[1])
        if not 1 <= start <= end <= limit:
            raise Retry(f"'{part}' is outside 1-{limit}")
        chosen.extend(n for n in range(start, end + 1) if n not in chosen)
    if not chosen:
        raise Retry("choose at least one link")
    return chosen
