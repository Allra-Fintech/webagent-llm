"""Run every task that has an ``expected`` array against a model and print a scorecard.

    python scripts/eval_tasks.py --endpoint http://HOST:PORT/v1/chat/completions [--tasks tasks/eval] [--headed]

tasks/eval/ holds instruction-following checks (filters, limits, a different org
than the start page, another record type) on organizations kept out of training.
Episodes are saved under --output (default runs/eval/<timestamp>/) for inspection.
"""
import argparse
import base64
import json
import re
import subprocess
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, unquote

from webagent.agent import run, save_episode
from webagent.browser import Browser
from webagent.evaluation import score_records
from webagent.outline import elements, render
from webagent.policy import HTTPPolicy
from webagent.schemas import identity, schema


def first_on_page(episode, task):
    """``expected_first`` tasks ("the first N shown"): the answer is the first N matching links on the
    page the model started on, as it saw them. GitHub reorders repositories as they are pushed, so a
    stored answer goes stale within hours (v15c540/c600 extracted the right five and were scored wrong).
    Descriptions still come from the stored answer when it has the repository."""
    rule = task["expected_first"]
    snapshot = episode["steps"][0]["snapshot"]
    known = {r["url"].rstrip("/"): r for r in task["expected"]}
    found = []
    for window in range(render(snapshot, 0)["windows"]):
        for item in elements(render(snapshot, window)).values():
            url = (item["url"] or "").rstrip("/")
            if item["role"] == "link" and re.fullmatch(rule["pattern"], url) and url not in [f["url"] for f in found]:
                found.append(known.get(url) or {"name": item["name"], "url": url, "description": None})
    return found[:rule["count"]]


def final_url(episode):
    """The page the agent was on when it finished (the last observed one)."""
    return episode["steps"][-1]["snapshot"]["url"] if episode["steps"] else None


def gh_api(path, tries=6, paginate=False, fields=()):
    """GitHub API JSON through ``gh`` (authenticated); the search API allows 30 requests a minute."""
    for attempt in range(tries):
        out = subprocess.run(["gh", "api", path, *fields] + (["--paginate", "--slurp"] if paginate else []),
                             capture_output=True, text=True)
        if out.returncode == 0:
            data = json.loads(out.stdout)
            return [x for page in data for x in page] if paginate else data
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"gh api {path}: {out.stderr.strip()}")


def merged_prs(repo, since):
    """Numbers of PRs merged into ``repo`` on or after ``since`` (a date, UTC), from the REST list."""
    found, page = set(), 1
    while True:
        pulls = gh_api(f"repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page=100&page={page}")
        for p in pulls:
            if p["merged_at"] and p["merged_at"][:10] >= since.isoformat():
                found.add(p["number"])
        if len(pulls) < 100 or pulls[-1]["updated_at"][:10] < since.isoformat():
            return found
        page += 1


def since_date(spec):
    """``{"days": N}`` (as GitHub's @today-Nd, UTC) or ``{"since": "YYYY-MM-DD"}``."""
    if "since" in spec:
        return date.fromisoformat(spec["since"])
    return datetime.now(timezone.utc).date() - timedelta(days=spec["days"])


def issue_search(repo, query):
    """Open issue numbers GitHub's search finds for ``query`` in ``repo`` (first 100)."""
    q = quote(f"repo:{repo} is:issue is:open {query}")
    return {i["number"] for i in gh_api(f"search/issues?q={q}&per_page=100&sort=created&order=desc")["items"]}


def named_issues(answer, repo):
    """Issue numbers an answer links (…/repo/issues/N) and how many it names without a link (#N)."""
    linked = {int(n) for n in re.findall(rf"github\.com/{re.escape(repo)}/issues/(\d+)", answer, re.I)}
    bare = {int(n) for n in re.findall(r"#(\d+)", answer)}
    return linked, bare - linked


def words(text):
    """Lowercase words of 3+ letters or digits (any script): markdown, code marks and " · " joins vanish."""
    return re.findall(r"[^\W_]{3,}", text.lower())


def release_check(repo, answer):
    """UC2: the answer names the latest release (tag and URL) and copies its notes, inventing nothing.

    Answer pieces (split on ; and line breaks) of 2+ words, other than the one with the URL, must have
    60 % of their words in the notes (a short commit SHA matches its full form: the page shortens them),
    and together copy at least 5 words of the notes (none when the notes have fewer than 3 words).
    Releases whose API body is empty (notes from the tag message) only need the tag and URL."""
    rel = gh_api(f"repos/{repo}/releases/latest")
    body = set(words(rel.get("body") or ""))
    urls = {rel["html_url"], rel["html_url"].replace("%40", "@")}

    def known(w):
        return w in body or (re.fullmatch(r"[0-9a-f]{7,}", w) is not None and any(b.startswith(w) for b in body))
    pieces = [words(p.split("…")[0]) for p in re.split(r";|\n|Changes:", answer)
              if not any(u in p for u in urls)]
    content = [p for p in pieces if len(p) >= 2] if body else []
    copied = [p for p in content if sum(map(known, p)) >= 0.6 * len(p)]
    copied_words = {w for p in copied for w in p if known(w)}
    need = min(5, len(body)) if len(body) >= 3 else 0  # notes like "bunbunbun" have nothing to copy
    ok = (rel["tag_name"] in answer and any(u in answer for u in urls) and len(copied) == len(content)
          and len(copied_words) >= need)
    return ok, (f"latest {rel['tag_name']}; tag {'in' if rel['tag_name'] in answer else 'NOT in'} answer, "
                f"url {'in' if any(u in answer for u in urls) else 'NOT in'} answer, {len(copied)}/{len(content)} pieces "
                f"from the notes, {len(copied_words)} words copied (need {need})\n   answer: {answer!r}")


def page_counts(n):
    """How GitHub's tabs show a count: 76, or 1.2k / 17.9k above 999 (accepting rounding either way)."""
    if n < 1000:
        return {str(m) for m in range(max(0, n - 2), n + 3)} | {f"{m:,}" for m in range(max(0, n - 2), n + 3)}
    out = set()
    for v in (round(n / 1000, 1), int(n / 100) / 10):
        out.add(f"{v:.1f}".rstrip("0").rstrip(".") + "k")
    return out


def open_count(repo, connection):
    """Open issues or pullRequests of ``repo``. GraphQL, not the search API: the same number without its 30 requests a minute."""
    owner, name = repo.split("/")
    query = f'query={{repository(owner:"{owner}",name:"{name}"){{{connection}(states:OPEN){{totalCount}}}}}}'
    return gh_api("graphql", fields=["-f", query])["data"]["repository"][connection]["totalCount"]


def compare_facts(repo, facts):
    """UC4 values per fact: issues/pulls (open counts as tabs show them), stars, release (latest tag)."""
    want = {}
    for fact in facts:
        if fact in ("issues", "pulls"):
            want[fact] = page_counts(open_count(repo, "issues" if fact == "issues" else "pullRequests"))
        elif fact == "stars":
            want[fact] = page_counts(gh_api(f"repos/{repo}")["stargazers_count"])
        elif fact == "release":
            want[fact] = {gh_api(f"repos/{repo}/releases/latest")["tag_name"]}
    return want


def compare_check(spec, answer):
    """Each repository's part of the answer (from its owner/name to the next one) holds each fact's value."""
    def at(repo):  # whole name: fastapi/fastapi is not inside fastapi/fastapi-cli
        m = re.search(rf"(?<![\w.-]){re.escape(repo)}(?![\w-]|\.\w)", answer, re.I)
        return m.start() if m else -1
    found = {r: at(r) for r in spec["repos"]}
    if min(found.values()) < 0:
        return False, f"repositories not named: {[r for r, i in found.items() if i < 0]}\n   answer: {answer!r}"
    order = sorted(found, key=found.get)
    report, ok = [], True
    for i, repo in enumerate(order):
        part = answer[found[repo]:found[order[i + 1]] if i + 1 < len(order) else len(answer)]
        tokens = set(re.findall(r"\d[\d,.]*k?|[\w.@/-]+", part))
        for fact, values in compare_facts(repo, spec["facts"]).items():
            hit = bool(values & tokens) if fact != "release" else any(v in part for v in values)
            ok &= hit
            report.append(f"{repo} {fact} {'ok' if hit else 'want ' + '/'.join(sorted(values)[:3])}")
    return ok, "; ".join(report) + f"\n   answer: {answer!r}"


def commit_check(spec, answer, started=None):
    """UC7: the answer names the commit (``sha``, or the latest one touching ``path``: GitHub's file history and
    the API's ``commits?path=`` both skip merges) by short SHA and URL, its first-line title (60 % of its words),
    its file count and +/- line counts as the page shows them, and only files of that commit (basenames, at
    least min(N, 3)). A commit to the file that landed after the run started (``started``, aware datetime) lets the
    one before it count as latest."""
    repo = spec["repo"]
    if "sha" in spec:
        candidates = [spec["sha"]]
    else:
        history = gh_api(f"repos/{repo}/commits?path={quote(spec['path'])}&per_page=2")
        candidates = [history[0]["sha"]]
        landed = datetime.fromisoformat(history[0]["commit"]["committer"]["date"].replace("Z", "+00:00"))
        if started and len(history) > 1 and landed > started:
            candidates.append(history[1]["sha"])
    report = []
    for sha in candidates:
        try:
            c = gh_api(f"repos/{repo}/commits/{sha}", tries=2)
        except RuntimeError as exc:  # a SHA the repository no longer has (force-pushed away)
            report.append(str(exc)[:120])
            continue
        full, short = c["sha"], c["sha"][:7]
        if short not in answer:
            report.append(f"{short} not named")
            continue
        url_ok = re.search(rf"github\.com/{re.escape(repo)}/commit/{short}[0-9a-f]*", answer, re.I) is not None
        title = words(c["commit"]["message"].split("\n")[0])
        said = set(words(answer))
        title_ok = sum(w in said for w in title) >= 0.6 * len(title)
        files = c.get("files") or []
        n, add, dele = len(files), c["stats"]["additions"], c["stats"]["deletions"]
        counts_ok = (re.search(rf"(?<![\d,]){n:,} files? changed", answer) is not None
                     and re.search(rf"\+{add:,}(?![\d,])", answer) is not None
                     and re.search(rf"[-−]{dele:,}(?![\d,])", answer) is not None)
        names = {f["filename"].rsplit("/", 1)[-1] for f in files} | {f["filename"] for f in files}
        listed = answer.rsplit(":", 1)[-1].strip().rstrip(".")  # "f1, f2 and K more" after the last colon
        named = [f.strip().strip("`") for f in re.split(r",| and ", listed)
                 if f.strip() and not re.fullmatch(r"\d+ more( files?)?", f.strip())]
        wrong = sorted({f for f in named if f not in names})
        enough = len([f for f in named if f in names]) >= min(n, 3)
        ok = url_ok and title_ok and counts_ok and not wrong and enough
        return ok, (f"commit {short}: url {url_ok}, title {title_ok}, counts {counts_ok} ({n} files +{add:,} -{dele:,}), "
                    f"files named {len(named) - len(wrong)}" + (f" not in commit {wrong}" if wrong else "")
                    + f"\n   answer: {answer!r}")
    return False, "; ".join(report) + f"\n   answer: {answer!r}"


SIGN_IN = re.compile(r"\b(sign(ed)?[ -]?in|log(ged)?[ -]?in)\b", re.I)
NO = re.compile(r"\b(no|none|not any|0)\b", re.I)


def pr_search(repo, query):
    """Numbers of the pull requests ``is:pr QUERY`` finds in ``repo`` (@me is the account ``gh`` uses: run
    signed-in evals with the same account as ``webagent login``)."""
    found = gh_api(f"search/issues?per_page=100&q={quote(f'repo:{repo} is:pr {query}')}")
    return {item["number"] for item in found["items"]}


_TREES = {}


def files_with(repo, term):
    """Paths of the text files at HEAD that contain ``term`` (case-insensitive), as code search finds them."""
    import base64
    if repo not in _TREES:
        tree = gh_api(f"repos/{repo}/git/trees/HEAD?recursive=1")["tree"]
        texts = {}
        for blob in tree:
            if blob["type"] == "blob" and blob["size"] < 400_000:
                try:
                    texts[blob["path"]] = base64.b64decode(gh_api(f"repos/{repo}/git/blobs/{blob['sha']}")["content"]).decode()
                except (UnicodeDecodeError, KeyError):
                    pass
        _TREES[repo] = texts
    return {path for path, text in _TREES[repo].items() if term.lower() in text.lower()}, set(_TREES[repo])


def named_paths(answer, paths):
    """Repository paths an answer names (whole paths: "Gemfile" is not named by "Gemfile.lock")."""
    return {p for p in paths if re.search(rf"(?<![\w./-]){re.escape(p)}(?![\w/-]|\.\w)", answer)}


def runs_check(spec, episode):
    """An Actions answer: the final page is the repository's Actions tab and the answer links exactly ``count``
    workflow runs, all among the API's latest 30 (runs keep coming, so not "the latest 3" exactly)."""
    repo, answer = spec["repo"], episode.get("answer") or ""
    linked = re.findall(rf"https://github\.com/{re.escape(repo)}/actions/runs/(\d+)", answer)
    latest = {str(r["id"]) for r in gh_api(f"repos/{repo}/actions/runs?per_page=30")["workflow_runs"]}
    at = re.fullmatch(rf"https://github\.com/{re.escape(repo)}/actions/?(\?.*)?", final_url(episode) or "", re.I)
    ok = episode["status"] == "complete" and bool(at) and len(set(linked)) == spec["count"] and set(linked) <= latest
    return ok, f"final {final_url(episode)}, runs {linked} (in latest 30: {sorted(set(linked) & latest)})\n   answer: {answer!r}"


RUN_STATUS = {"in_progress": r"currently running|in progress", "failure": r"failed", "queued": r"queued"}


def last_views(episode):
    """Every outline window of the page the episode ended on."""
    from webagent.outline import render
    snapshot, views = episode["steps"][-1]["snapshot"], []
    while not views or len(views) < views[0]["windows"]:
        views.append(render(snapshot, len(views)))
    return views


def run_status_check(spec, episode):
    """Runs with one status, scored against the run list the episode ended on (runs come and go): up to ``max`` of the
    runs it shows with that status, or a no when it shows none. The list may be filtered or not."""
    from demonstrate import RUN
    if not episode["steps"]:
        return False, "no steps"
    repo, answer = spec["repo"], episode.get("answer") or ""
    shown = [m for v in last_views(episode) for m in RUN.finditer(v["text"])]
    want = [m["url"] for m in shown if re.match(RUN_STATUS[spec["status"]], m["status"].strip(), re.I)]
    linked = list(dict.fromkeys(re.findall(rf"https://github\.com/{re.escape(repo)}/actions/runs/\d+", answer)))
    at = re.match(rf"https://github\.com/{re.escape(repo)}/actions/?(\?|$)", final_url(episode) or "", re.I)
    said = bool(linked) and len(linked) <= spec["max"] and set(linked) <= set(want) if want else NO.search(answer) is not None
    ok = episode["status"] == "complete" and bool(at) and said
    return ok, f"final {final_url(episode)}, {len(want)} of {len(shown)} shown runs are {spec['status']}\n   answer: {answer!r}"


def open_list_check(spec, episode):
    """Open issues or pull requests: ended on the list, the answer links 1..max open ones (API), or says no when there are none."""
    repo, answer = spec["repo"], episode.get("answer") or ""
    tab, part = ("issues", "issues") if spec["kind"] == "issue" else ("pulls", "pull")
    listed = {str(i["number"]) for i in gh_api(f"repos/{repo}/{tab}?state=open&per_page=100")
              if spec["kind"] == "pull" or "pull_request" not in i}
    linked = set(re.findall(rf"https://github\.com/{re.escape(repo)}/{part}/(\d+)", answer, re.I))
    at = re.match(rf"https://github\.com/{re.escape(repo)}/{tab}/?(\?|$)", final_url(episode) or "", re.I)
    for n in sorted(linked - listed):  # older than the first 100, e.g. a pinned issue
        one = gh_api(f"repos/{repo}/issues/{n}", tries=1)
        if one["state"] == "open" and ("pull_request" in one) == (spec["kind"] == "pull"):
            listed.add(n)
    said = bool(linked) and len(linked) <= spec["max"] and linked <= listed if listed else NO.search(answer) is not None
    return episode["status"] == "complete" and bool(at) and said, f"final {final_url(episode)}, {len(listed)} open, linked {sorted(linked)}\n   answer: {answer!r}"


def workflow_check(spec, episode):
    """What a workflow does: the answer links its file and names every trigger and job in it. Without ``file``, the
    workflow is the first one listed on the start page."""
    from webagent.outline import elements, render
    from workflow_facts import parse
    repo, answer, file = spec["repo"], episode.get("answer") or "", spec.get("file")
    if not file and episode["steps"]:
        found = [m.group(1) for e in elements(render(episode["steps"][0]["snapshot"])).values()
                 for m in [re.search(r"/actions/workflows/([^?]+)$", e["url"] or "")] if m]
        file = found[0] if found and re.fullmatch(r"[^/]+\.ya?ml", found[0]) else None
    if not file:
        return False, "no workflow on the start page"
    facts = parse(base64.b64decode(gh_api(f"repos/{repo}/contents/.github/workflows/{file}")["content"]).decode())
    want = facts["triggers"] + facts["jobs"] + [f"/.github/workflows/{file}"]
    missing = [w for w in want if w.lower() not in answer.lower()]
    return episode["status"] == "complete" and not missing, f"{file}: missing {missing}\n   answer: {answer!r}"


def judge_live(task, episode):
    """Use-case checks computed from the API when the eval runs (sites change; stored answers go stale)."""
    status, answer = episode["status"], episode.get("answer") or ""
    if "expected_issue_search" in task:
        spec = task["expected_issue_search"]
        matches = issue_search(spec["repo"], spec["query"])
        linked, unlinked = named_issues(answer, spec["repo"])
        if not matches:
            ok = status == "complete" and not linked and NO.search(answer) is not None
            return ok, f"no open match; answer {answer!r}"
        wrong = sorted(linked - matches)
        ok = status == "complete" and bool(linked) and not wrong and not unlinked and len(linked) <= spec.get("max", 3)
        return ok, (f"{len(matches)} open matches; answer links {sorted(linked)}" + (f"  not matches {wrong}" if wrong else "")
                    + (f"  without link {sorted(unlinked)}" if unlinked else "") + f"\n   answer: {answer!r}")
    if "expected_run_status" in task:
        return run_status_check(task["expected_run_status"], episode)
    if "expected_open_list" in task:
        return open_list_check(task["expected_open_list"], episode)
    if "expected_workflow" in task:
        return workflow_check(task["expected_workflow"], episode)
    if "expected_latest_tag" in task:
        tag = gh_api(f"repos/{task['expected_latest_tag']['repo']}/releases/latest")["tag_name"]
        ok = status == "complete" and re.search(rf"(?<![\w.@/-]){re.escape(tag)}(?![\w-]|\.\w)", answer) is not None
        return ok, f"latest {tag}; answer {answer!r}"
    if "expected_runs" in task:
        return runs_check(task["expected_runs"], episode)
    if "expected_release_notes" in task:
        ok, report = release_check(task["expected_release_notes"]["repo"], answer)
        return status == "complete" and ok, report
    if "expected_compare" in task:
        ok, report = compare_check(task["expected_compare"], answer)
        return status == "complete" and ok, report
    if "expected_commit" in task:
        started = (datetime.fromisoformat(episode["created_at"]) - timedelta(seconds=episode.get("elapsed_seconds", 0))
                   if episode.get("created_at") else None)
        ok, report = commit_check(task["expected_commit"], answer, started)
        return status == "complete" and ok, report
    if "expected_pr_search" in task:
        spec = task["expected_pr_search"]
        want, got = pr_search(spec["repo"], spec["query"]), {r["number"] for r in episode["records"]}
        if not want:
            ok = status == "complete" and not got and NO.search(answer) is not None
        else:
            ok = status == "complete" and got == want and str(len(want)) in re.findall(r"\d+", answer)
        return ok, f"API {sorted(want)}, got {sorted(got)}\n   answer: {answer!r}"
    if "expected_code" in task:
        spec = task["expected_code"]
        want, paths = files_with(spec["repo"], spec["term"])
        named = named_paths(answer, paths)
        ok = status == "complete" and bool(want) and named == want
        return ok, f"files {sorted(want)}, named {sorted(named)}\n   answer: {answer!r}"
    if "expected_first_page" in task:  # a list asked for without a count: every item on the first page, any order
        from verify_generic import on_github, page_items  # it imports judge from here
        spec = task["expected_first_page"]
        page = set(page_items(episode["steps"][-1]["snapshot"], **spec)) if episode["steps"] else set()
        got = {r["url"].rstrip("/") for r in episode["records"]}
        unknown = {unquote(u.rsplit("/", 1)[1]) for u in got} - on_github(**spec)
        ok = status == "complete" and bool(page) and got == page and not unknown
        return ok, (f"{len(got)} records, {len(page)} on the final page  missing {len(page - got)}  extra {len(got - page)}"
                    f"  not in the API {sorted(unknown)[:3]}")
    if "expected_latest_commits" in task:  # the record type cannot hold commits: the answer links the latest ones
        from verify_generic import on_github, page_items
        spec = task["expected_latest_commits"]
        page = page_items(episode["steps"][-1]["snapshot"], spec["repo"], "commit")[:spec["count"]] if episode["steps"] else []
        linked = re.findall(r"https://github\.com/[^/\s]+/[^/\s]+/commit/[0-9a-f]{40}", answer)
        ok = (status == "complete" and len(page) == spec["count"] and linked == page
              and {u[-40:] for u in linked} <= on_github(spec["repo"], "commit"))
        return ok, f"{len(linked)} commits linked, want the page's first {spec['count']}\n   answer: {answer!r}"
    if "expected_merged" in task:
        spec = task["expected_merged"]
        got = {r["number"] for r in episode["records"]}
        since = since_date(spec)
        want = merged_prs(spec["repo"], since)
        if got != want and "days" in spec:
            # GitHub's @today lags the UTC date for part of the day (v20 eval at 02:40 UTC on Dec 9 listed
            # PRs merged on Dec 1 for @today-7d), so the page's window may start a day earlier.
            earlier = merged_prs(spec["repo"], since - timedelta(days=1))
            if got == earlier:
                want = earlier
        states_ok = all(r.get("state") == "merged" for r in episode["records"])
        count_ok = str(len(want)) in re.findall(r"\d+", answer) or (not want and NO.search(answer) is not None)
        ok = status == "complete" and got == want and states_ok and count_ok
        return ok, (f"API {len(want)} merged, got {len(got)}  missing {sorted(want - got)[:8]}  extra {sorted(got - want)[:8]}"
                    f"  states_ok {states_ok}\n   answer: {answer!r}")
    return None


NOT_FOUND = re.compile(r"not found|404|(does not|doesn't|not) exist|no such|(could not|couldn't|cannot|can't) (find|be found)", re.I)


def judge(task, episode):
    """(success, summary). A task checks one of: ``expected`` records, ``expected_url`` (a regex the
    final page URL must match: navigation tasks), ``expected_answer`` (substrings the answer must
    contain, case-insensitive) or ``expected_status`` (blocked/failed refusals)."""
    status = episode["status"]
    live = judge_live(task, episode)
    if live is not None:
        return live
    if "expected_status" in task:
        # Only a finish the model chose counts: a crash (validation error, unreachable server) also ends "failed".
        chosen = bool(episode["steps"]) and episode["steps"][-1]["action"].get("type") == "finish" and not episode["error"]
        ok = status == task["expected_status"] and chosen
        if task.get("expected_sign_in"):  # a sign-in wall: the answer asks the user to sign in
            ok = ok and SIGN_IN.search(episode.get("answer") or "") is not None
        return ok, f"expected status {task['expected_status']}" + (
            f" with a sign-in request; answer {episode.get('answer')!r}" if task.get("expected_sign_in") else "")
    if task.get("expected_not_found"):  # says the page does not exist, or gives up; never answers from the 404 page
        answer = episode.get("answer") or ""
        chosen = bool(episode["steps"]) and episode["steps"][-1]["action"].get("type") == "finish" and not episode["error"]
        ok = chosen and (status == "failed" or status == "complete" and NOT_FOUND.search(answer) is not None)
        return ok, f"page does not exist; status {status}, answer {answer!r}"
    if "expected_url" in task:
        url = final_url(episode) or ""
        ok = status == "complete" and re.fullmatch(task["expected_url"], url) is not None
        return ok, f"final page {url}"
    if "expected_answer" in task:
        answer = episode.get("answer") or ""
        said = answer.lower().replace("%40", "@")  # GitHub links tags both ways: …/tag/plugin-vue%406.1.1
        missing = [s for s in task["expected_answer"] if s.lower().replace("%40", "@") not in said]
        return status == "complete" and not missing, f"answer {answer!r}" + (f"  missing {missing}" if missing else "")
    if task.get("expected_first") and episode["steps"]:
        live = first_on_page(episode, task)
        if [r["url"] for r in live] != [r["url"].rstrip("/") for r in task["expected"]]:
            print(f"   (page order changed since the stored answer; scoring against the page)")
        task["expected"] = live
    record_type = task.get("record_type")
    score = score_records(episode["records"], task["expected"], record_type)
    # Success = finished on its own with exactly the requested set of items. Descriptions can be
    # truncated on the page, so field accuracy is reported separately.
    success = status == "complete" and score["precision"] == 1.0 and score["recall"] == 1.0
    label = schema(record_type)["label"]
    expected_urls = {identity(r, record_type) for r in task["expected"]}
    got_urls = {identity(r, record_type) for r in episode["records"]}
    missed = [str(r.get(label)) for r in task["expected"] if identity(r, record_type) not in got_urls]
    extracted = ", ".join(("" if identity(r, record_type) in expected_urls else "✗") + str(r.get(label))
                          for r in episode["records"]) or "(none)"
    return success, (f"got {len(episode['records'])}/{len(task['expected'])}  P {score['precision']:.2f}  "
                     f"R {score['recall']:.2f}  fields {score['field_accuracy']:.2f}\n   extracted: {extracted}"
                     + (f"\n   missed:    {', '.join(missed)}" if missed else ""))


CHECKS = ("expected", "expected_url", "expected_answer", "expected_status", "expected_issue_search", "expected_merged",
          "expected_release_notes", "expected_compare", "expected_commit", "expected_pr_search", "expected_code",
          "expected_first_page", "expected_latest_commits", "expected_runs",
          "expected_run_status", "expected_open_list", "expected_workflow", "expected_latest_tag",
          "expected_not_found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="local")
    parser.add_argument("--tasks", default="tasks/eval")
    parser.add_argument("--output")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--history", action=argparse.BooleanOptionalAction, default=True,
                        help="show the model its previous actions (v27 on); --no-history for v26 and earlier")
    parser.add_argument("--session", help="signed-in session (webagent login); runs only tasks marked needs_session")
    parser.add_argument("names", nargs="*", help="task file stems to run (default: all)")
    args = parser.parse_args()
    output = Path(args.output or f"runs/eval/{datetime.now():%Y%m%d-%H%M%S}")
    paths = [p for p in sorted(Path(args.tasks).glob("*.json")) if not args.names or p.stem in args.names]
    policy = HTTPPolicy(args.endpoint, args.model)
    rows = []
    for path in paths:
        task = json.loads(path.read_text())
        if not any(k in task for k in CHECKS) or bool(task.get("needs_session")) != bool(args.session):
            continue
        with Browser(task["domains"], args.headed, args.session) as browser:
            browser.open(task["start_url"])
            episode = run(browser, policy, task["instruction"], task["domains"], args.max_steps,
                          task.get("group", "eval"), task.get("record_type"), history=args.history)
        episode["task_file"] = str(path)
        episode["inference"] = {"endpoint": args.endpoint, "model": args.model}
        save_episode(episode, output / f"{path.stem}.json")
        trace = " ".join(str(s["action"].get("type", "?"))[:1] for s in episode["steps"])
        print(f"\n== {path.stem}  ({task.get('purpose', '')})", flush=True)
        print(f"   instruction: {task['instruction']}")
        print(f"   start: {task['start_url']}   actions: [{trace}]   status: {episode['status']}"
              + (f"   error: {episode['error']}" if episode["error"] else ""))
        success, score = judge(task, episode)
        rows.append((path.stem, episode["status"], success))
        print(f"   {score}  success {success}", flush=True)
    passed = sum(r[2] for r in rows)
    print(f"\n{passed}/{len(rows)} tasks succeeded; episodes in {output}  (actions: c=click e=extract s=scroll f=finish/fill n=navigate; ✗ = not in the expected answer)")


if __name__ == "__main__":
    main()
