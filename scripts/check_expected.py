"""Check tasks/eval expected answers against what GitHub actually shows in the browser.

    python scripts/check_expected.py [--headed] [names...]

Repository tasks: reads every page of https://github.com/orgs/<org>/repositories
(the same outline the model sees) and applies the task's rule (all, prefix,
contains, first N in page order). Release tasks: the tag links on the first
releases page. Prints differences in URLs and in descriptions. With --write, a repository task
whose URL set differs is rewritten from the page (descriptions from the GitHub
API): use it right before an evaluation, since "first N" follows push order.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

from webagent.browser import Browser
from webagent.outline import elements, render

ROOT = Path(__file__).resolve().parent.parent
# Rules for each eval task: which items the instruction asks for.
RULES = {
    "excalidraw-all": ("excalidraw", None),
    "excalidraw-prefix": ("excalidraw", ("prefix", "excalidraw-")),
    "remix-run-react": ("remix-run", ("contains", "react")),
    "vitejs-docs": ("vitejs", ("prefix", "docs-")),
    "vitejs-first5": ("vitejs", ("first", 5)),
    "42dot-from-vitejs": ("42dot", None),
    "vite-releases-page1": ("release", "vitejs/vite"),
}


def views(browser, url):
    """Yield every outline window of the page at url."""
    browser.open(url)
    snapshot = browser.observe()
    first = render(snapshot, 0)
    for window in range(first["windows"]):
        yield render(snapshot, window)


def page_items(observation, pattern):
    lines = observation["text"].splitlines()
    for ref, item in elements(observation).items():
        index = next(n for n, l in enumerate(lines) if re.match(rf"^(?:\d+\. |   )?\[{re.escape(ref)}\] ", l))
        url = item["url"] or ""
        if item["role"] == "link" and re.fullmatch(pattern, url):
            after = lines[index + 1].removeprefix("   ") if index + 1 < len(lines) else ""
            pieces = after.split(" · ")
            desc = pieces[1] if pieces[0].startswith("Public") and len(pieces) > 1 else None
            yield item["name"], url, desc


def org_repos(browser, org):
    """All repositories in page order, following ?page=N until a page adds nothing."""
    found = []
    for page in range(1, 20):
        added = 0
        for observation in views(browser, f"https://github.com/orgs/{org}/repositories?page={page}"):
            for name, url, desc in page_items(observation, rf"https://github\.com/{org}/[^/?#]+"):
                if url not in {u for _, u, _ in found}:
                    found.append((name, url, desc))
                    added += 1
        if not added:
            break
    return found


def release_tags(browser, repo):
    found = []
    for observation in views(browser, f"https://github.com/{repo}/releases"):
        for name, url, _ in page_items(observation, rf"https://github\.com/{re.escape(repo)}/releases/tag/[^/]+"):
            if url not in {u for _, u, _ in found}:
                found.append((name, url, None))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--write", action="store_true", help="rewrite mismatched repository answers from the page")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    cache = {}
    with Browser(["github.com"], args.headed) as browser:
        for name, (source, rule) in RULES.items():
            if args.names and name not in args.names:
                continue
            task = json.loads((ROOT / "tasks/eval" / f"{name}.json").read_text())
            if source == "release":
                items = release_tags(browser, rule)
            else:
                if source not in cache:
                    cache[source] = org_repos(browser, source)
                items = cache[source]
                if rule and rule[0] == "first":
                    items = items[:rule[1]]
                elif rule:
                    kind, value = rule
                    items = [i for i in items if (i[0].lower().startswith(value) if kind == "prefix" else value in i[0].lower())]
            page = {url.rstrip("/"): (label, desc) for label, url, desc in items}
            expected = {r["url"].rstrip("/"): r for r in task["expected"]}
            missing, extra = sorted(set(page) - set(expected)), sorted(set(expected) - set(page))
            status = "OK" if not missing and not extra else "MISMATCH"
            print(f"{name:22} {status:9} page {len(page):3}  expected {len(expected):3}", flush=True)
            for url in missing:
                print(f"    on page, not expected: {url}")
            for url in extra:
                print(f"    expected, not on page: {url}")
            if args.write and status == "MISMATCH" and source != "release":
                out = subprocess.check_output(["gh", "api", "--paginate", f"orgs/{source}/repos?per_page=100&type=public",
                                               "--jq", ".[] | {html_url, description}"], text=True)
                api = {r["html_url"].lower(): r["description"] for r in map(json.loads, out.splitlines())}
                task["expected"] = [{"name": label, "url": url,
                                     "description": api.get(url.lower()) and " ".join(api[url.lower()].split())}
                                    for label, url, _ in items]
                path = ROOT / "tasks/eval" / f"{name}.json"
                path.write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
                print(f"    rewrote {path.relative_to(ROOT)} from the page")
            if source != "release":
                for url in sorted(set(page) & set(expected)):
                    shown, wanted = page[url][1], expected[url]["description"]
                    # No description: the language takes that slot, so only compare described repos.
                    # Long ones are cut with "…" on the page.
                    if wanted is None or shown == wanted or (shown and shown.endswith("…")
                                                            and wanted.startswith(shown[:-1].rstrip())):
                        continue
                    if shown != wanted:
                        print(f"    description differs {url.rsplit('/', 1)[-1]}: page {shown!r} / expected {wanted!r}")


if __name__ == "__main__":
    main()
