"""Generate signed-in tasks (UC5 my review queue, UC6 where is it in our code) on one private repository.

    python scripts/generate_session_tasks.py [--seed 24]

The user chose to teach the signed-in pages on their own private repository (SIGNED_IN_REPOS in
webagent.data): episodes recorded there with `webagent login`'s session are training data, every
other signed-in episode stays refused. Every start page and every page a plan opens is inside that
repository or a code search scoped to it, so the global dashboard and other repositories never show.

  uc5 : "which pull requests wait for my review / did I review / did I open ..." -> the repository's
        pull request search with an @me qualifier -> extract the pull requests (if any) -> finish with
        the count, or say none when the page shows "No pull requests matched your search"
  uc6 : "where is X in the code" -> code search scoped to the repository -> finish naming every file
        that matches, each with its link (to the first matching line)

The repository's files are cached in data/raw/gen8-site.json (gitignored: private content). The
eval tasks (tasks/eval/uc5-*, uc6-*) use other phrasings and other search terms than the demos.
Writes tasks/github/g8-*.json, tasks/eval/uc5-*.json, tasks/eval/uc6-*.json and data/raw/gen8-plans.json;
g8-* and uc6-* are gitignored (search terms from the private repository).
"""
import argparse
import json
import random
import re
from collections import Counter
from urllib.parse import quote

from generate_generic_tasks import GH
from generate_tasks import ROOT

REPO = "nerdyfactory/nerdyfactory.site"
GROUP = "nerdyfactory"
VENDOR = {"scripts/aos.js", "scripts/typed.js", "css/aos.css", "css/normalize.css", "css/skeleton.css", "Gemfile.lock"}

# (kind, query after "is:pr", phrasings for demos, phrasings for eval, what the answer is about)
PR_KINDS = [
    ("queue", "is:open review-requested:@me",
     ["Which pull requests in {repo} are waiting for my review?", "Do I have any review requests in {repo}?",
      "Show my review queue for {repo}.", "Is anything in {repo} waiting on my review?"],
     ["Which PRs in {repo} wait for my review?"],
     "open pull requests waiting for your review"),
    ("reviewed", "reviewed-by:@me",
     ["Which pull requests in {repo} have I reviewed?", "List the pull requests I reviewed in {repo}.",
      "Show the PRs in {repo} that I left a review on.", "How many pull requests in {repo} did I review?"],
     ["What PRs did I review in {repo}?"],
     "pull requests you reviewed"),
    ("authored", "author:@me",
     ["List the pull requests I opened in {repo}.", "Which PRs in {repo} did I create?",
      "Show my pull requests in {repo}.", "How many pull requests have I authored in {repo}?"],
     ["Which pull requests in {repo} are mine?"],
     "pull requests you opened"),
    ("involves", "involves:@me",
     ["Which pull requests in {repo} involve me?", "List every PR in {repo} I was involved in.",
      "Show the pull requests in {repo} where I'm the author, assignee, reviewer or mentioned.",
      "How many pull requests in {repo} involve me?"],
     ["Find all pull requests in {repo} that involve me."],
     "pull requests involving you"),
    ("assigned", "is:open assignee:@me",
     ["Which open pull requests in {repo} are assigned to me?", "Do I have open PRs assigned to me in {repo}?",
      "Show the open pull requests assigned to me in {repo}.", "Is any open pull request in {repo} assigned to me?"],
     ["Are there open PRs assigned to me in {repo}?"],
     "open pull requests assigned to you"),
    ("myopen", "is:open author:@me",
     ["Do I have open pull requests in {repo}?", "List my open PRs in {repo}.",
      "Which of my pull requests in {repo} are still open?", "Show my open pull requests in {repo}."],
     ["Are any of my pull requests in {repo} still open?"],
     "your open pull requests"),
]
CODE = ["Where is {term} in the {repo} code?", "Which files in {repo} contain {term}?",
        "Find {term} in {repo}'s code and tell me the files.", "Where is {term} used in {repo}?",
        "Search {repo} for {term}: which files is it in?", "In which file of {repo} is {term} defined?"]
CODE_EVAL = ["Where can I find {term} in our {repo} code?"]
STARTS = [f"{GH}/{REPO}", f"{GH}/{REPO}/pulls", f"{GH}/{REPO}/issues", f"{GH}/{REPO}/tree/master/css",
          f"{GH}/{REPO}/actions"]
PR_URL = rf"https://github\.com/{re.escape(REPO)}/pull/\d+"


def pulls_url(query):
    return f"{GH}/{REPO}/pulls?q={quote('is:pr ' + query)}"


def code_url(term):
    # The term goes first: with repo: first, v24 began "q=repo" for the term repoToken and dropped the qualifier
    return f"{GH}/search?q={quote(f'{term} repo:{REPO}')}&type=code"


def terms(files, rng):
    """Identifier-like words found (case-insensitively) in 1 to 3 files: code search lists them all on its first view."""
    seen = Counter()
    for path, text in files.items():
        if path in VENDOR:
            continue
        for word in set(re.findall(r"[A-Za-z][A-Za-z0-9_-]{5,24}", text)):
            # camelCase, kebab-case or snake_case words of letters (not asset hashes like W3BH3CZIGG-min)
            if re.fullmatch(r"[a-z]+(?:[A-Z][a-z]+)+|[a-zA-Z][a-z]+(?:[-_][a-z]+)+", word):
                seen[word] += 1
    out = sorted(w for w in seen if 1 <= sum(w.lower() in t.lower() for t in files.values()) <= 3)
    rng.shuffle(out)
    return out


def pr_steps(query, what):
    return [
        {"op": "navigate", "url": pulls_url(query)},
        {"op": "extract", "target": {"url": PR_URL}, "state": "open" if "is:open" in query else "merged"},
        {"op": "finish", "from_records": True, "links": {"target": {"url": PR_URL}, "max": 10},
         "answer_template": f"{{n}} {what} in {REPO}: {{items}}.",
         "none_if": "No pull requests matched your search", "none_answer": f"No {what} in {REPO}: the search finds none."},
    ]


def code_steps(term):
    return [
        {"op": "navigate", "url": code_url(term)},
        {"op": "finish", "files": True, "answer_from": r"# (\d+) files?\b",
         "answer_template": f'{{0}} file{{s}} in {REPO} contain{{s1}} "{term}": {{files}}.'},
    ]


def generate(files, rng):
    tasks, plans, evals = {}, {}, {}
    words = terms(files, rng)
    eval_terms, demo_terms = words[:6], words[6:76]
    for kind, query, phrasings, eval_phrasings, what in PR_KINDS:
        for i, phrasing in enumerate(phrasings, 1):
            name = f"g8-{GROUP}-{kind}-{i}"
            tasks[name] = {"instruction": phrasing.format(repo=REPO), "start_url": rng.choice(STARTS),
                           "domains": ["github.com"], "group": GROUP, "record_type": "pull_request",
                           "needs_session": True, "expected_pr_search": {"repo": REPO, "query": query}}
            plans[name] = {"steps": pr_steps(query, what), "record_type": "pull_request"}
        evals[f"uc5-{kind}"] = {
            "purpose": f"UC5 my pull requests, signed in: {what}", "instruction": eval_phrasings[0].format(repo=REPO),
            "start_url": f"{GH}/{REPO}", "domains": ["github.com"], "group": "eval", "record_type": "pull_request",
            "needs_session": True, "expected_pr_search": {"repo": REPO, "query": query}}
    for i, term in enumerate(demo_terms, 1):
        name = f"g8-{GROUP}-code-{i}"
        tasks[name] = {"instruction": rng.choice(CODE).format(repo=REPO, term=term), "start_url": rng.choice(STARTS),
                       "domains": ["github.com"], "group": GROUP, "needs_session": True,
                       "expected_code": {"repo": REPO, "term": term}}
        plans[name] = {"steps": code_steps(term)}
    for i, term in enumerate(eval_terms, 1):
        evals[f"uc6-code-{i}"] = {
            "purpose": "UC6 where is it in our code, signed in: code search names every matching file",
            "instruction": CODE_EVAL[0].format(repo=REPO, term=term), "start_url": f"{GH}/{REPO}",
            "domains": ["github.com"], "group": "eval", "needs_session": True,
            "expected_code": {"repo": REPO, "term": term}}
    return tasks, plans, evals


# g10 (after v23: 'involve me' searched author:@me; code terms that read like repository
# names, e.g. a camelCase word starting with "repo", went to type=repositories and looped).
# New phrasings, and the 95 terms g8 left unused; the eval phrasings and terms stay held out.
PR_MORE = {
    "queue": ["What's waiting for my review in {repo}?", "Any pull requests in {repo} that need my review?",
              "List the open PRs in {repo} where my review is requested.", "Which open PRs in {repo} requested me as a reviewer?",
              "Check {repo} for pull requests awaiting my review.", "Are there PRs in {repo} I still need to review?",
              "Show pull requests in {repo} that requested my review.", "How many PRs in {repo} are waiting for my review?"],
    "reviewed": ["Which PRs in {repo} did I review?", "Find the pull requests I've reviewed in {repo}.",
                 "Show pull requests in {repo} reviewed by me.", "Count the PRs in {repo} I reviewed.",
                 "List PRs in {repo} with a review from me.", "What pull requests have I reviewed in {repo}?",
                 "Have I reviewed any pull requests in {repo}?", "Give me the pull requests in {repo} that I reviewed."],
    "authored": ["What pull requests did I open in {repo}?", "Find the PRs I authored in {repo}.",
                 "List all PRs in {repo} written by me.", "Count the pull requests I created in {repo}.",
                 "Show every pull request in {repo} that I opened.", "Which pull requests in {repo} did I author?",
                 "Have I opened any pull requests in {repo}?", "Give me my authored PRs in {repo}."],
    "involves": ["Find every pull request in {repo} I'm involved in.", "Which PRs in {repo} am I involved with?",
                 "List the pull requests in {repo} that involve me in any way.", "Count the PRs in {repo} involving me.",
                 "Show all pull requests in {repo} that mention, are assigned to, are reviewed by or are authored by me.",
                 "What pull requests in {repo} am I part of?", "Give me all PRs in {repo} I'm involved in, not just mine.",
                 "Which pull requests in {repo} have anything to do with me?"],
    "assigned": ["What open PRs in {repo} are assigned to me?", "List open pull requests in {repo} where I'm the assignee.",
                 "Find open PRs in {repo} assigned to me.", "Count the open pull requests in {repo} assigned to me.",
                 "Am I assigned to any open pull request in {repo}?", "Show open PRs in {repo} that have me as assignee.",
                 "Which open PRs in {repo} were assigned to me?", "Give me the open pull requests assigned to me in {repo}."],
    "myopen": ["Which of my PRs in {repo} are open?", "Find my open pull requests in {repo}.",
               "Count my open PRs in {repo}.", "What pull requests of mine in {repo} haven't been closed yet?",
               "List the open pull requests I authored in {repo}.", "Have I got any open PRs in {repo}?",
               "Show the PRs I opened in {repo} that are still open.", "Give me my open pull requests in {repo}."],
}
CODE_MORE = ["Which files in our {repo} code mention {term}?", "Find {term} in our {repo} code.",
             "Look up {term} in the {repo} code: which files?", "Where does {term} appear in {repo}?",
             "Search our code in {repo} for {term}.", "Which of our files in {repo} use {term}?",
             "Where's {term} in {repo}? Name the files.", "Tell me the files in {repo} that contain {term}."]


def generate_more(files, rng):
    tasks, plans = {}, {}
    words = terms(files, rng)  # same order as generate(): the first call on Random(seed)
    queries = {kind: (query, what) for kind, query, _, _, what in PR_KINDS}
    for kind, phrasings in PR_MORE.items():
        query, what = queries[kind]
        for i, phrasing in enumerate(phrasings, 1):
            name = f"g10-{GROUP}-{kind}-{i}"
            tasks[name] = {"instruction": phrasing.format(repo=REPO), "start_url": rng.choice(STARTS),
                           "domains": ["github.com"], "group": GROUP, "record_type": "pull_request",
                           "needs_session": True, "expected_pr_search": {"repo": REPO, "query": query}}
            plans[name] = {"steps": pr_steps(query, what), "record_type": "pull_request"}
    for i, term in enumerate(words[76:], 1):
        name = f"g10-{GROUP}-code-{i}"
        tasks[name] = {"instruction": rng.choice(CODE + CODE_MORE).format(repo=REPO, term=term),
                       "start_url": rng.choice(STARTS), "domains": ["github.com"], "group": GROUP,
                       "needs_session": True, "expected_code": {"repo": REPO, "term": term}}
        plans[name] = {"steps": code_steps(term)}
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--more", action="store_true", help="write the g10 batch (tasks + data/raw/gen10-plans.json) only")
    args = parser.parse_args()
    files = json.loads((ROOT / "data/raw/gen8-site.json").read_text())["files"]
    if args.more:
        tasks, plans = generate_more(files, random.Random(args.seed))
        for old in (ROOT / "tasks/github").glob("g10-*.json"):
            old.unlink()
        for name, task in tasks.items():
            (ROOT / "tasks/github" / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
        (ROOT / "data/raw/gen10-plans.json").write_text(json.dumps(plans, indent=1, ensure_ascii=False) + "\n")
        print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks))
        return
    tasks, plans, evals = generate(files, random.Random(args.seed))
    for folder, prefixes, items in ((ROOT / "tasks/github", ("g8-",), tasks), (ROOT / "tasks/eval", ("uc5-", "uc6-"), evals)):
        for prefix in prefixes:
            for old in folder.glob(f"{prefix}*.json"):
                old.unlink()
        for name, task in items.items():
            (folder / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    # The search terms come from the private repository: tasks, plans and uc6 evals stay out of git
    # (.gitignore) and are regenerated from the cache; record with --plans data/raw/gen8-plans.json.
    (ROOT / "data/raw/gen8-plans.json").write_text(json.dumps(plans, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks), len(evals), "eval")


if __name__ == "__main__":
    main()
