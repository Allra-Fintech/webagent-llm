"""Generate sign-in-wall tasks (docs/use-cases.md, "Asking the user to sign in") over the training organizations.

    python scripts/generate_signin_tasks.py [--seed 23]

Recorded signed out, as all training data is. What needs an account ends with
``{"type":"finish","status":"blocked","answer":"... Please sign in and ask again."}``:
  mine  : the user's own things (review requests, pull requests, notifications, assigned issues, stars,
          settings): the "# Not signed in" header is already on the start page, so finish at once
  code  : code search: navigate to the search URL, finish on its "Sign in to search code" wall
Also rewrites the plans of the g2 code-search refusals (generate_generic_tasks.py) to ask for sign-in.
Writes tasks/github/g7-*.json and replaces the g7-* plans in scripts/demonstrations.json.
"""
import argparse
import json
import random
from collections import Counter
from urllib.parse import quote

from generate_generic_tasks import GH
from generate_tasks import EVAL_ORGS, ORGS, ROOT

ASK = "Please sign in to GitHub and ask again."
MINE = [  # (instruction, what needs the account)
    ("Which pull requests in {full} are waiting for my review?", "Your review requests"),
    ("Which pull requests in {org} wait for my review?", "Your review requests"),
    ("List the open pull requests I created in {full}.", "Your own pull requests"),
    ("Show my open pull requests.", "Your own pull requests"),
    ("Which issues in {full} are assigned to me?", "Issues assigned to you"),
    ("List the issues assigned to me across GitHub.", "Issues assigned to you"),
    ("Do I have unread notifications?", "Your notifications"),
    ("Open my GitHub notifications.", "Your notifications"),
    ("Which repositories have I starred?", "Your starred repositories"),
    ("Open my GitHub profile settings.", "Your settings"),
    ("Did anyone mention me in {full} recently?", "Your mentions"),
    ("Show the pull requests in {full} where my review was requested and I haven't reviewed yet.", "Your review requests"),
]
CODE = ["Search the code of {full} for {word} and list the matching files.", "Where is {word} used in {full}'s code?",
        "Find files in {full} that contain {word}."]
WORDS = ["TODO", "deprecated", "import", "config", "FIXME", "test", "logger", "version"]


def message(what):
    return f"{what} are only shown to a signed-in user, and no one is signed in. {ASK}"


def code_message():
    return f"Searching code on GitHub needs a signed-in account, and no one is signed in. {ASK}"


def generate(base, rng):
    tasks, plans, used = {}, {}, Counter()

    def add(kind, org, instruction, start, steps, **check):
        used[(org, kind)] += 1
        name = f"g7-{org}-{kind}-{used[(org, kind)]}"
        tasks[name] = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org,
                       "expected_status": "blocked", "expected_sign_in": True, **check}
        plans[name] = {"steps": steps}

    for org in ORGS:
        repos = [r["full"] for r in base[org]]
        for template, what in rng.sample(MINE, 4):
            full = rng.choice(repos)
            start = rng.choice([f"{GH}/{org}", f"{GH}/{full}", f"{GH}/{full}/pulls", f"{GH}/{full}/issues"])
            add("mine", org, template.format(full=full, org=org), start, [
                {"op": "finish", "status": "blocked", "answer": message(what), "evidence": ["# Not signed in"]}])
        full, word = rng.choice(repos), rng.choice(WORDS)
        add("code", org, rng.choice(CODE).format(full=full, word=word), rng.choice([f"{GH}/{full}", f"{GH}/{org}"]), [
            {"op": "navigate", "url": f"{GH}/search?q={quote(f'repo:{full} {word}')}&type=code"},
            {"op": "finish", "status": "blocked", "answer": code_message(), "evidence": ["Sign in to search code"]}])
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    base = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    tasks, plans = generate(base, random.Random(args.seed))
    target = ROOT / "tasks/github"
    for old in target.glob("g7-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g7-")}
    for name, plan in all_plans.items():  # the older code-search refusals now ask for sign-in too
        if name.startswith("g2-") and name.endswith("-refuse-code"):
            plan["steps"][-1]["answer"] = code_message()
            task_path = target / f"{name}.json"
            task = json.loads(task_path.read_text())
            task_path.write_text(json.dumps({**task, "expected_sign_in": True}, indent=2, ensure_ascii=False) + "\n")
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks))


if __name__ == "__main__":
    main()
