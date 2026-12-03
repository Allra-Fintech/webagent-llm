"""Generate varied demonstration tasks over the training organizations.

    python scripts/generate_tasks.py [--seed 9] [--refresh]

Writes tasks/github/gen-*.json and adds their plans to scripts/demonstrations.json
(existing gen-* entries are replaced). Repository lists come from the GitHub API,
cached in data/raw/gen-orgs.json; repositories with at least 11 releases in
data/raw/gen-release-repos.json. Evaluation organizations (see EVAL_ORGS) are never
used, not even as start pages. Record with scripts/demonstrate.py and check with
scripts/verify_demonstrations.py.

Task kinds: every repository, name prefix / substring filters (2-20 matches, also
mid-name substrings, a few with no match, prefixes ending in "-"/"_" up to 35 matches), first N in page order, first page only,
and the first page of a repository's releases. Repository tasks start on the org
overview, the org's repository list, or another organization's page.
"""
import argparse
import json
import random
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_ORGS = {"42dot", "pallets", "python-poetry", "excalidraw", "remix-run", "vitejs"}
ORGS = ("banksalad biomejs buzzvil charmbracelet drizzle-team encode fastapi honojs hyperconnect jazzband kakao "
        "mui nuxt oven-sh oxc-project psf pydantic sveltejs tldraw toss trpc withastro woowabros").split()
PAGE = 30  # repositories per page on github.com/orgs/<org>/repositories

FIELDS = [
    "Extract name, URL, and description; use null if the description is not displayed.",
    "Record each one's name, URL, and description (null when no description is shown).",
    "For each one give the name, URL, and description (null if none is shown).",
]
ALL = [
    "List every public repository of {org}.",
    "Collect all public repositories owned by {org}.",
    "Find all of {org}'s public GitHub repositories.",
    "Get the complete list of {org}'s public repositories, going through every page.",
    "List all public repositories for the {org} organization.",
]
PREFIX = [
    'List only the public repositories of {org} whose name starts with "{v}".',
    'Collect every {org} repository whose name begins with "{v}".',
    'Find the {org} repositories with names starting with "{v}".',
    'Which {org} repositories have a name that starts with "{v}"? List them.',
    'List {org} repositories whose names start with "{v}", and nothing else.',
]
CONTAINS = [
    'List the public repositories of {org} whose name contains "{v}".',
    'Find every {org} repository with "{v}" in its name.',
    'Collect all {org} repositories that mention "{v}" anywhere in the name.',
    'List {org} repositories whose names include "{v}".',
    'Which repositories of {org} have "{v}" somewhere in their name? List them.',
]
FIRST = [
    "List the first {n} repositories in {org}'s repository list, in the default order.",
    "Extract only the first {n} repositories shown in {org}'s repository list.",
    "Get the first {n} repositories of {org} in the default order.",
    "Take just the first {n} repositories listed for {org}; ignore the rest.",
]
FIRST_HERE = [
    "Extract only the first {n} repositories shown in this list.",
    "Extract just the first {n} repositories in this list, in the default order.",
]
FIRST_ONE = [
    "Extract just the first repository shown in {org}'s repository list.",
    "Get only the first repository listed for {org}.",
]
PAGE1 = [
    "List only the repositories on the first page of {org}'s repository list; do not open other pages.",
    "Collect the repositories on the first page of {org}'s repository list only.",
    "Extract the repositories shown on the first page of {org}'s repositories, without going to later pages.",
]
PAGE1_HERE = [
    "Extract every repository shown on this first page only.",
    "List only the repositories on this page; do not open other pages.",
]
RELEASES = [
    "List the releases shown on the first page of {repo} releases only. Extract tag, title, and URL.",
    "Extract the releases on the first page of {repo}'s releases; do not open further pages. Extract tag, title, and URL.",
    "Get the releases listed on the first releases page of {repo}: tag, title, and URL for each.",
    "Collect the releases on the first page of the {repo} releases list only. Extract tag, title, and URL.",
]


def fetch(refresh):
    cache = ROOT / "data/raw/gen-orgs.json"
    if refresh or not cache.exists():
        data = {}
        for org in ORGS:
            out = subprocess.check_output(["gh", "api", "--paginate", f"orgs/{org}/repos?per_page=100&type=public",
                                           "--jq", ".[] | {name, html_url, description, archived, fork, stargazers_count}"],
                                          text=True)
            data[org] = [json.loads(line) for line in out.splitlines()]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
    return json.loads(cache.read_text()), json.loads((ROOT / "data/raw/gen-release-repos.json").read_text())


def matches(names, kind, value):
    value = value.lower()
    return [n for n in names if (n.lower().startswith(value) if kind == "prefix" else value in n.lower())]


def filters(names, most=20):
    """Candidate (kind, value) pairs with 2-`most` matches that do not cover the whole list."""
    found = set()
    for name in names:
        parts = [p for p in re.split(r"[-_.]", name.lower()) if p]
        if not parts:
            continue
        sep = name[len(parts[0])] if len(name) > len(parts[0]) else ""
        found.add(("prefix", parts[0]))
        if sep:
            found.add(("prefix", parts[0] + sep))
        if len(parts) > 1:
            found.add(("prefix", name.lower()[:len(parts[0]) + 1 + len(parts[1])]))
        for part in parts:
            if len(part) >= 3:
                found.add(("contains", part))
    good = []
    for kind, value in sorted(found):
        hit = matches(names, kind, value)
        if 2 <= len(hit) <= most and len(hit) < len(names):
            good.append((kind, value, len(hit)))
    return good


def start(rng, org, here=False):
    """(start_url, plan fields) for reaching org's repository list."""
    if here:
        return f"https://github.com/orgs/{org}/repositories", {}
    roll = rng.random()
    if roll < 0.35:
        return f"https://github.com/{org}", {"nav": True}
    if roll < 0.7:
        return f"https://github.com/orgs/{org}/repositories", {}
    other = rng.choice([o for o in ORGS if o != org])
    url = rng.choice([f"https://github.com/{other}", f"https://github.com/orgs/{other}/repositories"])
    if rng.random() < 0.5:
        return url, {"goto": f"https://github.com/orgs/{org}/repositories"}
    return url, {"goto": f"https://github.com/{org}", "nav": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    orgs, release_repos = fetch(args.refresh)
    assert not EVAL_ORGS & set(orgs)
    tasks = {}  # name -> (task, plan)

    def add(name, org, instruction, url, plan, record_type=None):
        task = {"instruction": instruction, "start_url": url, "domains": ["github.com"], "group": org}
        if record_type:
            task["record_type"] = record_type
        tasks[f"gen-{name}"] = (task, plan)

    for org in ORGS:
        names = [r["name"] for r in orgs[org]]
        total = len(names)
        # every repository: one per org, a second from another start for some
        for i in range(2 if rng.random() < 0.5 else 1):
            url, plan = start(rng, org)
            add(f"{org}-all{i}", org, rng.choice(ALL).format(org=org) + " " + rng.choice(FIELDS), url, {"org": org, **plan})
        # filters
        candidates = filters(names)
        rng.shuffle(candidates)
        prefixes = [c for c in candidates if c[0] == "prefix"][:3]
        contains = [c for c in candidates if c[0] == "contains"][:3]
        for i, (kind, value, _) in enumerate(prefixes + contains):
            url, plan = start(rng, org)
            phrase = rng.choice(PREFIX if kind == "prefix" else CONTAINS).format(org=org, v=value)
            add(f"{org}-{kind}{i}", org, phrase + " " + rng.choice(FIELDS), url,
                {"org": org, "filter": [kind, value], **plan})
        # first N
        for i in range(2):
            n = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20] + ([25, 35, 40] if total > 30 else []))
            n = min(n, total - 1)
            here = rng.random() < 0.3
            url, plan = start(rng, org, here)
            if n == 1:
                phrase = rng.choice(FIRST_ONE).format(org=org)
            else:
                phrase = rng.choice(FIRST_HERE if here else FIRST).format(org=org, n=n)
            add(f"{org}-first{n}", org, phrase + " " + rng.choice(FIELDS), url, {"org": org, "limit": n, **plan})
        # first page only
        if total > PAGE:
            here = rng.random() < 0.3
            url, plan = start(rng, org, here)
            phrase = rng.choice(PAGE1_HERE if here else PAGE1).format(org=org)
            add(f"{org}-page1", org, phrase + " " + rng.choice(FIELDS), url, {"org": org, "max_pages": 1, **plan})

    # filters that match nothing: a word from another organization's names
    for i in range(8):
        org = rng.choice(ORGS)
        names = [r["name"] for r in orgs[org]]
        other = rng.choice([o for o in ORGS if o != org])
        words = sorted({p for r in orgs[other] for p in re.split(r"[-_.]", r["name"].lower()) if len(p) >= 4}
                       - {p for n in names for p in re.split(r"[-_.]", n.lower())})
        value = rng.choice([w for w in words if not matches(names, "contains", w)])
        url, plan = start(rng, org)
        add(f"{org}-none{i}", org, rng.choice(CONTAINS).format(org=org, v=value) + " " + rng.choice(FIELDS), url,
            {"org": org, "filter": ["contains", value], **plan})

    # releases: first page only, mostly from the releases page, some from the repository page
    for repo in rng.sample(release_repos, 36):
        org = repo.split("/")[0]
        from_repo = rng.random() < 0.2
        url = f"https://github.com/{repo}" + ("" if from_repo else "/releases")
        plan = {"release": repo, **({"release_nav": True} if from_repo else {})}
        add(f"{repo.replace('/', '-')}-releases", org, rng.choice(RELEASES).format(repo=repo), url, plan, "release")

    # prefixes ending in a separator ("excalidraw-"): copying the quoted prefix splits the
    # name's usual tokens ("-lib" -> "-", "lib"), and v9 then extracted only the one name
    # that tokenizes as "-"+rest. Separate RNG so the tasks above stay unchanged.
    rng2 = random.Random(args.seed + 1)
    for org in ORGS:
        names = [r["name"] for r in orgs[org]]
        seps = [c for c in filters(names, most=35) if c[0] == "prefix" and c[1][-1] in "-_"]
        own = [c for c in seps if c[1][:-1] in org.lower()]
        rng2.shuffle(seps)
        for i, (kind, value, _) in enumerate((own + [c for c in seps if c not in own])[:3]):
            url, plan = start(rng2, org)
            phrase = rng2.choice(PREFIX).format(org=org, v=value)
            add(f"{org}-sepprefix{i}", org, phrase + " " + rng2.choice(FIELDS), url,
                {"org": org, "filter": [kind, value], **plan})

    plans_path = ROOT / "scripts/demonstrations.json"
    plans = {k: v for k, v in json.loads(plans_path.read_text()).items() if not k.startswith("gen-")}
    for old in (ROOT / "tasks/github").glob("gen-*.json"):
        old.unlink()
    for name, (task, plan) in tasks.items():
        (ROOT / "tasks/github" / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
        plans[name] = plan
    plans_path.write_text(json.dumps(plans, indent=1, ensure_ascii=False) + "\n")
    kinds = {}
    for name in tasks:
        kind = re.sub(r"\d+$", "", name.rsplit("-", 1)[1])
        kinds[kind] = kinds.get(kind, 0) + 1
    print(json.dumps({"tasks": len(tasks), "kinds": kinds}))


if __name__ == "__main__":
    main()
