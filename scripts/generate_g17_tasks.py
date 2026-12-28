"""Generate batch g17 for v35: what v34 got wrong by hand on 2026-12-28 and in its eval.

    python scripts/generate_g17_tasks.py [--seed 35] [--refresh]

  filter    : "check archived repositories" (forks, sources, templates) -> open the organization's repository list, click
              the filter in its menu (visible since outline VERSION 10) and extract every page; none -> say so. v34 made up
              ?type=archived, stopped after the first page, and searched one repository for the organization's forks.
  recover   : the open page is a 404 but the instruction names something that exists -> open the right address.
  notfound  : a repository, issue, pull request or release that does not exist -> finish failed and say so (404).
  orgtab    : an organization's tabs (people, projects, packages, repositories, overview) -> click, finish there.
  elsewhere : a repository of another organization, owner not given -> search all of GitHub, not this organization.
  last, missing : g15's families on fresh pull requests and issues (v34 still opens the first commit for the last one).

Writes tasks/github/g17-*.json and their plans. The eval tasks (archived-, filter-, notfound-, orgtab-) are written by
hand. API facts are cached in data/raw/gen17-facts.json.
"""
import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import generate_g15_tasks as g15
from generate_generic_tasks import GH, gh
from generate_tasks import EVAL_ORGS, ORGS, ROOT

CACHE = ROOT / "data/raw/gen17-facts.json"
WORDS = {"archived": ["archived"], "forks": ["forked"], "sources": ["source"], "templates": ["template"]}
HERE = {"archived": ["check Archived repositories", "show only the archived repos", "list archived repositories", "which repos here are archived?",
                     "Extract the archived repositories."],
        "forks": ["check forks", "list the forked repositories", "show only forks", "which repositories here are forks?", "Extract all forks."],
        "sources": ["list the source repositories", "show only sources, no forks", "check the Sources filter and extract the repositories"],
        "templates": ["any template repositories?", "list the templates", "show the template repos"]}
ORG = ["list up the {w} repos in the {o} org", "List the {w} repositories of {o}.", "show me {o}'s {w} repositories",
       "Extract every {w} repository of the {o} organization.", "what {w} repos does {o} have?"]
LABEL = {"archived": "Archived", "forks": "Forks", "sources": "Sources", "templates": "Templates"}
TABS = {"people": ["show me the people in this organization", "open the People tab", "who are the members here?", "go to the org's people page"],
        "projects": ["go to the organization's projects", "open the projects tab", "show the org projects"],
        "packages": ["open the organization's packages", "go to the packages tab", "show me the org's packages"],
        "repositories": ["go to the organization's repositories", "open the repositories tab", "back to the repo list of this org"],
        "overview": ["go back to the organization overview", "open the org's main page", "Overview tab of this organization"]}
MISSING_REPO = ["What does {} do?", "open {}", "list the open issues of {}", "What is the latest release of {}?", "check {} and tell me what it is"]
FIND = {"releases": ["Find the {} repository and open its releases.", "go to the releases of {}"],
        "issues": ["find {} and open its issues", "Open the issues of the {} repository."],
        "": ["open the {} repo", "Find the {} repository."]}
CAPS = {"filter": 7, "recover": 4, "notfound": 4, "orgtab": 4, "elsewhere": 2, "last": 3, "missing": 2}


def org_facts(org):
    repos = gh(f"orgs/{org}/repos?per_page=100&type=public", paginate=True)  # a list of pages
    return [{"name": r["name"], "url": r["html_url"], "description": r["description"], "archived": r["archived"], "fork": r["fork"],
             "template": r["is_template"], "stars": r["stargazers_count"], "issues": r["has_issues"]} for page in repos for r in page]


def fetch(refresh, rng):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    known = {org: [r["full"] for r in repos] for org, repos in json.loads((ROOT / "data/raw/gen15-facts.json").read_text()).items()}
    with ThreadPoolExecutor(8) as pool:
        repos = dict(zip(ORGS, pool.map(org_facts, ORGS)))
        names = [n for org in ORGS for n in rng.sample(known[org], min(2, len(known[org])))]
        facts = [f for f in pool.map(g15.repo_facts, names) if f]
    data = {"orgs": repos, "repos": facts}
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def selected(repos, kind):
    keep = {"archived": lambda r: r["archived"], "forks": lambda r: not r["archived"] and r["fork"],
            "sources": lambda r: not r["archived"] and not r["fork"], "templates": lambda r: not r["archived"] and r["template"]}[kind]
    return [{k: r[k] for k in ("name", "url", "description")} for r in repos if keep(r)]


def org_tasks(org, repos, others, rng):
    """Yield (family, instruction, start, plan, check) for one organization."""
    login = repos[0]["url"].split("/")[3]
    listing, home = f"{GH}/orgs/{login}/repositories", f"{GH}/{login}"
    live = sorted((r for r in repos if not r["archived"] and not r["fork"] and not r["name"].startswith(".")), key=lambda r: -r["stars"])
    inside = [f"{home}/{r['name']}" for r in live[:4]] + [f"{home}/{r['name']}/issues" for r in live[:2] if r["issues"]]
    links = {"url": rf"{re.escape(home)}/[^/?#]+", "role": "link"}

    def filtered(kind):
        """Click the filter on the repository list, then every page of it."""
        found = selected(repos, kind)
        steps = [{"op": "click", "target": {"url": re.escape(listing) + r"\?q=.*", "name": f"^{LABEL[kind]}$"}}]
        if found:
            steps += [{"op": "extract", "target": links, "pages": 9}, {"op": "finish"}]
        else:
            steps += [{"op": "finish", "evidence": ["No repositories matched"], "answer": f"{login} has no {WORDS[kind][0]} repositories."}]
        return {"steps": steps, "org": login}, {"expected": found}

    for kind in LABEL:
        size = len(selected(repos, kind))
        if size > 75:
            continue
        plan, check = filtered(kind)
        rounds = 1 if kind == "templates" or not size else 2
        for text in rng.sample(HERE[kind], rounds):
            yield "filter", text, listing, plan, check
        for start in rng.sample([home] + inside, rounds):
            text = rng.choice(ORG).format(w=WORDS[kind][0], o=login)
            first = [{"op": "click", "target": {"url": re.escape(listing), "name": "^Repositories"}}] if start == home else [{"op": "navigate", "url": listing}]
            yield "filter", text, start, {**plan, "steps": first + plan["steps"]}, check

    lost = {"op": "expect", "pattern": "^# Page not found"}
    wrong = [f"{home}/orgs/{login}/repositories", f"{GH}/org/{login}/repositories"]
    for kind in rng.sample(["archived", "forks"], 2):
        plan, check = filtered(kind)
        yield "recover", rng.choice(ORG).format(w=WORDS[kind][0], o=login), rng.choice(wrong), \
            {**plan, "steps": [lost, {"op": "navigate", "url": listing}] + plan["steps"]}, check
    yield "recover", rng.choice(["show me the people of {}", "open the people page of the {} org"]).format(login), rng.choice(wrong), \
        {"steps": [lost, {"op": "navigate", "url": f"{GH}/orgs/{login}/people"}, {"op": "finish"}]}, \
        {"expected_url": rf"https://github\.com/orgs/{re.escape(login)}/people/?"}
    if live and live[0]["issues"]:
        repo = f"{home}/{live[0]['name']}"
        yield "recover", rng.choice(["open the issues of {}", "go to {}'s issues"]).format(f"{login}/{live[0]['name']}"), f"{repo}/issue", \
            {"steps": [lost, {"op": "navigate", "url": f"{repo}/issues"}, {"op": "finish"}]}, {"expected_url": re.escape(f"{repo}/issues")}

    gone = ["# Page not found (404)"]
    names = {r["name"].lower() for r in repos}
    base = rng.choice(live[:5])["name"]
    fake = next(n for n in (f"{base}-{w}" for w in rng.sample(["toolbox", "playbook", "launcher", "companion", "workbench"], 5)) if n.lower() not in names)
    text = rng.choice(MISSING_REPO)
    path = "/issues" if "issues" in text else "/releases/latest" if "release" in text else ""
    yield "notfound", text.format(f"{login}/{fake}"), rng.choice([home, listing] + inside), {"steps": [
        {"op": "navigate", "url": f"{home}/{fake}{path}"},
        {"op": "finish", "status": "failed", "evidence": gone, "answer": f"The repository {login}/{fake} does not exist (404)."}]}, {"expected_not_found": True}
    real, number, tag = f"{login}/{live[0]['name']}", rng.randrange(3_000_000, 90_000_000), f"v{rng.randrange(70, 99)}.{rng.randrange(9)}.0"
    for text, url, what in rng.sample([
            (rng.choice(["Who opened issue {} of {}?", "open issue {} in {}"]).format(number, real), f"issues/{number}", f"Issue {number} of {real}"),
            (rng.choice(["What does pull request {} of {} change?", "open PR {} of {}"]).format(number, real), f"pull/{number}", f"Pull request {number} of {real}"),
            (rng.choice(["What changed in release {} of {}?", "open the {} release of {}"]).format(tag, real), f"releases/tag/{tag}", f"Release {tag} of {real}")], 2):
        yield "notfound", text, rng.choice([home, f"{GH}/{real}"]), {"steps": [{"op": "navigate", "url": f"{GH}/{real}/{url}"},
            {"op": "finish", "status": "failed", "evidence": gone, "answer": f"{what} does not exist (404)."}]}, {"expected_not_found": True}
    yield "notfound", rng.choice(g15.PAGE), f"{home}/{fake}", {"steps": [{"op": "finish", "evidence": gone,
        "answer": f"This is GitHub's \"Page not found\" page (404): {login}/{fake} does not exist."}]}, {"expected_not_found": True}

    pages = {"overview": home, "repositories": listing, **{t: f"{GH}/orgs/{login}/{t}" for t in ("people", "projects", "packages")}}
    for tab in rng.sample(list(TABS), 4):
        start = rng.choice([u for t, u in pages.items() if t != tab and t in ("overview", "repositories", "people", "packages")])
        yield "orgtab", rng.choice(TABS[tab]), start, {"steps": [
            {"op": "click", "target": {"url": re.escape(pages[tab]) + r"/?(\?.*)?", "name": rf"^{tab}\b"}}, {"op": "finish"}]}, \
            {"expected_url": re.escape(pages[tab]) + r"/?(\?.*)?"}

    for repo in rng.sample(others, 2):
        name, code = repo["name"], re.escape(repo["url"])
        tab = rng.choice([t for t in FIND if t != "issues" or repo["issues"]])
        steps = [{"op": "open_repo", "repo": repo["url"].removeprefix(GH + "/"), "missing": "github"}]
        if tab:
            steps.append({"op": "click", "target": {"url": f"{code}/{tab}", "role": "link"}})
        yield "elsewhere", rng.choice(FIND[tab]).format(name), rng.choice([home, listing]), {"steps": steps + [{"op": "finish"}]}, \
            {"expected_url": code + (f"/{tab}/?" if tab else "/?")}


def generate(data, rng, existing):
    tasks, plans = {}, {}
    famous = {org: [r for r in sorted(repos, key=lambda r: -r["stars"]) if not r["archived"] and not r["fork"] and len(r["name"]) >= 5
                    and not r["name"].startswith(".") and r["name"].lower() != org][:4] for org, repos in data["orgs"].items()}
    for org in ORGS:
        others = [r for o, repos in famous.items() if o != org for r in repos if r["stars"] >= 300]
        made = list(org_tasks(org, data["orgs"][org], others, rng))
        made += [(f, text, start, {"steps": steps}, check) for repo in data["repos"] if repo["full"].split("/")[0].lower() == org
                 for f, text, start, steps, check in g15.family_tasks(repo, rng, 1) if f in ("last", "missing")]
        rng.shuffle(made)
        count = Counter()
        for family, text, start, plan, check in made:
            if count[family] >= CAPS[family] or (text, start) in existing:
                continue
            existing.add((text, start))
            count[family] += 1
            name = f"g17-{org}-{family}-{count[family]}"
            tasks[name] = {"instruction": text, "start_url": start, "domains": ["github.com"], "group": org, **check}
            plans[name] = plan
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    target = ROOT / "tasks/github"
    existing = {(t.get("instruction"), t.get("start_url")) for p in target.glob("*.json") if not p.name.startswith("g17-")
                for t in [json.loads(p.read_text())]}
    rng = random.Random(args.seed)
    data = fetch(args.refresh, rng)
    tasks, plans = generate(data, random.Random(args.seed + 1), existing)
    for old in target.glob("g17-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    kept = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g17-")}
    path.write_text(json.dumps({**kept, **plans}, indent=1, ensure_ascii=False) + "\n")
    sizes = [len(t["expected"]) for t in tasks.values() if "expected" in t]
    print(len(tasks), "tasks", dict(Counter(n.rsplit("-", 2)[-2] for n in tasks)), "| lists: empty", sizes.count(0), "over one page", sum(s > 30 for s in sizes))


if __name__ == "__main__":
    main()
