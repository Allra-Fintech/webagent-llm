import json
import re
import tempfile
import unittest
from pathlib import Path
from webagent.agent import run
from webagent.contracts import allowed_url, check_answer_urls, page_urls, resolve_records, validate_action
from webagent.data import build, held_out
from webagent.demo import demo, EXTRACT, FixtureBrowser, RECORD
from webagent.evaluation import score_records, offline
from webagent.outline import elements, render, rules_for, rules_hash, start_window
from webagent.policy import ScriptPolicy
from webagent.training import encode_example


class CoreTests(unittest.TestCase):
    def test_complete_episode(self):
        episode = demo()
        self.assertEqual(episode["status"], "complete")
        self.assertEqual(len(episode["steps"]), 3)
        self.assertEqual(episode["records"][0]["source_url"], "https://github.com/demo")
        self.assertEqual(episode["steps"][2]["records_before"], episode["records"])

    def test_model_sees_short_ids(self):
        """The model reads and writes per-view IDs e1, e2, …; episodes keep the aria refs (e3, e5)."""
        class Model(ScriptPolicy):
            page_ids = False
        script = [{"type": "click", "target_id": "e1"},
                  {"type": "extract", "records": [{"ref": "e1", "description": "example public repository"}]},
                  {"type": "finish", "status": "complete"}]
        seen = []
        model = Model(script)
        predict = model.predict
        model.predict = lambda messages: seen.append(messages[-1]["content"]) or predict(messages)
        episode = run(FixtureBrowser(), model, "List all public repositories for demo", ["github.com"], group="demo")
        self.assertEqual(episode["status"], "complete")
        self.assertIn('[e1] link "Repositories"', seen[0])
        self.assertEqual([s["action"].get("target_id") for s in episode["steps"]][:1], ["e3"])
        self.assertEqual(episode["steps"][1]["action"]["records"][0]["ref"], "e5")
        bad = run(FixtureBrowser(), Model([{"type": "click", "target_id": "e3"}]), "x", ["github.com"], group="demo")
        self.assertEqual(bad["status"], "failed")  # e3 is an aria ref, not an ID of this view
        self.assertIn("stale", bad["error"])

    def test_domain_boundary(self):
        for url in ("https://github.com.evil.test", "javascript:alert(1)", "https://github.com@evil.test", "https://github.com:9999/x"):
            self.assertFalse(allowed_url(url, ["github.com"]))
        self.assertTrue(allowed_url("https://github.com/org", ["github.com"]))

    def test_stale_id(self):
        browser = FixtureBrowser()
        browser.page = 1
        with self.assertRaises(ValueError):
            validate_action({"type": "click", "target_id": "e3"}, render(browser.observe()), ["github.com"])

    def test_extract_names_links_by_ref(self):
        browser = FixtureBrowser()
        browser.page = 1
        observation = render(browser.observe())
        validate_action(EXTRACT, observation, ["github.com"])
        bad = [{"ref": "e4", "description": None},                 # heading: not a link
               {"ref": "e5", "description": "invented"},           # description not on the page
               {"ref": "e5"},                                      # missing model field
               dict(RECORD, ref="e5")]                             # copied fields are not accepted
        for record in bad:
            with self.assertRaises(ValueError, msg=record):
                validate_action({"type": "extract", "records": [record]}, observation, ["github.com"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_action({"type": "extract", "records": EXTRACT["records"] * 2}, observation, ["github.com"])

    def test_near_copied_text_snaps_to_the_item(self):
        observation = {"url": "https://github.com/o", "text":
                       '1. [e1] link "a" https://github.com/o/a\n   Public · \U0001F934 Embed diagrams · JavaScript\n'
                       '2. [e2] link "b" https://github.com/o/b\n   Public · Other tool · Python'}
        action = {"type": "extract", "records": [{"ref": "e1", "description": "\U0001F974 Embed diagrams"}]}
        record, = resolve_records(action, observation, ["github.com"])
        self.assertEqual(record["description"], "\U0001F934 Embed diagrams")
        for wrong in ("Other tool!", "Something else entirely"):   # another item's text, or invented
            with self.assertRaises(ValueError):
                resolve_records({"type": "extract", "records": [{"ref": "e1", "description": wrong}]},
                                observation, ["github.com"])

    def test_failed_action_and_budget(self):
        episode = run(FixtureBrowser(), ScriptPolicy([{"type": "click", "target_id": "bad"}]), "task", ["github.com"])
        self.assertEqual(episode["status"], "failed")
        episode = run(FixtureBrowser(), ScriptPolicy([]), "task", ["github.com"], max_steps=0)
        self.assertEqual(episode["status"], "budget_exhausted")

    def test_notes_are_shown_on_later_steps(self):
        class Seen(ScriptPolicy):
            prompts = []

            def predict(self, messages):
                self.prompts.append(messages[-1]["content"])
                return super().predict(messages)
        note = {"type": "note", "text": "pallets/click: 76 open issues."}
        policy = Seen([note, {"type": "finish", "status": "complete", "answer": "pallets/click: 76 open issues."}])
        episode = run(FixtureBrowser(), policy, "task", ["github.com"])
        self.assertEqual(episode["status"], "complete")
        self.assertNotIn("Note:", policy.prompts[0])
        self.assertIn("Note: pallets/click: 76 open issues.", policy.prompts[1])
        repeated = run(FixtureBrowser(), ScriptPolicy([note, note]), "task", ["github.com"])
        self.assertIn("repeats an earlier note", repeated["error"])
        unseen = run(FixtureBrowser(), ScriptPolicy([{"type": "note", "text": "see https://github.com/nowhere/x"}]),
                     "task", ["github.com"])
        self.assertIn("not seen on any page", unseen["error"])

    def test_previous_actions_are_shown_when_asked(self):
        class Seen(ScriptPolicy):
            def predict(self, messages):
                self.prompts.append(messages[-1]["content"])
                return super().predict(messages)
        script = [{"type": "click", "target_id": "e3"}, EXTRACT, {"type": "finish", "status": "complete"}]
        for history in (False, True):
            policy = Seen(list(script))
            policy.prompts = []
            run(FixtureBrowser(), policy, "task", ["github.com"], history=history)
            self.assertNotIn("Previous actions", policy.prompts[0])
            self.assertEqual('Previous actions:\n- click link "Repositories" https://github.com/demo?tab=repositories\n'
                             '- extract 1 records\nURL: ' in policy.prompts[2], history)

    def test_same_action_on_the_same_page_stops(self):
        class Loop(FixtureBrowser):
            def execute(self, action):
                self.page = 1 - self.page
        first, back = {"type": "click", "target_id": "e3"}, {"type": "click", "target_id": "e5"}
        episode = run(Loop(), ScriptPolicy([first, back] * 10), "task", ["github.com"], max_steps=20)
        self.assertEqual((episode["status"], len(episode["steps"])), ("failed", 5))
        self.assertIn("stuck", episode["error"])

    def test_repeated_extract_fails_fast(self):
        episode = run(FixtureBrowser(), ScriptPolicy([{"type": "click", "target_id": "e3"}, EXTRACT, EXTRACT]),
                      "task", ["github.com"], max_steps=10)
        self.assertEqual(episode["status"], "failed")
        self.assertIn("no new or changed records", episode["error"])
        self.assertEqual(len(episode["records"]), 1)

    def test_blocked(self):
        class Blocked(FixtureBrowser):
            def observe(self):
                return dict(super().observe(), blocked=True)
        self.assertEqual(run(Blocked(), ScriptPolicy([]), "task", ["github.com"])["status"], "blocked")

    def test_group_split_and_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp)/"source", Path(tmp)/"target"
            source.mkdir()
            for i in range(6):
                episode = demo()
                episode.update(group=f"org-{i//2}", reviewed=True)
                (source/f"{i}.json").write_text(json.dumps(episode))
            counts = build(source, target)
            self.assertEqual(counts, {"train": 6, "validation": 6, "test": 6})
            manifest = json.loads((target/"manifest.json").read_text())
            groups = {}
            for item in manifest["episodes"]:
                groups.setdefault(item["group"], set()).add(item["split"])
            self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
            rows = [json.loads(line) for line in (target/"test.jsonl").read_text().splitlines()]
            policy = ScriptPolicy([json.loads(row["messages"][-1]["content"]) for row in rows])
            self.assertEqual(offline(target/"test.jsonl", policy)["action_exact_match"], 1.0)
            episode["reviewed"] = False
            (source/"0.json").write_text(json.dumps(episode))
            with self.assertRaises(ValueError):
                build(source, target)

    def test_record_metrics(self):
        self.assertTrue(score_records([RECORD], [RECORD])["exact_records"])
        self.assertEqual(score_records([], [RECORD])["recall"], 0)
        self.assertFalse(score_records([dict(RECORD, description="wrong")], [RECORD])["exact_records"])

    def test_assistant_mask(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [1, 2] if add_generation_prompt else [1, 2, 3, 4]
        example = encode_example(Tokenizer(), {"messages": [{"role": "user"}, {"role": "assistant"}]}, 4)
        self.assertEqual(example["labels"], [-100, -100, 3, 4])
        with self.assertRaises(ValueError):
            encode_example(Tokenizer(), {"messages": [{}, {}]}, 3)

    def test_answer_only_loss_matches_full_loss(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from types import SimpleNamespace
        from webagent.training import answer_loss, collate
        features = [{"input_ids": [5, 6, 7, 8, 9], "attention_mask": [1]*5, "labels": [-100, -100, -100, 8, 9]},
                    {"input_ids": [5, 6, 7], "attention_mask": [1]*3, "labels": [-100, 6, 7]}]
        batch = collate(features, pad_id=0)
        self.assertEqual(batch["logits_to_keep"].tolist(), [0, 1, 2, 3])
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, 8, 9], [6, 7, -100, -100]])
        torch.manual_seed(0)
        full_logits = torch.randn(2, 5, 11)
        full_labels = torch.tensor([f["labels"] + [-100]*(5-len(f["labels"])) for f in features])
        expected = torch.nn.functional.cross_entropy(full_logits[:, :-1].reshape(-1, 11), full_labels[:, 1:].reshape(-1))
        actual = answer_loss(SimpleNamespace(logits=full_logits[:, batch["logits_to_keep"]]), batch["labels"])
        self.assertTrue(torch.allclose(actual, expected))
        self.assertTrue(torch.allclose(answer_loss(SimpleNamespace(logits=full_logits[:, batch["logits_to_keep"]]),
                                                   batch["labels"], num_items_in_batch=8), expected / 2))

    def test_decision_loss_adds_per_example_action_term(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from types import SimpleNamespace
        from webagent.training import DECISION_TOKENS, decision_loss
        torch.manual_seed(0)
        n = DECISION_TOKENS
        logits = torch.randn(2, n + 4, 11)
        labels = torch.full((2, n + 4), -100)
        labels[0] = torch.randint(0, 11, (n + 4,))      # long answer
        labels[1, :n] = torch.randint(0, 11, (n,))      # short answer
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 11), labels.reshape(-1),
                                               ignore_index=-100, reduction="none").view(2, -1)
        tokens = ce.sum() / labels.ne(-100).sum()
        decision = (ce[0, :n].mean() + ce[1, :n].mean()) / 2
        out = SimpleNamespace(logits=logits)
        self.assertTrue(torch.allclose(decision_loss(out, labels), tokens + decision))
        self.assertTrue(torch.allclose(decision_loss(out, labels, num_items_in_batch=40, accumulation=4, weight=2.0),
                                       ce.sum() / 40 + 2.0 * decision / 4))


    def test_margins_detect_greedy_mismatch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from webagent.training import ACTION_INDEX, margin_summary, margins
        n = ACTION_INDEX + 3
        labels = torch.full((2, n), -100)
        labels[0] = torch.arange(n) % 5
        labels[1, :ACTION_INDEX + 1] = torch.arange(ACTION_INDEX + 1) % 5
        logits = torch.zeros(2, n, 5)
        for row in range(2):
            for t in range(n):
                if labels[row, t] >= 0:
                    logits[row, t, labels[row, t]] = 2.0     # gold wins by 2 everywhere
        logits[0, n - 1, (labels[0, n - 1] + 1) % 5] = 3.0  # except the last token of row 0
        logits[1, ACTION_INDEX, (labels[1, ACTION_INDEX] + 1) % 5] = 2.5  # and row 1's action token
        smallest, action = margins(logits, labels)
        self.assertEqual(smallest.tolist(), [-1.0, -0.5])
        self.assertEqual(action.tolist(), [2.0, -0.5])
        summary = margin_summary(smallest.tolist(), action.tolist(), ["extract", "click"])
        self.assertEqual((summary["exact"], summary["action_accuracy"]), (0.0, 0.5))
        self.assertEqual(summary["exact_by_action"], {"click": 0.0, "extract": 0.0})
        good = margin_summary([3.0, 3.0], [3.0, 3.0], ["extract", "click"])
        self.assertEqual(good["exact"], 1.0)
        self.assertLess(good["margin_loss"], summary["margin_loss"])

GITHUB_CARD = """- banner [ref=e1]:
  - link "Pricing" [ref=e2]:
    - /url: /pricing
- main [ref=e3]:
  - combobox "Search repositories" [ref=e4]
  - listitem "webagent-llm." [ref=e5]:
    - heading [level=3] [ref=e6]:
      - link "webagent-llm" [ref=e7] [cursor=pointer]:
        - /url: /Allra-Fintech/webagent-llm
    - generic [ref=e8]: Public
    - link "Allra-Fintech/webagent-llm's past year of commit activity" [ref=e9]:
      - /url: /Allra-Fintech/webagent-llm/graphs/commit-activity
      - img
    - generic "Local 4B \\"agent\\" toolkit" [ref=e10]
    - link "markdown" [ref=e11]:
      - /url: /search?q=topic%3Amarkdown+org%3AAllra-Fintech&type=Repositories
    - generic [ref=e12]: Python
    - generic [ref=e13]: •
    - link "3 stars in Allra-Fintech/webagent-llm" [ref=e14]:
      - /url: /Allra-Fintech/webagent-llm/stargazers
      - text: "3"
    - 'link "Next: page 2" [ref=e15]':
      - /url: /orgs/Allra-Fintech/repositories?page=2
"""


class PinnedTests(unittest.TestCase):
    ARIA = """- banner [ref=e1]:
  - navigation "Repository" [ref=e2]:
    - list [ref=e3]:
      - listitem [ref=e4]:
        - link "Code" [ref=e5]:
          - /url: /o/r
      - listitem [ref=e6]:
        - link "Actions" [ref=e7]:
          - /url: /o/r/actions
- main [ref=e8]:
  - link "Checks (2)" [ref=e9]:
    - /url: /o/r/pull/1/checks"""

    def test_repository_tabs_sit_above_every_window(self):
        text = render({"url": "https://github.com/o/r/pull/1", "aria": self.ARIA})["text"].splitlines()
        self.assertEqual(text[:3], ["# Repository navigation", '[e5] link "Code" https://github.com/o/r',
                                    '[e7] link "Actions" https://github.com/o/r/actions'])
        self.assertEqual(text[3], '[e9] link "Checks (2)" https://github.com/o/r/pull/1/checks')

    def test_dashboard_menu_and_repositories_are_pinned(self):
        aria = """- navigation "Site navigation" [ref=e1]:
  - link "Feed" [ref=e2]:
    - /url: /feed
- list "Top repositories" [ref=e3]:
""" + "".join(f"""  - listitem [ref=e{n}0]:
    - link "o/r{n}" [ref=e{n}1]:
      - /url: /o/r{n}
""" for n in (1, 2, 3)) + """- main [ref=e4]:
  - heading "Dashboard" [ref=e5]"""
        text = render({"url": "https://github.com/", "aria": aria})["text"].splitlines()
        self.assertEqual(text, ["# Site navigation navigation", '[e2] link "Feed" https://github.com/feed',
                                "# Top repositories list", '[e11] link "o/r1" https://github.com/o/r1',
                                '[e21] link "o/r2" https://github.com/o/r2', '[e31] link "o/r3" https://github.com/o/r3',
                                "# Dashboard"])

    def test_repository_list_filters_are_pinned(self):
        aria = """- navigation "Repository views" [ref=e1]:
  - link "Archived" [ref=e2]:
    - /url: "?q=archived:true"
- main [ref=e3]:
  - heading "Repositories list" [ref=e4]"""
        text = render({"url": "https://github.com/orgs/o/repositories", "aria": aria})["text"].splitlines()
        self.assertEqual(text, ["# Repository views navigation",
                                '[e2] link "Archived" https://github.com/orgs/o/repositories?q=archived:true',
                                "# Repositories list"])

    def test_not_found_page_says_so(self):
        aria = """- main [ref=e1]:
  - img "%s" [ref=e2]
  - button "Search" [ref=e3]"""
        page = {"url": "https://github.com/o/none", "aria": aria % "404 “This is not the web page you are looking for”"}
        self.assertEqual(render(page)["text"].splitlines(), ["# Page not found (404)", '[e3] button "Search"'])
        page["aria"] = aria % "404 errors per day"
        self.assertNotIn("not found", render(page)["text"])

    def test_every_menu_but_the_hidden_ones(self):
        aria = "".join(f"""- navigation "{name}" [ref=e{n}]:
  - link "{name} link" [ref=e{n}1]:
    - /url: /{n}
""" for n, name in enumerate(["Global", "Breadcrumbs", "Organization", "Something new"], 1)) + """- main [ref=e8]:
  - heading "People" [ref=e9]
- contentinfo [ref=e10]:
  - navigation "Company" [ref=e11]:
    - link "About" [ref=e12]:
      - /url: /about"""
        text = render({"url": "https://github.com/orgs/o/people", "aria": aria})["text"].splitlines()
        self.assertEqual(text, ["# Organization navigation", '[e31] link "Organization link" https://github.com/3',
                                "# Something new navigation",
                                '[e41] link "Something new link" https://github.com/4', "# People"])

    def test_not_pinned_twice_or_off_site(self):
        inside = self.ARIA.replace("- banner [ref=e1]:\n  - navigation", "- main [ref=e1]:\n  - navigation")
        self.assertEqual(render({"url": "https://github.com/o/r", "aria": inside})["text"].count('"Actions"'), 1)
        self.assertNotIn("Repository navigation", render({"url": "https://example.com/", "aria": self.ARIA})["text"])


class StartWindowTests(unittest.TestCase):
    SNAPSHOT = {"url": "https://github.com/o", "aria": "- main [ref=e1]:\n" + "".join(
        f"""  - link "{name}" [ref=e{n}]:
    - /url: {url}
  - text: {"x" * 6000}
""" for n, (name, url) in enumerate([("o/top-one", "/o/top-one"), ("o/deep-one", "/o/deep-one"), ("click", "/o/click"),
                                    ("Fix the parser for tabs", "/o/r/pull/7")], 2))}

    def window_of(self, text):
        return next(w for w in range(9) if text in render(self.SNAPSHOT, w)["text"])

    def test_starts_where_the_named_link_is(self):
        for task, link in [("in deep-one repo, give me 3 recent commits", "o/deep-one"), ("open the click repo", '"click"'),
                           ('open the PR "Fix the parser"', "Fix the parser"), ("open fix the parser for tabs", "Fix the parser")]:
            self.assertEqual(start_window(self.SNAPSHOT, task), self.window_of(link), task)
            self.assertGreater(start_window(self.SNAPSHOT, task), 0, task)

    def test_starts_at_the_top_otherwise(self):
        for task in ("click the first link", "open the top-one repo", "open deep-one-more", "find x/deep-one", 'open "Nothing here"',
                     'issues labeled "parser"'):
            self.assertEqual(start_window(self.SNAPSHOT, task), 0, task)


class AnswerUrlTests(unittest.TestCase):
    def test_colon_after_a_url_is_punctuation(self):
        seen = page_urls({"url": "https://github.com/dashboard", "text": ""})
        check_answer_urls("https://github.com/dashboard: Dashboard", seen)
        with self.assertRaises(ValueError):
            check_answer_urls("https://github.com/other: Other", seen)


class SignInTests(unittest.TestCase):
    ARIA = """- banner [ref=e1]:
  - link "Sign in" [ref=e2]:
    - /url: /login?return_to=x
- main [ref=e3]:
  - link "Open (0)" [ref=e4]:
    - /url: /o/r/pulls?q=review-requested%3A%40me"""

    def test_signed_out_header_is_shown_above_the_window(self):
        text = render({"url": "https://github.com/o/r/pulls", "aria": self.ARIA})["text"].splitlines()
        self.assertEqual(text[:2], ["# Not signed in", '[e2] link "Sign in" https://github.com/login?return_to=x'])
        signed_in = self.ARIA.replace('"Sign in"', '"Your profile"')
        self.assertNotIn("Not signed in", render({"url": "https://github.com/o/r/pulls", "aria": signed_in})["text"])

    def test_blocked_or_failed_finish_may_say_why(self):
        obs = {"url": "https://github.com/", "text": ""}
        validate_action({"type": "finish", "status": "blocked", "answer": "Please sign in and ask again."}, obs, ["github.com"])
        validate_action({"type": "finish", "status": "failed", "answer": "The page does not exist (404)."}, obs, ["github.com"])

    def test_signed_in_episodes_are_not_training_data(self):
        from webagent.data import validate_episode
        with self.assertRaisesRegex(ValueError, "signed-in"):
            validate_episode({"version": 3, "group": "g", "task": "t", "signed_in": True, "reviewed": True})
        step = lambda url: {"snapshot": {"url": url}}
        with self.assertRaisesRegex(ValueError, "signed-in"):  # one page outside the chosen repository is enough
            validate_episode({"version": 3, "group": "g", "task": "t", "signed_in": True, "reviewed": True,
                              "steps": [step("https://github.com/nerdyfactory/nerdyfactory.site"), step("https://github.com/")]})

    def test_signed_in_trainable_pages(self):
        from webagent.data import signed_in_trainable as ok
        repo = "https://github.com/nerdyfactory/nerdyfactory.site"
        self.assertTrue(ok(repo) and ok(repo + "/pulls?q=is%3Apr+reviewed-by%3A%40me") and ok(repo + "/blob/master/x.js"))
        self.assertTrue(ok("https://github.com/search?q=repo%3Anerdyfactory%2Fnerdyfactory.site+navbar&type=code"))
        for url in ("https://github.com/", "https://github.com/pulls/review-requested", "https://github.com/nerdyfactory",
                    "https://github.com/nerdyfactory/nerdyfactory.site-other", "https://github.com/Allra-Fintech/x",
                    "https://github.com/search?q=navbar&type=code",
                    "https://github.com/search?q=repo%3Anerdyfactory%2Fnerdyfactory.site+org%3AAllra-Fintech&type=code",
                    "https://github.com/search?q=repo%3AAllra-Fintech%2Fx&type=code"):
            self.assertFalse(ok(url), url)


class OutlineTests(unittest.TestCase):
    snapshot = {"url": "https://github.com/orgs/Allra-Fintech/repositories", "aria": GITHUB_CARD, "blocked": False}

    def test_github_outline(self):
        text = render(self.snapshot)["text"]
        self.assertEqual(text.splitlines(), [
            '[e4] combobox "Search repositories"',
            '[e7] link "webagent-llm" https://github.com/Allra-Fintech/webagent-llm',
            'Public · Local 4B "agent" toolkit · Python',
            '[e15] link "Next: page 2" https://github.com/orgs/Allra-Fintech/repositories?page=2',
        ])
        self.assertEqual(elements(render(self.snapshot))["e15"], {
            "role": "link", "name": "Next: page 2", "disabled": False,
            "url": "https://github.com/orgs/Allra-Fintech/repositories?page=2",
            "line": 'link "Next: page 2" https://github.com/orgs/Allra-Fintech/repositories?page=2'})

    def test_list_items_are_numbered_blocks_never_split(self):
        item = ('  - region "v{i}" [ref=r{i}]:\n    - heading "v{i}" [level=2] [ref=h{i}]\n'
                '    - link "v{i}" [ref=e{i}]:\n      - /url: /o/r/releases/tag/v{i}\n'
                + "".join(f'    - link "#{{i}}{n} {"x" * 60}" [ref=c{{i}}x{n}]:\n      - /url: /o/r/issues/{n}\n'
                          for n in range(8)))
        aria = "- main:\n  - navigation:\n" + "".join(f'    - listitem [ref=n{i}]:\n      - link "Tab {i}" [ref=t{i}]:\n'
                                                    f'        - /url: /o/r/t{i}\n' for i in range(3)) + \
            "".join(item.format(i=i) for i in range(60))
        snapshot = {"url": "https://github.com/o/r/releases", "aria": aria, "blocked": False}
        first = render(snapshot)
        lines = first["text"].splitlines()
        self.assertEqual(lines[:3], [f'[t{i}] link "Tab {i}" https://github.com/o/r/t{i}' for i in range(3)])  # nav: no numbers
        self.assertEqual(lines[3], "1. [e0] link \"v0\" https://github.com/o/r/releases/tag/v0")           # heading dropped
        self.assertTrue(lines[4].startswith('   [c0x0] link "#00 '))
        self.assertIn("   … ", "\n".join(lines[3:9]))                                                         # body collapsed
        self.assertEqual(elements(first)["e0"]["url"], "https://github.com/o/r/releases/tag/v0")
        second = render(snapshot, 1)["text"].splitlines()
        self.assertRegex(second[1], r"^\d+\. \[e\d+\] link")                                               # starts at an item
        self.assertTrue(lines[-2].startswith("   "))                                                           # ends after one

    def test_nested_lists(self):
        # Commits grouped by day: the bare day group is not an item, its commits are.
        commits = "".join(f'      - listitem [ref=c{i}]:\n        - link "Fix {i}" [ref=e{i}]:\n'
                          f'          - /url: /o/r/commit/{i}\n' for i in range(3))
        day = '  - listitem [ref=d{d}]:\n    - heading "Commits on Nov {d}" [level=3] [ref=h{d}]\n    - list [ref=l{d}]:\n'
        aria = "- main:\n" + "".join(day.format(d=d) + commits.replace("ref=", f"ref=x{d}") for d in range(3))
        lines = render({"url": "https://github.com/o/r/commits", "aria": aria, "blocked": False})["text"].splitlines()
        self.assertIn("Commits on Nov 0", lines[0])
        self.assertEqual(lines[1], '1. [x0e0] link "Fix 0" https://github.com/o/r/commit/0')
        # A day with fewer than 3 commits still shows each commit as an item (none folded away).
        two = "".join(f'      - listitem [ref=c{i}]:\n        - link "Fix {i}" [ref=e{i}]:\n'
                      f'          - /url: /o/r/commit/{i}\n        - text: committed\n        - text: by\n'
                      f'        - text: someone\n        - text: ago\n' for i in range(2))
        aria = "- main:\n" + "".join(day.format(d=d) + two.replace("ref=", f"ref=x{d}") for d in range(3))
        text = render({"url": "https://github.com/o/r/commits", "aria": aria, "blocked": False})["text"]
        self.assertNotIn("more lines", text)
        self.assertEqual(len(re.findall(r"^\d+\. \[x\de\d\] link", text, re.M)), 6)
        # Bullets inside a release item stay inside it (folded), not separate items.
        bullets = "".join(f'      - listitem [ref=b{{i}}x{n}]: note {n}\n' for n in range(5))
        release = '  - region "v{i}" [ref=r{i}]:\n    - link "v{i}" [ref=e{i}]:\n      - /url: /o/r/releases/tag/v{i}\n    - list:\n'
        aria = "- main:\n" + "".join((release + bullets).format(i=i) for i in range(3))
        text = render({"url": "https://github.com/o/r/releases", "aria": aria, "blocked": False})["text"]
        self.assertEqual([l for l in text.splitlines() if not l.startswith("   ")],
                         [f'{i + 1}. [e{i}] link "v{i}" https://github.com/o/r/releases/tag/v{i}' for i in range(3)])

    def test_collected_links_are_marked(self):
        from webagent.contracts import messages
        observation = render(self.snapshot)
        page = messages("t", observation, [dict(RECORD, url="https://github.com/Allra-Fintech/webagent-llm/")],
                        ["github.com"])[1]["content"]
        self.assertIn("Collected records: 1\n", page)
        self.assertIn('[e2] link "webagent-llm" https://github.com/Allra-Fintech/webagent-llm (collected)', page)
        self.assertNotIn("page=2 (collected)", page)

    def test_disabled_control_is_marked_and_rejected(self):
        aria = '- main:\n  - link [disabled] [aria-hidden] [ref=e9]:\n    - /url: /o/r/issues?page=4\n    - text: Next\n'
        observation = render({"url": "https://github.com/o/r/issues", "aria": aria, "blocked": False})
        self.assertEqual(observation["text"], '[e9] link "Next" (disabled) https://github.com/o/r/issues?page=4')
        self.assertTrue(elements(observation)["e9"]["disabled"])
        with self.assertRaisesRegex(ValueError, "disabled"):
            validate_action({"type": "click", "target_id": "e9"}, observation, ["github.com"])

    def test_unnamed_link_uses_all_inner_text(self):
        aria = ('- main:\n  - link [ref=e1]:\n    - /url: /encode/httpx/issues/3734\n    - generic [ref=e2]:\n'
                '      - text: The\n      - code [ref=e3]: create_ssl_context()\n      - text: call can consume memory\n')
        text = render({"url": "https://github.com/encode/httpx/issues", "aria": aria, "blocked": False})["text"]
        self.assertEqual(text, '[e1] link "The create_ssl_context() call can consume memory" '
                               'https://github.com/encode/httpx/issues/3734')

    def test_unknown_site_uses_base_rules_only(self):
        text = render(dict(self.snapshot, url="https://example.com/x"))["text"]
        self.assertIn("past year of commit activity", text)
        self.assertNotIn("Pricing", text)
        self.assertNotIn("•", text)

    def test_windows(self):
        aria = "- main:\n" + "".join(f'  - link "repo-{i}" [ref=e{i}]:\n    - /url: /r/{i}\n' for i in range(400))
        snapshot = {"url": "https://example.com/", "aria": aria, "blocked": False}
        first, second = render(snapshot), render(snapshot, 1)
        self.assertGreater(first["windows"], 2)
        self.assertLessEqual(len(first["text"]), rules_for("https://example.com/")["max_chars"] + 100)
        self.assertTrue(first["text"].endswith("(scroll down)"))
        self.assertTrue(second["text"].startswith("… "))
        self.assertNotIn("e0", elements(second))
        self.assertEqual(render(snapshot, 99)["window"], first["windows"] - 1)

    def test_scroll_moves_window(self):
        aria = "- main:\n" + "".join(f'  - link "repo-{i}" [ref=e{i}]:\n    - /url: /r/{i}\n' for i in range(400))

        class Long(FixtureBrowser):
            def observe(self):
                return {"url": "https://github.com/demo", "aria": aria, "blocked": False}

            def execute(self, action):
                pass
        episode = run(Long(), ScriptPolicy([{"type": "scroll", "direction": "down"},
                                            {"type": "scroll", "direction": "up"},
                                            {"type": "finish", "status": "complete"}]), "task", ["github.com"])
        self.assertEqual([s["window"] for s in episode["steps"]], [0, 1, 0])

    def test_rule_change_hiding_target_fails_build(self):
        from webagent import outline
        from webagent.data import validate_episode
        episode = dict(demo(), reviewed=True)
        self.assertEqual(len(validate_episode(episode)), 3)
        original, before = outline._site_files, rules_hash()
        outline._site_files = lambda: (("github.json", {"hosts": ["github.com"], "drop_name": ["^Repositories$"]}),)
        try:
            self.assertNotEqual(rules_hash(), before)
            with self.assertRaisesRegex(ValueError, "Step 0: Unknown or stale element ID"):
                validate_episode(episode)
        finally:
            outline._site_files = original


class RecorderTests(unittest.TestCase):
    def recorder(self, answers):
        from webagent.record import GuidedRecorder
        answers, said = iter(answers), []
        recorder = GuidedRecorder(ask=lambda prompt: next(answers), say=said.append)
        recorder.set_context(render(OutlineTests.snapshot), ["github.com"], [])
        return recorder, said

    def test_reasks_invalid_answers_then_returns_valid_actions(self):
        recorder, said = self.recorder([
            "x", "c", "e99", "e7", "",                 # bad menu key, unknown ID, then click e7
            "e", "3", "1", "9", "2", "y",              # extract: bad link number, bad description number
            "f", "e7", "e4", "llm", "", "n",           # fill: link is not fillable; no Enter; reject at confirm
            "d", "", "", "",                           # finish complete, no answer
        ])
        self.assertEqual(recorder.predict([]), {"type": "click", "target_id": "e7"})
        self.assertEqual(recorder.predict([]), {"type": "extract", "records": [{
            "ref": "e7", "description": 'Local 4B "agent" toolkit'}]})
        self.assertEqual(recorder.predict([]), {"type": "finish", "status": "complete"})
        errors = [line for line in said if "✗" in line]
        self.assertEqual(len(errors), 5, errors)

    def test_typed_description_must_be_on_page(self):
        recorder, said = self.recorder(["e", "1", "made up text", "Python", "y"])
        self.assertEqual(recorder.predict([])["records"][0]["description"], "Python")
        self.assertTrue(any("must appear exactly" in line for line in said))

    def test_scroll_guard_when_view_cannot_move(self):
        recorder, said = self.recorder(["s", "", "", "s", "d", "y", ""])   # cancel at guard, then force it
        self.assertEqual(recorder.predict([]), {"type": "scroll", "direction": "down"})
        self.assertTrue(any("No more outline lines below" in line for line in said))
        self.assertTrue(any("scroll cancelled" in line for line in said))

    def test_extract_offers_similar_unselected_links(self):
        from webagent.record import GuidedRecorder
        aria = "- main:\n" + "".join(
            f'  - link "repo-{i}" [ref=e{i}]:\n    - /url: /demo/repo-{i}\n  - text: Description {i}\n' for i in range(3)
        ) + '  - link "Next page" [ref=e9]:\n    - /url: /orgs/demo/repositories?page=2\n'
        observation = render({"url": "https://github.com/orgs/demo/repositories", "aria": aria, "blocked": False})
        collected = [{"name": "repo-2", "url": "https://github.com/demo/repo-2"}]
        names = {f"e{i}": f"repo-{i}" for i in range(3)}

        def extract(answers):
            answers, said = iter(answers), []
            recorder = GuidedRecorder(ask=lambda p: next(answers), say=said.append)
            recorder.set_context(observation, ["github.com"], collected)
            return recorder.predict([]), said
        action, said = extract(["e", "1", "", "1", "1", "y"])      # accept: adds repo-1 only (repo-2 collected)
        self.assertEqual([names[r["ref"]] for r in action["records"]], ["repo-0", "repo-1"])
        self.assertTrue(any("1 similar links" in line and "repo-1" in line for line in said))
        action, _ = extract(["e", "1", "n", "1", "y"])             # decline: keeps the single selection
        self.assertEqual([names[r["ref"]] for r in action["records"]], ["repo-0"])

    def test_recorded_episode_builds(self):
        from webagent.data import validate_episode
        from webagent.record import GuidedRecorder
        answers = iter(["c", "e3", "", "j", json.dumps(EXTRACT), "", "d", "", "", ""])
        episode = run(FixtureBrowser(), GuidedRecorder(ask=lambda p: next(answers), say=lambda *_: None),
                      "List all public repositories for demo", ["github.com"], group="demo")
        self.assertEqual(episode["status"], "complete", episode["error"])
        self.assertEqual(len(validate_episode(dict(episode, reviewed=True))), 3)


ISSUES = """- main:
  - link "Crash on empty input" [ref=e1]:
    - /url: /pallets/click/issues/12
  - text: "#12 · opened 2 days ago"
  - link "Docs typo" [ref=e2]:
    - /url: /pallets/click/issues/13
  - text: "#13 · opened 3 days ago"
  - link "Next" [ref=e3]:
    - /url: /pallets/click/issues?page=2
"""
FILES = """- main:
  - link "docs, (Directory)" [ref=e1]:
    - /url: /psf/requests/tree/main/docs
  - link "setup.py, (File)" [ref=e2]:
    - /url: /psf/requests/blob/main/setup.py
"""


class RecordTypeTests(unittest.TestCase):
    issue = {"number": 12, "title": "Crash on empty input", "url": "https://github.com/pallets/click/issues/12",
             "state": "open", "evidence": 'link "Crash on empty input" https://github.com/pallets/click/issues/12'}

    def observation(self, aria, url="https://github.com/pallets/click/issues"):
        return render({"url": url, "aria": aria, "blocked": False})

    extract = {"type": "extract", "records": [{"ref": "e1", "state": "open"}]}

    def test_issue_record_validation(self):
        from webagent.contracts import resolve_records
        observation = self.observation(ISSUES)
        self.assertEqual(resolve_records(self.extract, observation, ["github.com"], "issue"), [self.issue])
        for bad in ({"state": "merged"}, {"number": 12}, {"ref": "e3"}, {"ref": "e9"}, {"description": None}):
            item = dict(self.extract["records"][0], **bad)
            with self.assertRaises(ValueError, msg=bad):
                validate_action({"type": "extract", "records": [item]}, observation, ["github.com"], "issue")
        with self.assertRaises(ValueError):   # repository schema wants description, not state
            validate_action(self.extract, observation, ["github.com"])
        with self.assertRaisesRegex(ValueError, "Unknown record_type"):
            validate_action(self.extract, observation, ["github.com"], "nope")

    def test_collected_records_are_summarized(self):
        from webagent.contracts import collected_summary
        self.assertEqual(collected_summary([self.issue, dict(self.issue, url="https://github.com/a/b/issues/13/")]),
                         "Collected records: 2")

    def test_prompt_describes_record_type(self):
        from webagent.contracts import messages
        system = messages("t", self.observation(ISSUES), [], ["github.com"], "pull_request")[0]["content"]
        self.assertIn('{"ref":"e12","state":"open"}', system)
        self.assertIn("state (open|closed|merged)", system)
        self.assertIn("url, number, title are read from that link", system)
        self.assertNotIn("description", system)

    def test_recorder_issue_extract(self):
        from webagent.record import GuidedRecorder
        answers = iter(["e", "1", "", "c", ""])          # pick 1, accept similar #13, state closed for all
        recorder = GuidedRecorder(ask=lambda p: next(answers), say=lambda *_: None)
        recorder.set_context(self.observation(ISSUES), ["github.com"], [], "issue")
        self.assertEqual(recorder.predict([])["records"], [{"ref": "e1", "state": "closed"}, {"ref": "e2", "state": "closed"}])

    def test_file_kind_comes_from_link_name(self):
        from webagent.contracts import resolve_records
        records = resolve_records({"type": "extract", "records": [{"ref": "e1"}, {"ref": "e2"}]},
                                  self.observation(FILES, "https://github.com/psf/requests"), ["github.com"], "file")
        self.assertEqual([(r["name"], r["type"]) for r in records], [("docs", "folder"), ("setup.py", "file")])
        self.assertEqual(records[1]["evidence"], 'link "setup.py, (File)" https://github.com/psf/requests/blob/main/setup.py')

    def test_recorder_release_takes_tag_from_url(self):
        from webagent.record import GuidedRecorder
        aria = '- main:\n  - link "Version 2.0" [ref=e1]:\n    - /url: /o/r/releases/tag/v2.0.0\n'
        from webagent.contracts import resolve_records
        answers = iter(["e", "1", ""])
        recorder = GuidedRecorder(ask=lambda p: next(answers), say=lambda *_: None)
        observation = self.observation(aria, "https://github.com/o/r/releases")
        recorder.set_context(observation, ["github.com"], [], "release")
        action = recorder.predict([])
        self.assertEqual(action["records"], [{"ref": "e1"}])
        record = resolve_records(action, observation, ["github.com"], "release")[0]
        self.assertEqual(list(record), ["url", "tag", "title", "evidence"])
        self.assertEqual((record["tag"], record["title"]), ("v2.0.0", "Version 2.0"))

    def test_issue_episode_builds_and_scores(self):
        from webagent.data import validate_episode

        class Issues(FixtureBrowser):
            def observe(self):
                return {"url": "https://github.com/pallets/click/issues", "aria": ISSUES, "blocked": False}
        episode = run(Issues(), ScriptPolicy([self.extract,
                                              {"type": "finish", "status": "complete"}]),
                      "List open issues", ["github.com"], group="pallets", record_type="issue")
        self.assertEqual((episode["status"], episode["record_type"]), ("complete", "issue"), episode["error"])
        self.assertEqual(len(validate_episode(dict(episode, reviewed=True))), 2)
        expected = [{k: v for k, v in self.issue.items() if k != "evidence"}]
        self.assertTrue(score_records(episode["records"], expected, "issue")["exact_records"])
        self.assertFalse(score_records([dict(self.issue, state="closed")], expected, "issue")["exact_records"])


if __name__ == "__main__":
    unittest.main()


GENERIC = """- main:
  - searchbox "Find a repository" [ref=e1]
  - link "pallets/ click" [ref=e2]:
    - /url: /pallets/click
  - link "Team Board" [ref=e3]:
    - /url: /orgs/vitejs/projects/1
  - link "Python 3.11 cleanups (" [ref=e4]:
    - /url: /pallets/click/commit/08b803cf32ceb2ae6a772c62d5da42757a897d44
  - link "CHANGES.md" [ref=e5]:
    - /url: /pallets/click/commit/08b803c#diff-d975bf659606195d2165918f93e1cf680ef68ea3c9cab994f033705fea8238b2
"""


class GenericActionTests(unittest.TestCase):
    observation = render({"url": "https://github.com/search?q=click", "aria": GENERIC, "blocked": False})
    domains = ["github.com"]

    def check(self, action, record_type=None):
        return validate_action(action, self.observation, self.domains, record_type)

    def test_fill_requires_boolean_submit(self):
        self.check({"type": "fill", "target_id": "e1", "text": "click", "submit": True})
        for bad in ({"type": "fill", "target_id": "e1", "text": "click"},
                    {"type": "fill", "target_id": "e1", "text": "click", "submit": "yes"}):
            with self.assertRaises(ValueError, msg=bad):
                self.check(bad)

    def test_finish_answer_is_nonempty_text(self):
        self.check({"type": "finish", "status": "complete", "answer": "76 open issues"})
        for bad in ({"type": "finish", "status": "failed", "answer": ""},
                    {"type": "finish", "status": "complete", "answer": " "},
                    {"type": "finish", "status": "complete", "answer": None},
                    {"type": "finish", "status": "complete", "note": "x"}):
            with self.assertRaises(ValueError, msg=bad):
                self.check(bad)

    def test_note_needs_short_text(self):
        self.check({"type": "note", "text": "pallets/click: 76 open issues."})
        for bad in ({"type": "note", "text": " "}, {"type": "note", "text": "x" * 301}, {"type": "note"},
                    {"type": "note", "text": "x", "answer": "y"}):
            with self.assertRaises(ValueError, msg=bad):
                self.check(bad)

    def test_use_case_holdout_is_stable_and_only_use_cases(self):
        names = [f"g4-org-compare-{i}-001.json" for i in range(400)]
        held = [n for n in names if held_out(n)]
        self.assertTrue(3 <= len(held) <= 25, len(held))
        self.assertEqual(held, [n for n in names if held_out(n)])
        self.assertFalse(any(held_out(n.replace("g4-", "gen-")) for n in names))

    def test_navigate_to_current_url_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Already on this URL"):
            self.check({"type": "navigate", "url": "https://github.com/search?q=click"})
        self.check({"type": "navigate", "url": "https://github.com/pricing"})

    def test_new_record_types(self):
        def one(ref, record_type, **model):
            return resolve_records({"type": "extract", "records": [dict(ref=ref, **model)]},
                                   self.observation, self.domains, record_type)[0]
        self.assertEqual(one("e2", None, description=None)["name"], "click")  # from the URL, not "pallets/ click"
        with self.assertRaisesRegex(ValueError, "not a repository link"):
            one("e3", None, description=None)                                    # a project board is no repository
        self.assertEqual({k: one("e3", "project")[k] for k in ("number", "name")}, {"number": 1, "name": "Team Board"})
        commit = one("e4", "commit")
        self.assertEqual((commit["sha"][:7], commit["title"]), ("08b803c", "Python 3.11 cleanups"))
        self.assertEqual(one("e5", "changed_file")["name"], "CHANGES.md")
        with self.assertRaises(ValueError):
            one("e2", "changed_file")
        self.assertEqual(score_records([commit], [dict(commit, title="Python 3.11 cleanups (#3921)")], "commit")["exact_records"], True)

    def test_legacy_fill_gets_submit_false(self):
        from webagent.legacy import upgrade
        episode = {"version": 3, "steps": [{"action": {"type": "fill", "target_id": "e1", "text": "x"}}]}
        self.assertEqual(upgrade(episode)["steps"][0]["action"]["submit"], False)
        self.assertNotIn("submit", episode["steps"][0]["action"])                # stored episode untouched
