import json
import tempfile
import unittest
from pathlib import Path
from webagent.agent import run
from webagent.contracts import allowed_url, validate_action
from webagent.data import build
from webagent.demo import demo, FixtureBrowser, RECORD
from webagent.evaluation import score_records, offline
from webagent.outline import elements, render, rules_for, rules_hash
from webagent.policy import ScriptPolicy
from webagent.training import encode_example


class CoreTests(unittest.TestCase):
    def test_complete_episode(self):
        episode = demo()
        self.assertEqual(episode["status"], "complete")
        self.assertEqual(len(episode["steps"]), 3)
        self.assertEqual(episode["records"][0]["source_url"], "https://github.com/demo")
        self.assertEqual(episode["steps"][2]["records_before"], episode["records"])

    def test_domain_boundary(self):
        for url in ("https://github.com.evil.test", "javascript:alert(1)", "https://github.com@evil.test", "https://github.com:9999/x"):
            self.assertFalse(allowed_url(url, ["github.com"]))
        self.assertTrue(allowed_url("https://github.com/org", ["github.com"]))

    def test_stale_id(self):
        browser = FixtureBrowser()
        browser.page = 1
        with self.assertRaises(ValueError):
            validate_action({"type": "click", "target_id": "e3"}, render(browser.observe()), ["github.com"])

    def test_unsupported_evidence(self):
        record = dict(RECORD, evidence="invented")
        with self.assertRaises(ValueError):
            validate_action({"type": "extract", "records": [record]}, render(FixtureBrowser().observe()), ["github.com"])

    def test_failed_action_and_budget(self):
        episode = run(FixtureBrowser(), ScriptPolicy([{"type": "click", "target_id": "bad"}]), "task", ["github.com"])
        self.assertEqual(episode["status"], "failed")
        episode = run(FixtureBrowser(), ScriptPolicy([]), "task", ["github.com"], max_steps=0)
        self.assertEqual(episode["status"], "budget_exhausted")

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
        self.assertEqual(elements(render(self.snapshot))["e15"], {"role": "link", "name": "Next: page 2"})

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
            "f", "e7", "e4", "llm", "n",               # fill: link is not fillable; reject at confirm
            "d", "", "",                               # finish complete
        ])
        self.assertEqual(recorder.predict([]), {"type": "click", "target_id": "e7"})
        self.assertEqual(recorder.predict([]), {"type": "extract", "records": [{
            "name": "webagent-llm", "url": "https://github.com/Allra-Fintech/webagent-llm",
            "description": 'Local 4B "agent" toolkit',
            "evidence": 'link "webagent-llm" https://github.com/Allra-Fintech/webagent-llm'}]})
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

        def extract(answers):
            answers, said = iter(answers), []
            recorder = GuidedRecorder(ask=lambda p: next(answers), say=said.append)
            recorder.set_context(observation, ["github.com"], collected)
            return recorder.predict([]), said
        action, said = extract(["e", "1", "", "1", "1", "y"])      # accept: adds repo-1 only (repo-2 collected)
        self.assertEqual([r["name"] for r in action["records"]], ["repo-0", "repo-1"])
        self.assertTrue(any("1 similar links" in line and "repo-1" in line for line in said))
        action, _ = extract(["e", "1", "n", "1", "y"])             # decline: keeps the single selection
        self.assertEqual([r["name"] for r in action["records"]], ["repo-0"])

    def test_recorded_episode_builds(self):
        from webagent.data import validate_episode
        from webagent.record import GuidedRecorder
        answers = iter(["c", "e3", "", "j", json.dumps({"type": "extract", "records": [RECORD]}), "", "d", "", ""])
        episode = run(FixtureBrowser(), GuidedRecorder(ask=lambda p: next(answers), say=lambda *_: None),
                      "List all public repositories for demo", ["github.com"], group="demo")
        self.assertEqual(episode["status"], "complete", episode["error"])
        self.assertEqual(len(validate_episode(dict(episode, reviewed=True))), 3)


if __name__ == "__main__":
    unittest.main()
