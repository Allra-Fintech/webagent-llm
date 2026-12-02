import json
import tempfile
import unittest
from pathlib import Path
from webagent.agent import run
from webagent.contracts import allowed_url, validate_action
from webagent.data import build
from webagent.demo import demo, FixtureBrowser, RECORD
from webagent.evaluation import score_records, offline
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
            validate_action({"type": "click", "target_id": "0:repositories"}, browser.observe(), ["github.com"])

    def test_unsupported_evidence(self):
        record = dict(RECORD, evidence="invented")
        with self.assertRaises(ValueError):
            validate_action({"type": "extract", "records": [record]}, FixtureBrowser().observe(), ["github.com"])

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


if __name__ == "__main__":
    unittest.main()
