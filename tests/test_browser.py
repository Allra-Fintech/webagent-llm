import functools
import http.server
import os
import threading
import unittest
from pathlib import Path


@unittest.skipUnless(os.environ.get("RUN_BROWSER_TESTS") == "1", "Set RUN_BROWSER_TESTS=1 after installing Chromium")
class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(Path(__file__).parent/"fixtures"))
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/index.html"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_observe_and_execute(self):
        from webagent.browser import Browser
        from webagent.contracts import validate_action
        with Browser(["127.0.0.1"]) as browser:
            browser.open(self.url)
            first = browser.observe()
            self.assertFalse(any(e["text"] == "Secret" for e in first["elements"]))
            target = next(e for e in first["elements"] if e["text"] == "Repositories")
            action = {"type": "click", "target_id": target["id"]}
            validate_action(action, first, ["127.0.0.1"])
            browser.execute(action)
            second = browser.observe()
            self.assertIn("example public repository", second["text"])
            with self.assertRaises(ValueError):
                validate_action(action, second, ["127.0.0.1"])
            browser.open(self.url)
            external = next(e for e in browser.observe()["elements"] if e["text"] == "External link")
            with self.assertRaises(ValueError):
                browser.execute({"type": "click", "target_id": external["id"]})

    def test_agent_episode_in_chromium(self):
        import json
        from webagent.agent import run
        from webagent.browser import Browser
        from webagent.evaluation import score_records
        record = {"name": "example", "url": self.url.replace("index.html", "example"), "description": None, "evidence": "example public repository"}

        class Policy:
            def predict(self, messages):
                state = json.loads(messages[-1]["content"])
                if state["collected_records"]:
                    return {"type": "finish", "status": "complete"}
                if "example public repository" in state["observation"]["text"]:
                    return {"type": "extract", "records": [record]}
                target = next(e for e in state["observation"]["elements"] if e["text"] == "Repositories")
                return {"type": "click", "target_id": target["id"]}

        with Browser(["127.0.0.1"]) as browser:
            browser.open(self.url)
            episode = run(browser, Policy(), "List repositories", ["127.0.0.1"])
        self.assertEqual(episode["status"], "complete", episode["error"])
        self.assertTrue(score_records(episode["records"], [record])["exact_records"])
