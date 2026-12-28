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
        from webagent.outline import elements, render
        with Browser(["127.0.0.1"]) as browser:
            browser.open(self.url)
            snapshot = browser.observe()
            self.assertNotIn("Secret", snapshot["aria"])
            first = render(snapshot)
            targets = {e["name"]: i for i, e in elements(first).items()}
            self.assertIn("Search repositories", {e["name"] for e in elements(first).values() if e["role"] == "textbox"})
            action = {"type": "click", "target_id": targets["Repositories"]}
            validate_action(action, first, ["127.0.0.1"])
            browser.execute(action)
            second = render(browser.observe())
            self.assertIn("example public repository", second["text"])
            with self.assertRaises(ValueError):
                validate_action(action, second, ["127.0.0.1"])
            browser.open(self.url)
            external = {e["name"]: i for i, e in elements(render(browser.observe())).items()}["External link"]
            with self.assertRaises(ValueError):
                browser.execute({"type": "click", "target_id": external})

    def test_agent_episode_in_chromium(self):
        import re
        from webagent.agent import run
        from webagent.browser import Browser
        from webagent.evaluation import score_records
        record = {"name": "example", "url": self.url.replace("index.html", "acme/example"), "description": "example public repository"}

        class Policy:
            def predict(self, messages):
                content = messages[-1]["content"]
                if "Collected records: 0" not in content:
                    return {"type": "finish", "status": "complete"}
                if "example public repository" in content:
                    ref = re.search(r'\[(\w+)\] link "example"', content).group(1)
                    return {"type": "extract", "records": [{"ref": ref, "description": "example public repository"}]}
                return {"type": "click", "target_id": re.search(r'\[(\w+)\] link "Repositories"', content).group(1)}

        with Browser(["127.0.0.1"]) as browser:
            browser.open(self.url)
            episode = run(browser, Policy(), "List repositories", ["127.0.0.1"])
        self.assertEqual(episode["status"], "complete", episode["error"])
        self.assertTrue(score_records(episode["records"], [record])["exact_records"])
