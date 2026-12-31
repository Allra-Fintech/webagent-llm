import unittest

from webagent.browser import Browser


class ObserveRetryTests(unittest.TestCase):
    def browser(self, *results):
        browser, self.calls = object.__new__(Browser), 0
        results = iter(results)

        def observe():
            self.calls += 1
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result
        browser._observe = observe
        return browser

    def test_observes_again_when_a_late_navigation_destroys_the_page(self):
        lost = RuntimeError("Page.evaluate: Execution context was destroyed, most likely because of a navigation")
        self.assertEqual(self.browser(lost, lost, {"url": "x"}).observe(), {"url": "x"})
        with self.assertRaises(RuntimeError):
            self.browser(lost, lost, lost).observe()
        self.assertEqual(self.calls, 3)

    def test_other_errors_are_not_retried(self):
        with self.assertRaises(ValueError):
            self.browser(ValueError("Page escaped allowed domains"), {}).observe()
        self.assertEqual(self.calls, 1)
