"""Local model serving via an OpenAI-compatible HTTP endpoint."""
import json
import time
from urllib.request import Request, urlopen


class HTTPPolicy:
    """``last`` keeps the latest reply as the server sent it (raw text, token usage, seconds), also when it
    was not JSON, so a console can log what the model actually said."""

    def __init__(self, endpoint, model, timeout=120):
        self.endpoint, self.model, self.timeout = endpoint, model, timeout
        self.last = None

    def predict(self, messages):
        self.last, started = None, time.monotonic()
        request = Request(self.endpoint, data=json.dumps({
            "model": self.model, "messages": messages, "temperature": 0,
            "max_tokens": 4096, "response_format": {"type": "json_object"},
        }).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=self.timeout) as response:
            body = json.load(response)
        choice = body["choices"][0]
        raw = choice["message"]["content"]
        self.last = {"raw": raw, "finish_reason": choice.get("finish_reason"), "usage": body.get("usage"),
                     "seconds": round(time.monotonic() - started, 2)}
        return json.loads(raw)


class ScriptPolicy:
    """Deterministic replay policy for fixtures and demonstrations (actions with aria refs)."""
    page_ids = True

    def __init__(self, actions):
        self.actions = iter(actions)

    def predict(self, messages):
        return next(self.actions)
