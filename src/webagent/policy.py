"""Local model serving via an OpenAI-compatible HTTP endpoint."""
import json
from urllib.request import Request, urlopen


class HTTPPolicy:
    def __init__(self, endpoint, model, timeout=120):
        self.endpoint, self.model, self.timeout = endpoint, model, timeout

    def predict(self, messages):
        request = Request(self.endpoint, data=json.dumps({
            "model": self.model, "messages": messages, "temperature": 0,
            "max_tokens": 4096, "response_format": {"type": "json_object"},
        }).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=self.timeout) as response:
            body = json.load(response)
        return json.loads(body["choices"][0]["message"]["content"])


class ScriptPolicy:
    """Deterministic replay policy for fixtures and demonstrations (actions with aria refs)."""
    page_ids = True

    def __init__(self, actions):
        self.actions = iter(actions)

    def predict(self, messages):
        return next(self.actions)
