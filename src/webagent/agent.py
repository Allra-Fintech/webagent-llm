"""Bounded execution with durable, training-compatible episode traces."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from .contracts import messages, validate_action


def run(browser, policy, task, domains, max_steps=30, group="unknown"):
    records, steps = {}, []
    started = time.monotonic()
    status, error = "budget_exhausted", None
    last_observation = None
    for _ in range(max_steps):
        try:
            observation = browser.observe()
            last_observation = observation
            if observation.get("blocked"):
                status = "blocked"
                break
            prompt = messages(task, observation, list(records.values()), domains)
            action = policy.predict(prompt)
            step = {"observation": observation, "action": action, "records_before": list(records.values())}
            steps.append(step)
            validate_action(action, observation, domains)
            if action["type"] == "finish":
                status = action["status"]
                break
            if action["type"] == "extract":
                for record in action["records"]:
                    records[record["url"].rstrip("/")] = dict(record, source_url=observation["url"])
            else:
                browser.execute(action)
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            break
    return {"version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "last_observation": last_observation, "task": task, "group": group, "domains": domains,
            "steps": steps, "records": list(records.values()), "status": status,
            "error": error, "elapsed_seconds": time.monotonic() - started, "reviewed": False}


def save_episode(episode, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(episode, indent=2, ensure_ascii=False) + "\n")
