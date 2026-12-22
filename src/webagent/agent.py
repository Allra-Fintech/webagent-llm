"""Bounded execution with durable, training-compatible episode traces."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from .contracts import check_answer_urls, check_note, describe_action, messages, page_urls, require_progress, resolve_records, to_page, validate_action
from .outline import render, rules_hash, start_window
from .schemas import DEFAULT, schema


REPEATS = 3


def run(browser, policy, task, domains, max_steps=30, group="unknown", record_type=None, today=None, history=False):
    """Each step stores the raw snapshot plus the outline window it was shown.

    Episodes store actions with aria refs: a policy with ``page_ids`` (scripted, recorders) gives them,
    a model's short IDs are mapped back (``contracts.to_page``).
    ``scroll`` moves the outline window (and wheels the page for lazy content);
    any other page-changing action resets it to the top. ``history`` shows the model its previous actions;
    turn it on only for a model trained with them (v27 on). The same action in the same state (page, window,
    records, notes) fails the run the REPEATS-th time: a search and a wrong result used to alternate until the
    step budget ran out.
    """
    schema(record_type)  # fail fast on an unknown type
    today = today or datetime.now().astimezone().date().isoformat()
    seen = set()  # URLs shown so far; an answer may only link these
    done, times = [], {}  # describe_action lines so far; how often each (state, action) came up
    records, steps, notes = {}, [], []  # notes: texts of note actions, shown in later prompts
    started = time.monotonic()
    status, error, answer = "budget_exhausted", None, None
    last_snapshot, window = None, 0
    for _ in range(max_steps):
        try:
            snapshot = browser.observe()
            last_snapshot = snapshot
            if snapshot.get("blocked"):
                status = "blocked"
                break
            if not steps and not getattr(policy, "page_ids", False):  # recorded plans scroll by themselves
                window = start_window(snapshot, task)
            observation = render(snapshot, window)
            window = observation["window"]
            seen |= page_urls(observation)
            prompt = messages(task, observation, list(records.values()), domains, record_type, today, notes,
                              done if history else ())
            if hasattr(policy, "set_context"):  # interactive recorder needs the structured view
                policy.set_context(observation, domains, list(records.values()), record_type)
            action = policy.predict(prompt)
            steps.append({"snapshot": snapshot, "window": window, "action": action,
                          "records_before": list(records.values())})
            if not getattr(policy, "page_ids", False):  # a model answers with the prompt's short IDs
                action = steps[-1]["action"] = to_page(action, observation)
            validate_action(action, observation, domains, record_type)
            if action["type"] == "finish":
                check_answer_urls(action.get("answer"), seen)
                status, answer = action["status"], action.get("answer")
                break
            described = describe_action(action, observation)
            target = "" if action["type"] != "click" or "http" in described else action["target_id"].rpartition("e")[2]
            state = (observation["url"], window, len(records), len(notes), described, target)
            times[state] = times.get(state, 0) + 1
            if times[state] >= REPEATS:
                raise ValueError(f"stuck: {described} chosen {REPEATS} times on the same page")
            done.append(described)
            if action["type"] == "note":  # memory only: the page does not change
                check_note(action["text"], notes, seen)
                notes.append(action["text"])
                continue
            if action["type"] == "extract":
                extracted = resolve_records(action, observation, domains, record_type)
                require_progress(extracted, list(records.values()))
                for record in extracted:
                    records[record["url"].rstrip("/")] = dict(record, source_url=observation["url"])
                continue
            browser.execute(action)
            if action["type"] == "scroll":
                window = max(0, window + (1 if action["direction"] == "down" else -1))
            elif action["type"] in ("click", "navigate"):
                window = 0
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            break
    return {"version": 3, "outline_hash": rules_hash(), "created_at": datetime.now(timezone.utc).isoformat(),
            "last_snapshot": last_snapshot, "today": today, "task": task, "record_type": record_type or DEFAULT, "group": group, "domains": domains,
            "steps": steps, "records": list(records.values()), "answer": answer, "status": status,
            "error": error, "elapsed_seconds": time.monotonic() - started, "reviewed": False}


def save_episode(episode, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(episode, indent=2, ensure_ascii=False) + "\n")
