"""Summarise interactive console sessions (runs/interactive/sessions/*.jsonl) into improvement candidates.

    python scripts/review_interactive.py                    # the latest session
    python scripts/review_interactive.py --all              # every session
    python scripts/review_interactive.py S.jsonl [S2.jsonl] -o review.md
    python scripts/review_interactive.py S.jsonl --show 3.2 # full prompt and raw reply of run 3, step 2

Sections: totals, then candidates grouped by kind (the model's reply was not JSON or was cut off, an action
was rejected, you replaced the model's action, you stopped it, you marked the run bad), then every run step
by step. An element ID in an action is shown with the outline line it pointed at, taken from the prompt.
Sessions with a signed-in browser can name private repositories: keep the report local.
"""
import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

SESSIONS = Path("runs/interactive/sessions")
CONTEXT = 16384  # llama-server -c in CLAUDE.md


def load(paths):
    sessions = []
    for path in paths:
        lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        head = next((l for l in lines if l["kind"] == "session"), {})
        runs = defaultdict(lambda: {"steps": []})
        for line in lines:
            if line["kind"] == "step":
                runs[line["run"]]["steps"].append(line)
            elif line["kind"] == "run":
                runs[line["run"]].update({k: v for k, v in line.items() if k != "steps"})  # steps: a count
        sessions.append({"path": str(path), "head": head, "runs": [runs[k] for k in sorted(runs)]})
    return sessions


def element_line(step, target):
    """The outline line of ``target`` in the prompt the model saw."""
    if not target:
        return None
    prompt = step["messages"][-1]["content"]
    match = re.search(rf"^\s*(?:\d+\. )?\[{re.escape(target)}\] (.*)$", prompt, re.M)
    return match.group(1).strip() if match else f"{target} (not on this view)"


def show_action(step, action):
    if action is None:
        return "-"
    text = json.dumps(action, ensure_ascii=False)
    target = action.get("target_id") if isinstance(action, dict) else None
    line = element_line(step, target)
    return f"`{text}`" + (f" → {line}" if line else "")


def path_of(url):
    return re.sub(r"^https?://[^/]+", "", url or "") or "/"


def report(sessions):
    runs = [run for session in sessions for run in session["runs"]]
    steps = [step for run in runs for step in run["steps"]]
    out = [f"# Interactive review: {len(sessions)} session(s), {len(runs)} runs, {len(steps)} model calls", ""]
    for session in sessions:
        head = session["head"]
        out.append(f"- `{session['path']}` model `{head.get('model')}` at {head.get('endpoint')}"
                   f" history={head.get('history')} signed_in={head.get('signed_in')}")
    status = Counter(run.get("status", "unfinished") for run in runs)
    verdict = Counter((run.get("review") or {}).get("verdict") or "none" for run in runs)
    decisions = Counter(step.get("decision") for step in steps)
    seconds = [step["seconds"] for step in steps if step.get("seconds") is not None]
    prompt_tokens = [step["usage"]["prompt_tokens"] for step in steps if (step.get("usage") or {}).get("prompt_tokens")]
    out += ["", "## Totals", "",
            f"- status: {dict(status)}",
            f"- verdict: {dict(verdict)}",
            f"- step decisions: {dict(decisions)}  (run/auto = model action used, edit = replaced, stop, model_error)"]
    if seconds:
        out.append(f"- latency: median {statistics.median(seconds):.1f}s, max {max(seconds):.1f}s")
    if prompt_tokens:
        out.append(f"- prompt tokens: median {int(statistics.median(prompt_tokens))}, max {max(prompt_tokens)}"
                   f" (context {CONTEXT})")

    candidates = defaultdict(list)
    for run in runs:
        label = f"run {run.get('run')} \"{run.get('instruction', '?')}\""
        for step in run["steps"]:
            where = f"{label} step {step['step']} `{path_of(step['url'])}` window {step['window'] + 1}/{step['windows']}"
            if step.get("decision") == "model_error":
                raw = (step.get("raw") or "")[:300]
                candidates["Model reply unusable (not JSON, cut off, server error)"].append(
                    f"{where}: {step['error']} finish_reason={step.get('finish_reason')} raw=`{raw}`")
            elif step.get("finish_reason") == "length":
                candidates["Model reply hit max_tokens"].append(where)
            if step.get("decision") == "edit":
                kind = f"{step['model_action'].get('type')} → {step['action'].get('type')}"
                candidates[f"You replaced the action ({kind})"].append(
                    f"{where}\n  - model: {show_action(step, step['model_action'])}\n"
                    f"  - you: {show_action(step, step['action'])}")
            if step.get("decision") == "stop":
                candidates["You stopped the run"].append(f"{where}: model wanted {show_action(step, step['model_action'])}")
            usage = step.get("usage") or {}
            if usage.get("prompt_tokens", 0) > 0.8 * CONTEXT:
                candidates["Prompt near the context limit"].append(f"{where}: {usage['prompt_tokens']} tokens")
        error = run.get("error") or ""
        if error and not any(s.get("decision") == "model_error" for s in run["steps"]):
            last = run["steps"][-1] if run["steps"] else None
            kind = "Stuck (same action repeated)" if error.startswith("ValueError: stuck") else "Action rejected by validation"
            candidates[kind].append(f"{label}: {error}" + (f"\n  - last model action: {show_action(last, last.get('model_action'))}"
                                                            if last and last.get("model_action") else ""))
        if run.get("status") == "budget_exhausted":
            candidates["Step budget exhausted"].append(f"{label}: {len(run['steps'])} steps")
        review = run.get("review") or {}
        if review.get("verdict") == "bad":
            candidates["Marked bad"].append(f"{label} ({run.get('status')}): {review.get('note') or '(no note)'}")
        elif review.get("note"):
            candidates["Notes"].append(f"{label}: {review['note']}")

    out += ["", "## Improvement candidates", ""]
    if not candidates:
        out.append("None: every run went through without edits, errors or bad verdicts.")
    for kind, items in sorted(candidates.items(), key=lambda item: -len(item[1])):
        out += [f"### {kind} ({len(items)})", ""] + [f"- {item}" for item in items] + [""]

    out += ["## Runs", ""]
    for run in runs:
        review = run.get("review") or {}
        out.append(f"### run {run.get('run')}: {run.get('instruction', '?')}")
        out.append(f"status **{run.get('status', 'unfinished')}**"
                   + (f", error `{run['error']}`" if run.get("error") else "")
                   + (f", answer: {run['answer']}" if run.get("answer") else "")
                   + f", {run.get('records', 0)} records"
                   + (f", verdict {review.get('verdict')}: {review.get('note') or ''}" if review else "")
                   + (f", episode `{run['episode']}`" if run.get("episode") else ""))
        out.append("")
        for step in run["steps"]:
            mark = {"edit": " ✎", "stop": " ■", "model_error": " ✗", "interrupted": " ⏸"}.get(step.get("decision"), "")
            line = (f"{step['step']}.{mark} `{path_of(step['url'])}` w{step['window'] + 1}/{step['windows']}"
                    f" c{step['collected']} {step.get('seconds', 0):.1f}s: {show_action(step, step.get('model_action'))}")
            if step.get("decision") == "edit":
                line += f" ⇒ you: {show_action(step, step['action'])}"
            elif step.get("decision") == "model_error":
                line += f" raw `{(step.get('raw') or '')[:200]}` ({step['error']})"
            out.append(line)
        out.append("")
    return "\n".join(out)


def show(sessions, ref):
    run_id, _, step_id = ref.partition(".")
    for session in sessions:
        for run in session["runs"]:
            if str(run.get("run")) != run_id:
                continue
            for step in run["steps"]:
                if str(step["step"]) == step_id:
                    for message in step["messages"]:
                        print(f"===== {message['role']}\n{message['content']}\n")
                    print(f"===== raw reply ({step.get('finish_reason')}, {step.get('usage')})\n{step.get('raw')}")
                    if step.get("decision") == "edit":
                        print(f"===== you ran instead\n{json.dumps(step['action'], ensure_ascii=False)}")
                    return
    raise SystemExit(f"no step {ref}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("-o", "--output", help="write the markdown report here instead of printing it")
    parser.add_argument("--show", metavar="RUN.STEP", help="print one step's full prompt and raw reply")
    args = parser.parse_args()
    paths = args.sessions or sorted(SESSIONS.glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"no sessions in {SESSIONS}")
    if not args.sessions and not args.all:
        paths = paths[-1:]
    sessions = load(paths)
    if args.show:
        return show(sessions, args.show)
    text = report(sessions)
    if args.output:
        Path(args.output).write_text(text + "\n")
        print("wrote", args.output)
    else:
        print(text)


if __name__ == "__main__":
    main()
