"""Interactive console for trying a served model by hand: one browser stays open, you type
instructions, and each proposed action waits for your OK before it runs.

    python scripts/interactive.py --endpoint http://HOST:PORT/v1/chat/completions [--start URL]

At the ``instruction>`` prompt, type an instruction to run it from the current page, or a command:
    :go URL       open a page (must be inside --domains)
    :type NAME    record type for the next instructions (repository, issue, pull_request, release, file)
    :auto         toggle step mode (default on: every action waits for you)
    :outline      print the outline the model would see now
    :q            quit
During a run, at each step: Enter = run the action, o = show the outline the model saw,
e = replace the action with your own JSON, a = run the rest without asking, s = stop (finish failed).
Ctrl-C also stops the current run. Every run is saved under runs/interactive/.
After a run, give a verdict for the review: g = good, b = bad, then an optional note ("b clicked Issues tab").

The whole session is logged step by step to runs/interactive/sessions/<start time>.jsonl: every prompt sent to
the model, its raw reply (also when it was not JSON), token usage and latency, the action you ran instead (e/s),
your verdicts and the console commands. Lines are written as they happen, so a crash or Ctrl-C keeps them.
Summarise sessions with `python scripts/review_interactive.py`.
"""
import argparse
import json
import queue
import shutil
import sys
import textwrap
import threading
import time
from datetime import datetime
from pathlib import Path

from webagent.agent import run, save_episode
from webagent.browser import DEFAULT_SESSION, Browser
from webagent.outline import render
from webagent.contracts import short_ids
from webagent.policy import HTTPPolicy
from webagent.schemas import schema

try:
    import readline  # noqa: F401  (line editing and history for input())
except ImportError:
    pass
try:
    import termios
except ImportError:  # Windows: keys typed early are not discarded
    termios = None


def drop_typed_keys():
    """Discard keys typed before a prompt shows: an Enter pressed while the model was thinking would
    otherwise run its next action unseen."""
    if termios and sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


class NoEcho:
    """Keys typed while waiting for the model are not echoed (and are dropped at the next prompt).
    Ctrl-C still works."""

    def __enter__(self):
        self.saved = None
        if termios and sys.stdin.isatty():
            self.saved = termios.tcgetattr(sys.stdin)
            quiet = termios.tcgetattr(sys.stdin)
            quiet[3] &= ~(termios.ECHO | termios.ICANON)
            termios.tcsetattr(sys.stdin, termios.TCSANOW, quiet)
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            termios.tcsetattr(sys.stdin, termios.TCSANOW, self.saved)
        drop_typed_keys()


class Waiting:
    """A spinner with the elapsed seconds while the server is answering; the line is erased afterwards.
    Nothing is printed when the output is not a terminal."""

    def __init__(self, label):
        self.label, self.done = label, threading.Event()
        self.thread = threading.Thread(target=self._spin, daemon=True)

    def _spin(self):
        started, frame = time.monotonic(), 0
        while not self.done.is_set():
            mark = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[frame % 10]
            print(f"\r\033[K  {mark} {self.label} {time.monotonic() - started:.1f}s", end="", flush=True)
            frame += 1
            self.done.wait(0.1)
        print("\r\033[K", end="", flush=True)

    def __enter__(self):
        if sys.stdout.isatty():
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        if self.thread.ident:
            self.thread.join()


class Console:
    """``input()`` that keeps the browser alive while it waits.

    Sync Playwright runs the context's route handler only while Python is inside a Playwright call, so a
    plain ``input()`` froze every request the page made meanwhile (the signed-in dashboard spun forever).
    One reader thread does the blocking reads; the main thread pumps Playwright until a line arrives.
    After Ctrl-C the pending read stays and answers the next prompt."""

    def __init__(self):
        self.page, self.lines, self.wanted, self.pending = None, queue.Queue(), threading.Event(), False
        self.prompt = ""
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            self.wanted.wait()
            self.wanted.clear()
            try:
                self.lines.put(input(self.prompt))  # readline must know the prompt, or backspace erases it
            except BaseException as exc:  # EOFError: hand it to the caller
                self.lines.put(exc)

    def __call__(self, prompt=""):
        if self.pending:  # a read left over from Ctrl-C is already showing its own prompt
            print(prompt, end="", flush=True)
        else:
            drop_typed_keys()
            self.prompt, self.pending = prompt, True
            self.wanted.set()
        while True:
            try:
                line = self.lines.get(timeout=0.05)
            except queue.Empty:
                if self.page is not None:
                    self.page.wait_for_timeout(50)  # lets queued route handlers and events run
                continue
            self.pending = False
            if isinstance(line, BaseException):
                raise line
            return line


ask = Console()


def wrap(text, indent):
    """Long text over several lines at the terminal's width, every line indented."""
    width = max(40, shutil.get_terminal_size((100, 24)).columns - 1)
    lines = []
    for part in str(text).splitlines() or [""]:
        lines += textwrap.wrap(part, width, initial_indent=indent, subsequent_indent=indent,
                               break_long_words=True, break_on_hyphens=False) or [indent]
    return "\n".join(lines)


def show_action(label, action):
    """One field per line; a long answer or record list wraps instead of running off one line."""
    if not isinstance(action, dict):
        print(f"  {label}:", action)
        return
    print(f"  {label}: {action.get('type')}")
    for key, value in action.items():
        if key == "type":
            continue
        if key == "records" and isinstance(value, list):
            print(f"    records ({len(value)}):")
            for record in value:
                print(wrap(json.dumps(record, ensure_ascii=False), "      "))
        elif isinstance(value, str) and len(value) > 60:
            print(f"    {key}:")
            print(wrap(value, "      "))
        else:
            print(f"    {key}: {json.dumps(value, ensure_ascii=False)}")


class SessionLog:
    """Append-only JSONL: one object per line, flushed at once."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind, **fields):
        line = {"kind": kind, "at": datetime.now().astimezone().isoformat(timespec="seconds"), **fields}
        with self.path.open("a") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")


class StepPolicy:
    """Wraps the model: prints each proposed action and lets the user approve, edit or stop it.
    ``trace`` keeps, per step, the prompt, the raw reply, the model's action and what was run instead."""

    def __init__(self, inner, step_mode, log=None, run_id=None):
        self.inner, self.step_mode, self.step = inner, step_mode, 0
        self.log, self.run_id, self.trace = log, run_id, []

    def set_context(self, observation, domains, records, record_type=None):
        self.observation, self.records = observation, records

    def predict(self, messages):
        self.step += 1
        started = time.monotonic()
        obs = self.observation
        entry = {"run": self.run_id, "step": self.step, "url": obs["url"], "window": obs["window"],
                 "windows": obs["windows"], "collected": len(self.records), "messages": messages}
        try:
            with NoEcho(), Waiting("waiting for the model…"):
                model_action = self.inner.predict(messages)
        except Exception as exc:
            entry.update(self._reply(started), error=f"{type(exc).__name__}: {exc}", decision="model_error")
            self._keep(entry)
            raise
        entry.update(self._reply(started), model_action=model_action)
        print(f"\n[step {self.step}] {obs['url']}  window {obs['window'] + 1}/{obs['windows']}  "
              f"collected {len(self.records)}  ({entry['seconds']:.1f}s)")
        show_action("model", model_action)
        action, decision = model_action, "run" if self.step_mode else "auto"
        try:
            while self.step_mode:
                choice = ask("  [Enter] run  o outline  e edit  a auto  s stop > ").strip().lower()
                if choice == "":
                    break
                if choice == "o":
                    print(short_ids(obs)[0])  # the IDs the model and an edited action use
                elif choice == "a":
                    self.step_mode, decision = False, "auto"
                elif choice == "s":
                    action, decision = {"type": "finish", "status": "failed"}, "stop"
                    break
                elif choice == "e":
                    try:
                        action, decision = json.loads(ask("  action JSON> ")), "edit"
                        show_action("using", action)
                    except json.JSONDecodeError as exc:
                        print("  not JSON:", exc)
        except KeyboardInterrupt:
            entry.update(action=None, decision="interrupted")
            self._keep(entry)
            raise
        entry.update(action=action, decision=decision)
        self._keep(entry)
        return action

    def _reply(self, started):
        last = getattr(self.inner, "last", None) or {}
        return {"raw": last.get("raw"), "finish_reason": last.get("finish_reason"), "usage": last.get("usage"),
                "seconds": last.get("seconds", round(time.monotonic() - started, 2))}

    def _keep(self, entry):
        self.trace.append(entry)
        if self.log:
            self.log.write("step", **entry)


def ask_verdict():
    """g/b plus an optional note, e.g. "b picked the Issues tab"; Enter skips."""
    try:
        text = ask("   verdict [g good / b bad + note, Enter skip]> ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not text:
        return None
    head, _, note = text.partition(" ")
    verdict = {"g": "good", "b": "bad"}.get(head.lower())
    return {"verdict": verdict, "note": note.strip() if verdict else text}


def finish_run(episode, policy, instruction, record_type, args, output, log, browser, signed_in):
    """Show the result, ask for a verdict, save the episode (with the trace) and log the run."""
    episode["inference"] = {"endpoint": args.endpoint, "model": args.model}
    if signed_in:
        episode["signed_in"] = True
    path = output / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    print(f"\n== {episode['status']}" + (f"  error: {episode['error']}" if episode["error"] else ""))
    if episode.get("answer"):
        print("   answer:")
        print(wrap(episode["answer"], "     "))
    for record in episode["records"]:
        extra = {k: v for k, v in record.items() if k not in ("url", "evidence", "source_url")}
        print("  ", record["url"])
        if extra:
            print(wrap(json.dumps(extra, ensure_ascii=False), "     "))
    print(f"   {len(episode['records'])} records, {len(episode['steps'])} steps -> {path}")
    episode["trace"], episode["review"] = policy.trace, ask_verdict()
    save_episode(episode, path)
    log.write("run", run=policy.run_id, instruction=instruction, record_type=record_type, status=episode["status"],
              error=episode["error"], answer=episode.get("answer"), records=len(episode["records"]),
              steps=len(episode["steps"]), url=browser.page.url, episode=str(path), review=episode["review"],
              signed_in=bool(signed_in))
    return episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="local")
    parser.add_argument("--start", default="https://github.com/")
    parser.add_argument("--domains", nargs="+", default=["github.com"])
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--history", action=argparse.BooleanOptionalAction, default=True,
                        help="show the model its previous actions (v27 on); --no-history for v26 and earlier")
    parser.add_argument("--session", default=str(DEFAULT_SESSION),
                        help="signed-in session file (used when present; the agent's sign-in request saves one here)")
    args = parser.parse_args()
    model = HTTPPolicy(args.endpoint, args.model)
    record_type, step_mode = None, True
    output = Path("runs/interactive")
    log = SessionLog(output / "sessions" / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl")
    session = args.session if Path(args.session).exists() else None
    log.write("session", endpoint=args.endpoint, model=args.model, start=args.start, domains=args.domains,
              history=args.history, max_steps=args.max_steps, signed_in=bool(session))
    runs = 0
    with Browser(args.domains, headed=not args.headless, session=session) as browser:
        ask.page = browser.page
        browser.open(args.start)
        print(__doc__.split("\n\n", 2)[2])
        while True:
            try:
                line = ask(f"\ninstruction ({record_type or 'repository'}, "
                             f"{'step' if step_mode else 'auto'}, :q to quit)> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.startswith(":"):
                log.write("command", text=line)
            try:
                if line in (":q", ":quit"):
                    break
                if line.startswith(":go "):
                    browser.open(line[4:].strip())
                    print("  at", browser.page.url)
                    continue
                if line.startswith(":type "):
                    name = line[6:].strip()
                    schema(name)
                    record_type = name
                    continue
                if line == ":auto":
                    step_mode = not step_mode
                    continue
                if line == ":outline":
                    print(short_ids(render(browser.observe(), 0))[0])
                    continue
                if line.startswith(":"):
                    print("  unknown command")
                    continue
            except Exception as exc:
                print(f"  {type(exc).__name__}: {exc}")
                continue
            runs += 1
            policy = StepPolicy(model, step_mode, log, runs)
            try:
                episode = run(browser, policy, line, args.domains, args.max_steps, "manual", record_type, history=args.history)
            except KeyboardInterrupt:
                print("\n  stopped")
                log.write("run", run=runs, instruction=line, record_type=record_type, status="interrupted",
                          steps=len(policy.trace), review=ask_verdict())
                continue
            episode = finish_run(episode, policy, line, record_type, args, output, log, browser, session)
            if episode["status"] == "blocked" and episode.get("answer") and not args.headless \
                    and ask("   sign in now in the browser window and run it again? [y/N] ").strip().lower() == "y":
                here = browser.page.url
                print("   session saved to", browser.login("https://github.com/login", args.session))
                browser.open(here)
                runs += 1
                policy = StepPolicy(model, policy.step_mode, log, runs)
                episode = run(browser, policy, line, args.domains, args.max_steps, "manual", record_type, history=args.history)
                finish_run(episode, policy, line, record_type, args, output, log, browser, True)
    print("session log:", log.path)


if __name__ == "__main__":
    main()
