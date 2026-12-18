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
"""
import argparse
import json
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


class StepPolicy:
    """Wraps the model: prints each proposed action and lets the user approve, edit or stop it."""

    def __init__(self, inner, step_mode):
        self.inner, self.step_mode, self.step = inner, step_mode, 0

    def set_context(self, observation, domains, records, record_type=None):
        self.observation, self.records = observation, records

    def predict(self, messages):
        self.step += 1
        started = time.monotonic()
        action = self.inner.predict(messages)
        obs = self.observation
        print(f"\n[step {self.step}] {obs['url']}  window {obs['window'] + 1}/{obs['windows']}  "
              f"collected {len(self.records)}  ({time.monotonic() - started:.1f}s)")
        print("  model:", json.dumps(action, ensure_ascii=False))
        while self.step_mode:
            choice = input("  [Enter] run  o outline  e edit  a auto  s stop > ").strip().lower()
            if choice == "":
                break
            if choice == "o":
                print(short_ids(obs)[0])  # the IDs the model and an edited action use
            elif choice == "a":
                self.step_mode = False
            elif choice == "s":
                return {"type": "finish", "status": "failed"}
            elif choice == "e":
                try:
                    action = json.loads(input("  action JSON> "))
                    print("  using:", json.dumps(action, ensure_ascii=False))
                except json.JSONDecodeError as exc:
                    print("  not JSON:", exc)
        return action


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
    session = args.session if Path(args.session).exists() else None
    with Browser(args.domains, headed=not args.headless, session=session) as browser:
        browser.open(args.start)
        print(__doc__.split("\n\n", 2)[2])
        while True:
            try:
                line = input(f"\ninstruction ({record_type or 'repository'}, "
                             f"{'step' if step_mode else 'auto'})> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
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
            policy = StepPolicy(model, step_mode)
            try:
                episode = run(browser, policy, line, args.domains, args.max_steps, "manual", record_type, history=args.history)
            except KeyboardInterrupt:
                print("\n  stopped")
                continue
            episode["inference"] = {"endpoint": args.endpoint, "model": args.model}
            if session:
                episode["signed_in"] = True
            path = output / f"{datetime.now():%Y%m%d-%H%M%S}.json"
            save_episode(episode, path)
            print(f"\n== {episode['status']}" + (f"  error: {episode['error']}" if episode["error"] else ""))
            if episode.get("answer"):
                print("   answer:", episode["answer"])
            if episode["status"] == "blocked" and episode.get("answer") and not args.headless \
                    and input("   sign in now in the browser window and run it again? [y/N] ").strip().lower() == "y":
                here = browser.page.url
                print("   session saved to", browser.login("https://github.com/login", args.session))
                browser.open(here)
                episode = run(browser, policy, line, args.domains, args.max_steps, "manual", record_type, history=args.history)
                episode["signed_in"] = True
                path = output / f"{datetime.now():%Y%m%d-%H%M%S}.json"
                save_episode(episode, path)
                print(f"\n== {episode['status']}" + (f"  answer: {episode['answer']}" if episode.get("answer") else ""))
            for record in episode["records"]:
                extra = {k: v for k, v in record.items() if k not in ("url", "evidence", "source_url")}
                print("  ", record["url"], json.dumps(extra, ensure_ascii=False))
            print(f"   {len(episode['records'])} records, {len(episode['steps'])} steps -> {path}")


if __name__ == "__main__":
    main()
