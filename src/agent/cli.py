"""Interactive CLI.

    uv run python -m agent.cli              # auto: Gemini if GOOGLE_API_KEY is set, else fake
    uv run python -m agent.cli --mode fake  # force the offline fake LLM
    uv run python -m agent.cli --trace      # also print tool calls per turn
"""

from __future__ import annotations

import argparse
import uuid

from agent.llm import make_llm
from agent.service import Assistant


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "fake", "gemini"], default=None)
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()

    bot = Assistant(llm=make_llm(args.mode))
    thread = uuid.uuid4().hex[:8]
    print(f"Shopping assistant [{bot.llm.name}] thread={thread}. Ctrl-D to quit.")
    while True:
        try:
            msg = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not msg:
            continue
        res = bot.chat(thread, msg)
        while res["pending_confirmation"]:
            ans = input(f"\nbot> {res['response']} [y/n] ").strip().lower()
            res = bot.confirm(thread, ans.startswith("y"))
        print(f"\nbot> {res['response']}")
        if args.trace:
            print(f"     [intent={res['intent']} trace={res['trace']} "
                  f"cart={res['cart']} {res['latency_ms']}ms]")


if __name__ == "__main__":
    main()
