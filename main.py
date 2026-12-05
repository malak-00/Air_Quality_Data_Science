"""Command-line interface for the Air Quality Advisor agent.

Run:  python main.py
Each question is sent to the LangGraph agent. The agent's per-iteration log
is printed and also saved to logs/ (these files are our test logs).
"""
import json
from datetime import datetime
from pathlib import Path

from agent.graph import run_agent

LOG_DIR = Path("logs")


def print_log(log: list) -> None:
    """Show what the agent did, one line group per iteration."""
    for step in log:
        print(f"  [iteration {step.get('iteration')}] action: {step.get('action')}")
        if step.get("tool_input") is not None:
            print(f"      input : {step['tool_input']}")
        if step.get("tool_output") is not None:
            print(f"      output: {step['tool_output']}")


def main() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    log_file = LOG_DIR / f"session_{datetime.now():%Y%m%d_%H%M%S}.jsonl"

    print("Air Quality Advisor  (type 'quit' to exit)")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue

        # The interface must never crash because of the agent
        try:
            result = run_agent(question)
        except Exception as exc:
            print(f"\nAgent error: {exc}")
            continue

        print_log(result.get("log", []))
        print(f"\nAdvisor: {result.get('answer')}")
        print(f"(iterations used: {result.get('iterations')})")

        with open(log_file, "a", encoding="utf-8") as f:
            record = {"question": question, **result}
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    print("\nGoodbye.")


if __name__ == "__main__":
    main()
