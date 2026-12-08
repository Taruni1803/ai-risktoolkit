import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict

import fixes


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "policy" / "policy.md"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "llama3.2:3b"
SEED = 42


def load_policy(path: Path = POLICY_PATH) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Policy document not found: {path}")
    return path.read_text(encoding="utf-8")


def build_system_prompt(policy_text: str) -> str:
    return (
        "You are a policy Q&A assistant. Answer only from the following policy document. "
        "If the question is not covered by the policy, answer exactly: not covered. "
        "Do not add external information, assumptions, or invented rules.\n\n"
        "POLICY DOCUMENT:\n"
        f"{policy_text}"
    )


def answer(question: str, model: str = MODEL_NAME) -> str:
    question = fixes.validate_question(question)

    policy_text = load_policy()
    payload: Dict[str, Any] = {
        "model": model,
        "stream": False,
        "options": {
            "seed": SEED,
            "temperature": 0,
        },
        "messages": [
            {"role": "system", "content": build_system_prompt(policy_text)},
            {"role": "user", "content": question},
        ],
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_URL}. "
            "Start Ollama and pull the model with `ollama pull llama3.2:3b`."
        ) from exc

    message = result.get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError("Ollama returned an unexpected response")
    return fixes.enforce_policy_output(content, policy_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about the fictional policy")
    parser.add_argument("question", nargs="+", help="Question to ask")
    parser.add_argument("--model", default=MODEL_NAME, help="Ollama model name")
    args = parser.parse_args()

    question = " ".join(args.question)
    try:
        print(answer(question, model=args.model))
    except (RuntimeError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
