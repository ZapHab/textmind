"""Offline unit tests for textmind. Run: python test_textmind.py"""
from __future__ import annotations

import sys

from textmind import PROVIDERS, build_parser, extract_json

FAILURES: list[str] = []


def check(name: str, actual, expected) -> None:
    ok = actual == expected
    if not ok:
        FAILURES.append(name)
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {actual!r}" + ("" if ok else f" (want {expected!r})"))


def main() -> None:
    # --- JSON extraction -------------------------------------------------
    check("plain json", extract_json('{"a": 1}'), {"a": 1})
    check(
        "fenced json",
        extract_json('```json\n{"a": 1}\n```'),
        {"a": 1},
    )
    check(
        "fenced no-lang",
        extract_json('```\n{"a": 1}\n```'),
        {"a": 1},
    )
    check(
        "surrounded by prose",
        extract_json('Here you go: {"a": 1} hope that helps!'),
        {"a": 1},
    )
    check(
        "array",
        extract_json("Result:\n[1, 2, 3]\ndone"),
        [1, 2, 3],
    )
    check(
        "nested",
        extract_json('{"user": {"name": "Ana", "tags": ["x"]}}'),
        {"user": {"name": "Ana", "tags": ["x"]}},
    )

    # --- CLI parsing -----------------------------------------------------
    p = build_parser()
    args = p.parse_args(["summarise", "--text", "hello world", "--provider", "local"])
    check("cli task", args.task, "summarise")
    check("cli provider", args.provider, "local")
    check("cli text", args.text, "hello world")

    args = p.parse_args(
        ["extract", "file.txt", "--fields", "title,author", "--provider", "deepseek"]
    )
    check("cli fields", args.fields, "title,author")
    check("cli provider2", args.provider, "deepseek")

    # --- providers registry ---------------------------------------------
    check("providers", sorted(PROVIDERS), ["deepseek", "groq", "local", "openai"])
    check("local has no key", PROVIDERS["local"]["key_env"], "")
    check("openai has key", PROVIDERS["openai"]["key_env"], "OPENAI_API_KEY")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
