"""
textmind - offline-friendly CLI that turns messy text into structured data
using any OpenAI-compatible LLM API (OpenAI, DeepSeek, Groq, Ollama, LM Studio).

Built as a portfolio project for the classic AI-automation order:

> *"I have 300 support tickets / reviews / articles. Summarise them,
>    extract the key points, and give me a table I can put in Excel."*

Tasks:
  summarise  - short summary of a text or of every file in a folder
  extract    - pull structured fields (JSON) out of unstructured text
  classify   - label text against your own list of categories
  batch      - run one task over a whole folder -> one CSV report

The script only depends on `requests`, so it works with:
  * OpenAI          (OPENAI_API_KEY)
  * DeepSeek        (DEEPSEEK_API_KEY)
  * Groq            (GROQ_API_KEY)
  * LM Studio / Ollama  (local, no key, base_url http://localhost:1234/v1)

Author: Eduard
License: MIT
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
log = logging.getLogger("textmind")

# ---------------------------------------------------------------------------
# Provider configuration
# ---------------------------------------------------------------------------

PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "llama-3.3-70b-versatile",
    },
    "local": {  # LM Studio or Ollama with the OpenAI-compatible endpoint
        "base_url": os.environ.get("LOCAL_LLM_URL", "http://localhost:1234/v1"),
        "key_env": "",
        "model": os.environ.get("LOCAL_LLM_MODEL", "local-model"),
    },
}


class LLMError(RuntimeError):
    """Raised when the model API cannot be reached or returns garbage."""


@dataclass
class Client:
    provider: str
    model: str
    base_url: str
    api_key: str
    temperature: float = 0.2
    max_retries: int = 3
    timeout: int = 120

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Client":
        cfg = PROVIDERS[args.provider]
        api_key = os.environ.get(cfg["key_env"], "") if cfg["key_env"] else "no-key"
        if cfg["key_env"] and not api_key:
            raise SystemExit(
                f"Missing API key: set the {cfg['key_env']} environment variable.\n"
                f"  PowerShell:  $env:{cfg['key_env']} = 'sk-...'\n"
                f"  or switch to a local model:  --provider local"
            )
        return cls(
            provider=args.provider,
            model=args.model or cfg["model"],
            base_url=args.base_url or cfg["base_url"],
            api_key=api_key,
            temperature=args.temperature,
        )

    # ------------------------------------------------------------------
    def chat(self, system: str, user: str) -> str:
        """Call the chat-completions endpoint with retries."""
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url.rstrip('/')}/chat/completions"

        last: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(
                    url, json=payload, headers=headers, timeout=self.timeout
                )
                if resp.status_code == 429:
                    wait = float(resp.headers.get("Retry-After", 2 ** attempt))
                    log.warning("rate limited, waiting %.1fs", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise LLMError("Empty response from model")
                return content.strip()
            except (requests.RequestException, KeyError, IndexError, LLMError) as exc:
                last = exc
                log.warning("attempt %d/%d failed: %s", attempt, self.max_retries, exc)
                time.sleep(2 ** attempt)
        raise LLMError(f"LLM call failed after {self.max_retries} attempts: {last}")

    # ------------------------------------------------------------------
    def chat_json(self, system: str, user: str) -> Any:
        """chat() + tolerant JSON extraction (models love wrapping in ```)."""
        raw = self.chat(system + "\nRespond with valid JSON only.", user)
        return extract_json(raw)


def extract_json(text: str) -> Any:
    """Pull the first JSON value out of a model reply."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start != -1:
            end = text.rfind(closer)
            if end > start:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    continue
    raise LLMError(f"Model did not return parseable JSON:\n{text[:400]}")


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

SYSTEM_SUMMARISE = (
    "You are a precise assistant. Summarise the user's text in at most "
    "3 short bullet points, then give one line 'Bottom line: ...'. "
    "Answer in the same language as the input text."
)

SYSTEM_EXTRACT = (
    "You extract structured data from unstructured text. "
    "Return a JSON object with exactly the fields the user requests. "
    "Use an empty string when a field is not present. Do not invent values."
)

SYSTEM_CLASSIFY = (
    "You are a text classifier. Choose exactly ONE label from the list the "
    "user provides. Reply with the label only, nothing else."
)


def task_summarise(client: Client, text: str) -> str:
    return client.chat(SYSTEM_SUMMARISE, text)


def task_extract(client: Client, text: str, fields: list[str]) -> dict[str, str]:
    user = f"Fields: {', '.join(fields)}\n\nText:\n{text}"
    data = client.chat_json(SYSTEM_EXTRACT, user)
    if not isinstance(data, dict):
        raise LLMError(f"Expected a JSON object, got: {type(data).__name__}")
    return {f: str(data.get(f, "")) for f in fields}


def task_classify(client: Client, text: str, labels: list[str]) -> str:
    user = f"Labels: {', '.join(labels)}\n\nText:\n{text}"
    answer = client.chat(SYSTEM_CLASSIFY, user)
    for label in labels:
        if label.lower() in answer.lower():
            return label
    return answer.strip()


# ---------------------------------------------------------------------------
# Batch mode
# ---------------------------------------------------------------------------


def iter_texts(paths: list[Path]) -> list[tuple[str, str]]:
    """Read every .txt/.md file (or raw strings) into (name, text) pairs."""
    out: list[tuple[str, str]] = []
    for p in paths:
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.suffix.lower() in {".txt", ".md", ".log", ".csv"}:
                    out.append((child.name, child.read_text(encoding="utf-8", errors="ignore")))
        else:
            out.append((p.name, p.read_text(encoding="utf-8", errors="ignore")))
    return out


def task_batch(
    client: Client,
    paths: list[Path],
    task: str,
    *,
    fields: list[str] | None = None,
    labels: list[str] | None = None,
    out: Path | None = None,
) -> Path:
    docs = iter_texts(paths)
    if not docs:
        raise SystemExit("No .txt/.md files found to process.")

    log.info("processing %d files with task=%r", len(docs), task)
    rows: list[dict[str, Any]] = []
    for i, (name, text) in enumerate(docs, start=1):
        try:
            if task == "summarise":
                result: Any = task_summarise(client, text)
                row = {"file": name, "summary": result}
            elif task == "extract":
                data = task_extract(client, text, fields or [])
                row = {"file": name, **data}
            else:
                row = {"file": name, "label": task_classify(client, text, labels or [])}
        except LLMError as exc:
            log.error("%s failed: %s", name, exc)
            row = {"file": name, "error": str(exc)[:120]}
        rows.append(row)
        log.info("[%d/%d] %s", i, len(docs), name)

    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path(f"textmind_{task}_{stamp}.csv")

    columns: list[str] = []
    for r in rows:
        for k in r:
            if k not in columns:
                columns.append(k)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone: {len(rows)} files -> {out.resolve()}")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="textmind",
        description="Summarise, extract and classify text with any OpenAI-compatible LLM.",
    )
    p.add_argument("task", choices=("summarise", "extract", "classify", "batch"))
    p.add_argument("input", nargs="?", help="text file, folder (batch), or use --text")
    p.add_argument("--text", help="inline text instead of a file")
    p.add_argument("--provider", choices=tuple(PROVIDERS), default="openai")
    p.add_argument("--model", help="override the default model name")
    p.add_argument("--base-url", help="override the API base URL")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--fields", help="extract: comma-separated field names")
    p.add_argument("--labels", help="classify: comma-separated labels")
    p.add_argument("--out", help="batch: output CSV path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.text and not args.input:
        build_parser().error("provide a file/folder or --text")

    client = Client.from_args(args)

    if args.task == "batch":
        if not args.input:
            build_parser().error("batch mode needs a folder or file argument")
        task_batch(
            client,
            [Path(args.input)],
            "summarise" if not args.fields and not args.labels else ("extract" if args.fields else "classify"),
            fields=[f.strip() for f in args.fields.split(",")] if args.fields else None,
            labels=[l.strip() for l in args.labels.split(",")] if args.labels else None,
            out=Path(args.out) if args.out else None,
        )
        return 0

    text = args.text or Path(args.input).read_text(encoding="utf-8", errors="ignore")

    if args.task == "summarise":
        print(task_summarise(client, text))
    elif args.task == "extract":
        fields = [f.strip() for f in (args.fields or "title,summary,keywords").split(",")]
        result = task_extract(client, text, fields)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        labels = [l.strip() for l in (args.labels or "positive,neutral,negative").split(",")]
        print(task_classify(client, text, labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
