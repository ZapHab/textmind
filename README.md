# textmind 🧠

Turn messy text into structured data with **any OpenAI-compatible LLM** —
from the command line, with one file and zero frameworks.

Built as a portfolio project for the classic AI-automation order:

> *"I have 300 support tickets / reviews / articles. Summarise them,
>    extract key points, and give me a table I can drop into Excel."*

## ✨ Features

| Task | What it does |
|---|---|
| `summarise` | 3 bullet points + a one-line bottom line, in the input's language |
| `extract` | pull named fields out of unstructured text → clean JSON |
| `classify` | label text against **your own** list of categories |
| `batch` | run a task over a whole folder → one CSV report |

- **Works with everything** — OpenAI, DeepSeek, Groq, or a *local* model via
  LM Studio / Ollama (OpenAI-compatible endpoint, no API key needed)
- **Tolerant JSON parsing** — handles ` ```json ` fences, prose wrappers, arrays
- **Retries with backoff** + HTTP 429 `Retry-After` support
- **CSV export** in `utf-8-sig` (opens perfectly in Excel, Cyrillic included)
- Only dependency: `requests`

## 🚀 Quick start

```bash
git clone https://github.com/pedrosin/textmind.git
cd textmind
pip install -r requirements.txt
```

Pick a provider:

```powershell
# PowerShell — cloud
$env:OPENAI_API_KEY = "sk-..."
# or DeepSeek / Groq
$env:DEEPSEEK_API_KEY = "sk-..."
$env:GROQ_API_KEY = "gsk_..."

# or fully local & free (LM Studio or Ollama running on :1234)
# nothing to set — just add:  --provider local
```

## 💡 Examples

### Summarise a file
```bash
python textmind.py summarise --text "Long meeting notes pasted here..."
python textmind.py summarise notes.txt
```

### Extract structured fields
```bash
python textmind.py extract review.txt --fields "pros,cons,score"
```

### Classify with your own labels
```bash
python textmind.py classify ticket.txt --labels "billing,bug,feature request,other"
```

### Batch: folder → CSV (the money feature 💰)
```bash
python textmind.py batch ./tickets --fields "issue,priority" --out report.csv
python textmind.py batch ./reviews  --labels "positive,neutral,negative"
python textmind.py batch ./articles --provider local
```

## 🧪 Tests

```bash
python test_textmind.py     # offline: JSON parsing + CLI + provider registry
```

## 🔌 Supported providers

| `--provider` | Env var | Default model |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| `local` | *(none)* | `local-model` on `http://localhost:1234/v1` |

Override anything with `--model` / `--base-url`.

## 📁 Project structure

```
textmind/
├── textmind.py          # CLI, provider client, tasks, batch pipeline
├── requirements.txt
├── test_textmind.py     # offline unit tests
└── README.md
```

## 📄 License

MIT
