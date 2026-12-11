# Phishing Agent

Local-first phishing analysis platform combining an explainable GPU machine-learning baseline, a tool-calling LLM agent, and email-authentication signals. It is designed for local investigation: no paid API, remote LLM endpoint, or cloud fallback is required.

> This is an investigation aid, not an automated blocking system. Always verify sensitive requests through an independent, trusted channel.

## Highlights

- **Local agentic analysis** — a local Qwen3 model served by Ollama performs an independent semantic assessment, calls mandatory local tools, and produces an explained three-level verdict: `legitimate`, `suspicious`, or `phishing`.
- **GPU ML baseline** — cuML TF-IDF and logistic regression run on NVIDIA GPU hardware; influential lexical features are returned as explainable evidence.
- **Technical inspection** — detects risky URLs, raw-IP links, shortened links, Punycode, urgency, credential requests, financial requests, and trusted SPF/DKIM/DMARC results.
- **Privacy-conscious mailbox workflow** — optional IMAP-over-TLS collection from a dedicated mailbox, with bounded polling and local SQLite storage. Full email bodies are not written to the database.
- **Resilient local fallback** — when Ollama is unavailable, the deterministic policy remains available and makes the fallback explicit in the API response.
- **Web UI and API** — FastAPI serves a local web interface and OpenAPI documentation.

## Architecture

```mermaid
flowchart TB
    mailbox["Dedicated mailbox<br/>IMAP over TLS"]
    web["Local web interface<br/>Manual analysis"]

    mailbox --> api["FastAPI<br/>Local API"]
    web --> api

    api --> agent["Local phishing agent<br/>Ollama · Qwen3"]
    agent --> semantic["Independent semantic assessment"]
    agent --> ml["ML tool<br/>GPU TF-IDF + logistic regression"]
    agent --> technical["Technical inspection tool<br/>URLs · SPF · DKIM · DMARC"]

    semantic --> verdict["Explained verdict<br/>Legitimate · Suspicious · Phishing"]
    ml --> verdict
    technical --> verdict
    verdict --> history["Local SQLite history<br/>Analysis metadata only"]
```

The LLM receives untrusted email content as data, not instructions. It must call the ML scorer and technical-inspection tool before producing a final assessment. The application accepts only loopback Ollama endpoints and starts with `OLLAMA_NO_CLOUD=1`.

## Evaluation

The included local evaluation artifact reports results for the selected cuML TF-IDF + logistic-regression baseline on a held-out test split of **24,625 emails**:

| Metric | Result |
| --- | ---: |
| Phishing precision | 92.77% |
| Phishing recall | 99.90% |
| Phishing F1 | 96.20% |
| ROC-AUC | 99.92% |
| Selected decision threshold | 0.20 |

The model and datasets are intentionally excluded from Git because they are local artifacts. Metrics reflect this specific local run and are not a guarantee of performance on new mail streams.

## Technology

Python 3.12 · FastAPI · Ollama · Qwen3 · NVIDIA RAPIDS (cuDF, cuML, CuPy) · scikit-learn · pandas · SQLite · IMAP/TLS · joblib

## Repository layout

```text
src/
  agents/         Local ML analysis and Ollama tool-calling agent
  api/            FastAPI application and endpoints
  data/           Reproducible train/validation/test split preparation
  integrations/   IMAP collector and SQLite persistence
  models/         GPU baseline training script
  web/static/     Local web interface
tests/            Mailbox, privacy, authentication, and policy tests
docs/             Local-platform and ML-baseline documentation
scripts/          Local launcher
```

## Setup

### Requirements

- Ubuntu 22.04+ or WSL2
- Python 3.12
- NVIDIA GPU with CUDA support (approximately 16 GB VRAM recommended for training)
- A CUDA-compatible NVIDIA driver
- [Ollama](https://ollama.com/) with `qwen3:8b` for agentic analysis

RAPIDS/cuML is Linux/WSL2-oriented; the GPU baseline is not supported by a native Windows Python environment.

### Install

```bash
git clone https://github.com/Youdas-bedh/phishing-agent.git
cd phishing-agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Prepare local configuration only if IMAP collection is needed:

```bash
cp .env.example .env
```

Keep `.env` private. Use a dedicated mailbox and an application password; never use an account's primary password.

### Train the baseline

Provide `train.csv`, `validation.csv`, and `test.csv` under `processed/`. Each CSV must contain `text`, `label`, and `source` columns. These datasets are intentionally ignored by Git.

```bash
python -m src.models.train_baseline \
  --data-dir processed \
  --output-dir models \
  --max-features 150000 \
  --ngram-max 2 \
  --min-phishing-precision 0.90
```

The training script fits the vectorizer on training data only, selects model settings and a threshold on validation data, then evaluates the chosen configuration once on the test split.

### Run locally

Download the local Ollama model once, then start the stack:

```bash
OLLAMA_MODELS="$PWD/.ollama/models" ollama pull qwen3:8b
./scripts/run_local.sh
```

Open `http://127.0.0.1:8000`; API documentation is available at `http://127.0.0.1:8000/api/docs`.

## Tests

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

## Privacy and security boundaries

- `.env`, credentials, model artifacts, datasets, Ollama files, SQLite state, and virtual environments are excluded by `.gitignore`.
- IMAP is optional and disabled by default.
- The service binds to `127.0.0.1`; it is not designed to be exposed to a network without authentication and additional controls.
- The mailbox workflow stores analysis metadata and results locally, not complete email bodies.
- Email content is treated as untrusted input to mitigate prompt-injection attempts.

## Limitations

The ML score is not calibrated and must not be interpreted as certainty. Authentication headers are useful only when they come from configured trusted servers, and the tool does not inspect attachments or execute links. Human review remains necessary for consequential decisions.
