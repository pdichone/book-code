# Book Code

Working code for every example in the book. This repository is kept up to date when models and libraries change, so if the printed code stops working, the version here is the one to use.

## Model names change. This repo is the source of truth.

AI providers release new models and retire old ones every few months. The model names printed in the book were current when it went to press, and some will be replaced by the time you read it.

If an example fails with a "model not found" or deprecation error, the code is usually fine. Only the model name needs to change. Check the table below for the current names, or pull the latest version of this repo.

### Current models

| Purpose | Model | Last verified |
|---|---|---|
| Chat (small, fast, low cost) | `gpt-6-luna` | 2026-11-30 |
| Embeddings | `text-embedding-3-small` | 2026-11-30 |

Library: `openai` 3.60.0 (pinned in `pyproject.toml`).

## Setup

You need Python 3.10+ and an OpenAI API key.

1. Install [uv](https://docs.astral.sh/uv/).
2. Copy the example environment file and add your key:

   ```bash
   cp .env.example .env
   # then edit .env and set OPENAI_API_KEY
   ```

3. Install dependencies:

   ```bash
   uv sync
   ```

## Examples

| Folder | Book section | Run |
|---|---|---|
| `chat-vs-embedding/` | Comparing a chat response with an embedding response | `uv run --env-file .env chat-vs-embedding/chat.py`<br>`uv run --env-file .env chat-vs-embedding/embedding.py` |

## Keep your key private

`.env` is listed in `.gitignore`. Never commit it or paste your key into code you share.
