# Book Code

Working code for every example in the book. This repository is kept up to date when models and libraries change, so if the printed code stops working, the version here is the one to use.

## Model names change. This repo is the source of truth.

AI providers release new models and retire old ones every few months. The model names printed in the book were current when it went to press, and some will be replaced by the time you read it.

If an example fails with a "model not found" or deprecation error, the code is usually fine. Only the model name needs to change. Check the table below for the current names, or pull the latest version of this repo.

### Current models and libraries

| Purpose | Name | Last verified |
|---|---|---|
| Chat (small, fast, low cost) | `gpt-6-luna` | 2026-11-30 |
| Embeddings | `text-embedding-3-small` | 2026-11-30 |
| Vector database | `chromadb` 1.5.x | 2026-11-30 |
| OpenAI client | `openai` 3.x | 2026-11-30 |

Tested with Python 3.12 and 3.14.

## Setup

You need Python 3.12 or later and, for the OpenAI examples, an OpenAI API key with billing or credits set up.

### Option 1: venv and pip (what the book uses)

```bash
python -m venv venv
source venv/bin/activate           # macOS / Linux
venv\Scripts\activate              # Windows Command Prompt
venv\Scripts\Activate.ps1          # Windows PowerShell

python -m pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Option 2: uv

```bash
uv sync
```

### Add your API key

Copy the example file and put your key in it:

```bash
cp .env.example .env
```

`.env` should contain one line, with no quotes or `export` needed:

```
OPENAI_API_KEY=sk-your-own-key
```

`.env` is already in `.gitignore`. Never commit it or paste your key into code you share.

## Examples

| Folder | Book section | Run (from the folder, with the environment active) |
|---|---|---|
| `chat-vs-embedding/` | Comparing a chat response with an embedding response | `python chat.py`<br>`python embedding.py` |
| `chroma-setup/` | Setting up the development environment | `python app.py` (no API key needed)<br>`python raw_embed.py` |

The first time you run a Chroma example, Chroma downloads its default embedding model (about 80 MB). Later runs start immediately.
