# PavanGPT

A GPT-style chatbot built from scratch to understand how language models work:
a custom byte-level BPE tokenizer, a decoder-only Transformer in PyTorch, a training pipeline,
a Python-only FastAPI backend with streaming, and a React chat interface.

PavanGPT has two interchangeable engines, chosen by the `PROVIDER` environment variable:

* `local` (default): **its own trained weights**; no external LLM API is called.
* `gemini`: replies come from the Google Gemini API (see section 12b). Your messages are then sent to Google.

> **Be realistic.** A small model trained on a small dataset is a learning tool, not ChatGPT.
> Expect simple, repetitive, sometimes wrong answers. Quality depends on your data, model size and training time.

---

## 1. What is in the box

| Part | Technology | Where |
|---|---|---|
| Tokenizer | custom byte-level BPE (no tokenizer library) | `ai_model/tokenizer/bpe.py` |
| Model | decoder-only Transformer, written by hand | `ai_model/model/transformer.py` |
| Training | AdamW, cross-entropy, warm-up + cosine LR, checkpoints, resume | `ai_model/training/`, `scripts/` |
| Inference | temperature, top-k, top-p, repetition penalty, streaming | `ai_model/inference/engine.py` |
| Backend | FastAPI, Uvicorn, Pydantic (Python only) | `backend/app/` |
| Frontend | React + Vite (JavaScript) | `frontend/` |
| Deploy | Dockerfile (Hugging Face Spaces) + Vercel | `Dockerfile`, `deploy/` |

## 2. Architecture

```
text --BPE--> token ids --> token emb + position emb
   --> N x [ LayerNorm -> causal multi-head attention -> +residual
             LayerNorm -> feed-forward (4x, GELU)      -> +residual ]
   --> LayerNorm --> linear to vocabulary --> softmax --> next token
```

* **Causal mask:** a lower-triangular matrix blocks attention to future tokens.
* **Weight tying:** the output projection shares weights with the token embedding.
* **Training objective:** predict token *t+1* from tokens *0..t*; loss is cross-entropy.
* **Sampling:** logits -> repetition penalty -> temperature -> top-k -> top-p -> softmax -> sample.
* **Chat format:** conversations are rendered as `User: ...` / `PavanGPT: ...` lines; generation stops at
  `<|endoftext|>` or when the model starts a new `User:` line.
* **Context window:** the prompt keeps the newest turns that fit (`block_size - max_new_tokens`); older turns are dropped.

Everything is configured in `ai_model/config.json` (vocabulary size, embedding size, heads, layers, context
length, dropout, learning rate, batch size, epochs / iterations).

## 3. Folder structure

```
PavanGPT/
├── ai_model/
│   ├── config.json / config.demo.json   # hyper-parameters (demo = tiny, for smoke tests)
│   ├── config.py
│   ├── tokenizer/bpe.py
│   ├── model/transformer.py
│   ├── training/ (dataset.py, prepare.py, trainer.py)
│   ├── inference/ (engine.py, chat_format.py)
│   ├── datasets/raw/                    # PUT YOUR .txt TRAINING FILES HERE (sample_chat.txt = smoke test only)
│   └── checkpoints/                     # best.pt, last.pt, tokenizer.json (git-ignored)
├── backend/
│   ├── app/ (main.py, config.py, routes/, services/, schemas/)
│   └── requirements.txt                 # runtime deps used by the Docker image
├── frontend/                            # React + Vite app
├── scripts/                             # prepare_data.py train.py evaluate.py generate.py export_space.py
├── tests/                               # pytest suite
├── deploy/hf_space_README.md            # Space metadata used by export_space.py
├── Dockerfile  .dockerignore  .gitignore  .env.example
└── requirements.txt                     # everything for local training + serving + tests
```

The `Dockerfile` is at the project root (not in `backend/`) because the image needs both `backend/` and `ai_model/`.

---

## 4. Python environment setup (Windows PowerShell)

Install Python 3.10-3.12 from python.org (tick "Add python.exe to PATH") and Node.js 18+ (frontend only).

```powershell
cd PavanGPT
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

## 5. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows this installs the **CPU** build of PyTorch. For an NVIDIA GPU, install the CUDA build instead
(get the exact command for your CUDA version from https://pytorch.org/get-started/locally), for example:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"
```

Run the test suite once to confirm everything works (about 10 seconds):

```powershell
python -m pytest tests -q
```

## 6. Prepare your dataset

1. Put one or more UTF-8 `.txt` files in `ai_model/datasets/raw/`.
2. For a **chatbot**, use the chat format, with `<|endoftext|>` on its own line between conversations:

```
User: What is a tokenizer?
PavanGPT: A tokenizer converts text into token ids and back.
<|endoftext|>
User: Hi
PavanGPT: Hello! How can I help?
User: Who made you?
PavanGPT: Pavan built me to learn how GPT works.
<|endoftext|>
```

3. Plain prose (books, articles) also trains, but the model will then only continue text; use `/api/generate`
   or `python scripts/generate.py` for it, and mix in chat-format data for conversational behaviour.

`ai_model/datasets/raw/sample_chat.txt` is a **22 KB smoke-test file** (it repeats the same ~40 Q&A pairs, so its
validation loss is meaningless). Delete it when you add real data. Realistic data sizes: a few MB gives babbling,
tens of MB or more is where output starts to look like language.

## 7. Train the tokenizer and prepare data

```powershell
python scripts/prepare_data.py
```

This trains the BPE tokenizer (target size = `tokenizer.vocab_size`), writes `ai_model/checkpoints/tokenizer.json`
and the tokenised `train.bin` / `val.bin` (90 % / 10 %, contiguous split) in `ai_model/datasets/processed/`.

Quick try with the tiny demo config (takes about a minute):

```powershell
python scripts/prepare_data.py --config ai_model/config.demo.json
python scripts/train.py --config ai_model/config.demo.json
python scripts/generate.py --config ai_model/config.demo.json --chat --prompt "What is a tokenizer?"
```

## 8. Train the model

```powershell
python scripts/train.py
```

You will see training loss every `log_interval` steps and train/validation loss every `eval_interval` steps.
Files written to `ai_model/checkpoints/`:

* `best.pt`: weights only, saved whenever validation loss improves. **This is what the server loads.**
* `last.pt`: weights + optimizer state, for resuming.

Resume an interrupted run (Ctrl+C is safe; saves are atomic):

```powershell
python scripts/train.py --resume
python scripts/train.py --resume --max-iters 8000     # train longer than the config says
```

Tuning (in `ai_model/config.json`): `n_layer`, `n_embd`, `n_head`, `block_size`, `dropout`, `learning_rate`,
`batch_size`, `grad_accum_steps` (use if you run out of memory), `max_iters` or `epochs` (if `epochs` > 0 it
overrides `max_iters`), `device` (`auto`, `cpu`, `cuda`).

**Hardware and speed (measured on a 1-thread cloud CPU, so a normal laptop is faster):**

| Config | Parameters | Training | Inference |
|---|---|---|---|
| default (`config.json`: 4 layers, 256 dim, 256 context, 4000 vocab) | 4.2 M | about 4 s per step (batch 32 x 256 tokens) on 1 CPU thread; 5000 steps is hours on CPU, minutes on a CUDA GPU | about 36 tokens/s on 1 CPU thread |
| demo (`config.demo.json`) | 0.7 M | 600 steps in about a minute | much faster |

Parameter memory is about 4 bytes x parameters (the default model is about 17 MB). Training needs several times
that for gradients, optimizer state and activations. The inference loop has no KV cache (clarity over speed), so
speed falls as the context grows. If you scale up, scale data first: a bigger model on little data only memorises it.

## 9. Evaluate

```powershell
python scripts/evaluate.py
```

Prints loss and perplexity on the train and validation splits using `best.pt`.

## 10. Generate text from the command line

```powershell
python scripts/generate.py --chat --prompt "What is self-attention?" --temperature 0.7 --top-k 40
python scripts/generate.py --prompt "Once upon a time" --max-new-tokens 80      # plain continuation
```

Options: `--temperature` (0 = greedy), `--top-k` (0 = off), `--top-p`, `--repetition-penalty`, `--max-new-tokens`.
If no weights exist, the script prints how to train instead of using random weights.

## 11. Checkpoint management

* `best.pt` + `tokenizer.json` must always travel **together**. If you retrain the tokenizer, old checkpoints no
  longer match and must be retrained (the server refuses mismatched vocabulary sizes).
* Checkpoints are git-ignored on purpose. Back them up elsewhere (cloud drive, or a Hugging Face model repo, step 17).
* To keep several versions, copy `best.pt` to a dated name (`best-2026-12-05.pt`) and select it with
  `CHECKPOINT_NAME` on the server.
* The server loads weights with `torch.load(..., weights_only=True)`, so a tampered file cannot execute code on load.
  Still, only load checkpoints you created.

## 12. Start the backend

```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs for interactive API docs and http://localhost:8000/api/health to check status.
With no trained weights the API still starts; `/api/health` shows `"model_loaded": false` and chat returns a clear
503 message explaining how to train.

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | chat with per-session memory; streams Server-Sent Events by default (`"stream": false` for JSON) |
| `POST /api/generate` | raw text continuation, no session |
| `GET /api/health` | liveness + whether the model is loaded |
| `GET /api/model-info` | parameters, architecture, training steps, validation loss (no file paths) |
| `GET /api/settings` | defaults and limits used by the UI |
| `DELETE /api/sessions/{id}` | forget one conversation's server-side history |

Sessions: the browser creates a random id per conversation (16-64 chars `A-Za-z0-9_-`); the server keeps history
per id in memory (expires after `SESSION_TTL_SECONDS`, bounded by `MAX_SESSIONS`). Ids are unguessable, so one
user cannot read another's session. The in-memory store lives behind a small interface (`services/sessions.py`),
so swapping in a database later is a one-file change.

Configuration is by environment variable; see `.env.example` (CORS origins, limits, rate limit, timeouts, weight URLs).

## 12b. Use Google Gemini instead of the local model

Get a key in Google AI Studio (aistudio.google.com), then **only on the backend**:

```powershell
$env:PROVIDER = "gemini"
$env:GEMINI_API_KEY = "paste-your-key-here"
# optional: $env:GEMINI_MODEL = "gemini-2.5-flash"     (check AI Studio for current model names)
cd backend
uvicorn app.main:app --reload --port 8000
```

On Hugging Face Spaces: set `PROVIDER=gemini` as a **variable** and `GEMINI_API_KEY` as a **secret**.
Never put the key in the frontend, in a `VITE_` variable, in Git, or in a screenshot or chat. If a key is ever
exposed, delete it in AI Studio and create a new one. With Gemini you do not need `MODEL_URL`, `TOKENIZER_URL`
or `HF_TOKEN`, and training is optional. Every visitor spends your Gemini quota, so keep `RATE_LIMIT_PER_MINUTE`
low and set spending limits if billing is enabled. `repetition_penalty` is ignored by Gemini.

## 13. Start the frontend

In a second PowerShell window:

```powershell
cd frontend
Copy-Item .env.example .env       # VITE_API_BASE_URL=http://localhost:8000
npm install
npm run dev
```

Open http://localhost:5173. Features: streaming replies, typing indicator, stop button, copy and regenerate,
multiple conversations (new, rename by double-click, delete, search, clear), settings (temperature, max output
tokens, top-k, model info), character counter, Enter to send / Shift+Enter for newline, responsive layout.
Conversations are saved in the browser's localStorage. That is per-device storage, **not** secure user accounts.

## 14. Local testing

```powershell
python -m pytest tests -q          # tokenizer, model, masking, training, checkpoints, generation, API
cd frontend; npm run build         # production build check
```

## 15. Upload to GitHub

```powershell
git init
git add .
git status          # confirm no .pt / .bin / .env files are listed
git commit -m "PavanGPT"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/PavanGPT.git
git push -u origin main
```

`.gitignore` already excludes weights, processed data, `.env`, `node_modules` and `dist`.

---

## 16. Deployment overview

```
Browser --> Vercel (React static site) --HTTPS--> Hugging Face Space (FastAPI + PyTorch, Docker)
                                                     ^ downloads best.pt + tokenizer.json at startup
                                                       from a private Hugging Face model repo
```

### Free-tier realities (check the providers' current pricing pages; limits change)

* **Hugging Face Spaces, free CPU:** community Space READMEs consistently report 2 vCPU, 16 GB RAM, about 50 GB
  of **non-persistent** disk, CPU only, and sleeping after about 48 hours without traffic. A sleeping Space needs a
  cold start (typically 30-60 s or more) on the next visit; the UI shows "Connecting" and retries automatically.
  Files written at runtime (including downloaded weights) vanish on restart, which is why weights are fetched at startup.
* **No GPU on the free tier.** GPU Spaces are paid. A few-million-parameter model runs fine on CPU; a model of
  hundreds of millions of parameters would be slow to serve and impossible to train on a laptop.
* **One generation at a time.** The server serialises model calls; extra users wait (up to `QUEUE_TIMEOUT_SECONDS`)
  and then get a "busy" message. Free hosting suits demos and portfolios, not heavy traffic.
* **Vercel Hobby** serves the static frontend for free; its terms limit it to non-commercial use.
* If your model outgrows the free tier, options are a paid CPU/GPU Space, a small VPS, or Render/Railway/Fly.io
  (all can run this Dockerfile), or quantising/shrinking the model.

## 17. Deploy the backend (Hugging Face Spaces)

**A. Put your weights in a private model repo.**
1. Create a free account at huggingface.co. Create a **private Model** repo, e.g. `YOUR-USER/pavangpt-weights`.
2. Upload `ai_model/checkpoints/best.pt` and `ai_model/checkpoints/tokenizer.json` (web "Add file > Upload files",
   or the CLI: `pip install huggingface_hub`, `huggingface-cli login`, then
   `huggingface-cli upload YOUR-USER/pavangpt-weights ai_model/checkpoints/best.pt best.pt`; newer versions name
   the command `hf`).
3. Create an access token (Settings > Access Tokens) with **read** permission for the server, and a token with
   **write** permission for pushing the Space.

**B. Create the Space.** New Space > SDK **Docker** > Blank > CPU basic (free). Name it e.g. `pavangpt-api`.

**C. Export and push a clean Space folder** (code only, no weights, no datasets):

```powershell
python scripts/export_space.py --out ..\pavangpt-space
cd ..\pavangpt-space
git init
git add .
git commit -m "PavanGPT API"
git branch -M main
git remote add space https://huggingface.co/spaces/YOUR-USER/pavangpt-api
git push space main
```

When asked for credentials, the username is your Hugging Face username and the password is the **write** token.

**D. Configure the Space** (Space > Settings > Variables and secrets):

| Name | Type | Value |
|---|---|---|
| `MODEL_URL` | variable | `https://huggingface.co/YOUR-USER/pavangpt-weights/resolve/main/best.pt` |
| `TOKENIZER_URL` | variable | `https://huggingface.co/YOUR-USER/pavangpt-weights/resolve/main/tokenizer.json` |
| `HF_TOKEN` | **secret** | the read token (needed because the repo is private) |
| `ALLOWED_ORIGINS` | variable | your Vercel URL, set after step 18 (e.g. `https://pavangpt.vercel.app`) |
| `TRUST_PROXY` | variable | `true` |

The build takes a few minutes. Your backend URL is `https://YOUR-USER-pavangpt-api.hf.space`; check
`/api/health` - you want `{"status":"ok","model_loaded":true}`. Watch the Space **Logs** tab if not.

## 18. Deploy the frontend (Vercel) and connect the public URL

1. Push the project to GitHub (step 15).
2. vercel.com > Add New > Project > import the repo.
3. Set **Root Directory** to `frontend`. Framework preset: Vite (build `npm run build`, output `dist`).
4. Add environment variable `VITE_API_BASE_URL` = `https://YOUR-USER-pavangpt-api.hf.space` (no trailing slash).
   Vite bakes this into the build, so **redeploy** after changing it.
5. Deploy. You get `https://YOUR-PROJECT.vercel.app`: this is the public link.
6. Go back to the Space and set `ALLOWED_ORIGINS` to exactly that URL (https, no trailing slash). Several origins
   can be comma-separated (add your custom domain if you have one). Restart the Space.
7. Open the Vercel URL and send a message. The first visit after idle may show "Connecting" for up to a minute.

Vercel preview deployments get different URLs; add them to `ALLOWED_ORIGINS` if you want to test those.

## 19. Security and reliability features

Input length limit, request validation (Pydantic), server-side cap on generated tokens, generation time limit,
per-IP rate limiting (`RATE_LIMIT_PER_MINUTE`, answers 429 with `Retry-After`), CORS restricted to your origins,
no static file serving (checkpoints cannot be downloaded), no filesystem paths or stack traces in responses,
graceful handling of missing or corrupt weights, no user-provided code executed, no secrets in code (environment
variables only), safe checkpoint loading. Limits you should know about: sessions and rate-limit counters are in
memory (reset on restart; with several server processes each would count separately), and there are no user accounts.

## 20. Troubleshooting

| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `No .txt files found` | put training files in `ai_model/datasets/raw/` |
| `Dataset split has only N tokens; need at least block_size + 2` | add more text or lower `block_size` |
| `Prepared data not found` | run `python scripts/prepare_data.py` first |
| `Checkpoint architecture differs ... cannot resume` | you changed model size after training; start fresh (delete `last.pt`) |
| CUDA out of memory | lower `batch_size`, raise `grad_accum_steps`, or shrink the model |
| Replies are blank or gibberish | too little data or training; check validation loss and train longer. Make sure the data uses the chat format |
| Replies repeat | raise `repetition_penalty` / temperature, lower top-k |
| API says "No trained PavanGPT weights found" | train locally, or set `MODEL_URL` and `TOKENIZER_URL` |
| Browser console: CORS error | `ALLOWED_ORIGINS` must match the frontend origin exactly (scheme, host, no trailing slash) |
| UI stuck on "Connecting" | wrong `VITE_API_BASE_URL` (rebuild after changing), or the Space is waking up |
| 429 Too many requests | raise `RATE_LIMIT_PER_MINUTE` |
| 503 "model is busy" | another request is generating; retry, or run more CPU |
| Space build fails on pip | check the Space Logs; `backend/requirements.txt` pulls the CPU PyTorch wheel |
| Weights download fails at startup | check the URL, that `HF_TOKEN` is a secret with read access, and the Space Logs |

## 21. Honest status of this deliverable

| Area | Status |
|---|---|
| Tokenizer, model, training, checkpoints, resume, evaluation, generation, FastAPI backend, React UI, Gemini provider | **Implemented** |
| Python test suite (`pytest tests`), real training of a tiny model, script runs, API behaviour incl. rate limit, CORS, missing weights, session isolation | **Executed** during development; all passing |
| Production frontend build; UI driven in headless Chromium against the live backend (streaming, regenerate, rename, search, persistence, settings, delete, mobile layout) | **Executed** |
| Startup weight download via `MODEL_URL` (tested against a local file server) | **Executed** |
| Gemini provider against a **mocked** Gemini API (request format, streaming, error handling, key never leaked) | **Executed** |
| Calls to the real Gemini API with a real key | **NOT executed** (no key was used in testing) |
| `Dockerfile` build, Hugging Face Space deployment, Vercel deployment, private-repo `HF_TOKEN` download, CUDA training, Windows PowerShell commands | **Written but NOT executed** (no Docker, accounts or GPU in the build environment) |
| Your own dataset, a real training run, and trained weights | **Still needed from you** |
