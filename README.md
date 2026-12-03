# GPT-2 124M SFT — Inference Backend

<p>
  <img src="https://img.shields.io/badge/Python-3.12-18181b?style=flat-square" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-ASGI-18181b?style=flat-square" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Runtime-Pure_NumPy-18181b?style=flat-square" alt="Pure NumPy Runtime" />
  <img src="https://img.shields.io/badge/Deploy-Vercel_%7C_Docker-18181b?style=flat-square" alt="Deploy on Vercel or Docker" />
</p>

Public, keyless FastAPI inference API with Server-Sent Events (SSE) streaming for a custom-trained **GPT-2 124M** model (pretrained on 3B tokens + supervised fine-tuned on chat dialogue). Powered by a **pure-NumPy forward pass with KV caching** that loads PyTorch `.pt` weights directly without requiring `torch` at runtime.

> **Companion Repositories & Artifacts**
> - **Frontend UI:** [`OneDev-Harsh/gpt2-124M-3.5BT-frontend`](https://github.com/OneDev-Harsh/gpt2-124M-3.5BT-frontend)
> - **Model Weights:** [`Harsh-Kumar-Shaw/gpt2-124M-3.5BT`](https://huggingface.co/Harsh-Kumar-Shaw/gpt2-124M-3.5BT) on Hugging Face Hub

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Repository Layout](#repository-layout)
- [Why Pure NumPy Instead of PyTorch](#why-pure-numpy-instead-of-pytorch)
- [Startup & Safe Checkpoint Loading](#startup--safe-checkpoint-loading)
- [GPT-2 124M Model & KV-Cache Execution](#gpt-2-124m-model--kv-cache-execution)
- [Tokenization & Context-Budget Packing](#tokenization--context-budget-packing)
- [Sampling Pipeline & Stopping Rules](#sampling-pipeline--stopping-rules)
- [SSE Streaming & Boundary Holdback](#sse-streaming--boundary-holdback)
- [Concurrency & Rate Limiting](#concurrency--rate-limiting)
- [API Reference](#api-reference)
- [Environment Variables](#environment-variables)
- [Local Development, Vercel & Docker](#local-development-vercel--docker)

---

## Architecture Overview

```mermaid
flowchart TD
    Req["HTTP Request (/, /health, /chat, /chat/stream, /generate)"] --> CORS["CORSMiddleware (* / GET, POST, OPTIONS)"]
    CORS --> Route{Route}
    Route -->|"GET / or /health"| Meta["Return metadata or health JSON"]
    Route -->|"POST /chat, /chat/stream, /generate"| Valid["Pydantic validation (422 on invalid)"]
    Valid --> RL["check_rate_limit() — 60s sliding window per IP (429 on limit)"]
    RL --> Ready["_require_model() — checks model & tokenizer loaded (503 if warming)"]
    Ready --> Tok["tiktoken gpt2 encode_ordinary() + budget trim"]
    Tok --> Lock["Acquire infer_lock (1 active inference per worker)"]
    Lock --> Prefill["GPT.forward_step(prompt_tokens, start_pos=0)"]
    Prefill --> Sample["_sample_next_token() -> stop on <|endoftext|> or ### User:"]
    Sample -->|"next token"| Decode["GPT.forward_step([tok_id], start_pos=cur_pos, kv_cache)"]
    Decode --> Sample
    Sample -->|"stream / complete"| Resp["JSON response or text/event-stream SSE frames"]
```

---

## Repository Layout

| File | Role |
| --- | --- |
| [`api.py`](./api.py) | FastAPI app, safe `.pt` zip loader (`load_pt_checkpoint`), NumPy `GPT` model, sampler, sliding-window rate limiter, and route handlers. |
| [`app.py`](./app.py) | Vercel / ASGI entrypoint. Sets `/tmp` cache paths (`HF_HOME`, `TIKTOKEN_CACHE_DIR`) and `OPENBLAS_NUM_THREADS` before importing `api.app` (`__all__ = ["app"]`). |
| [`requirements.txt`](./requirements.txt) | Minimal runtime dependencies: `numpy`, `fastapi`, `huggingface-hub`, `pydantic`, `tiktoken`. |
| [`vercel.json`](./vercel.json) | Pins `"framework": "fastapi"` for Vercel zero-config Python + Fluid Compute deployment. |
| [`.vercelignore`](./.vercelignore) | Excludes `__pycache__/`, `*.pyc`, and `Dockerfile` from Vercel CLI uploads. |
| [`Dockerfile`](./Dockerfile) | Container build on `python:3.11-slim` exposing port `8080` with `uvicorn api:app`. |
| [`README.md`](./README.md) | Technical reference and deployment guide. |

---

## Why Pure NumPy Instead of PyTorch

Deploying CPU-only `torch` alongside transitive dependencies like `sympy` (~69 MB) and `networkx` (~15 MB) yields an unpacked bundle of **~793 MB** on Linux—exceeding Vercel Hobby's **500 MB** Python function size cap (`LAMBDA_SIZE_EXCEEDED`).

Switching inference to pure **NumPy**:
- **~100 MB unpacked bundle:** `numpy`, `fastapi`, `huggingface-hub`, `pydantic`, and `tiktoken` fit with ~400 MB to spare under Vercel's 500 MB limit.
- **No weight conversion required:** Reads the exact `gpt2-124M-3.5BT.pt` PyTorch checkpoint directly from Hugging Face Hub.
- **Lower RAM & faster cold import:** Avoids loading `libtorch_cpu.so` (~360–450 MB) into memory.
- **Exact KV caching:** Replaces $O(T^2)$ full-sequence recomputation per step with $O(T)$ incremental single-token steps backed by OpenBLAS `float32` GEMMs (`< 1e-5` max logit difference vs. PyTorch).

---

## Startup & Safe Checkpoint Loading

During FastAPI's `lifespan` startup hook (`api.py`):

1. **Checkpoint resolution:**
   - Uses `MODEL_PATH` if set to a local `.pt` file.
   - Otherwise downloads `HF_FILENAME` from `HF_REPO_ID` via `huggingface_hub.hf_hub_download(...)`.
   - When imported through `app.py`, `HF_HOME` defaults to `/tmp/huggingface` so downloads succeed on Vercel's read-only root filesystem (writable `/tmp` provides 500 MB; the checkpoint is ~326 MB).

2. **Safe ZIP & Pickle reader (`load_pt_checkpoint`):**
   PyTorch `.pt` files are ZIP archives containing a pickled metadata file (`data.pkl` or `<prefix>/data.pkl`) plus raw binary tensor blobs (`data/<key>`).
   - Auto-detects whether entries are nested under an archive directory or stored flat at root.
   - Replaces arbitrary `pickle` execution with `_SafeUnpickler(pickle.Unpickler)` (equivalent to `torch.load(..., weights_only=True)`):
     - `find_class` **strictly allowlists** `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, and `torch.<StorageName>` keys defined in `_TORCH_DTYPE_MAP`.
     - Any unrecognized global raises `pickle.UnpicklingError`.
   - `_TORCH_DTYPE_MAP` supports: `HalfStorage` (`float16`), `FloatStorage` (`float32`), `DoubleStorage` (`float64`), `BFloat16Storage` (`uint16` raw), `LongStorage` (`int64`), `IntStorage` (`int32`), `ShortStorage` (`int16`), `CharStorage` (`int8`), `ByteStorage` (`uint8`), and `BoolStorage` (`bool`).

3. **Tensor materialization:**
   - Parses `GPTConfig(**raw["config"])` if present, falling back to `GPTConfig()` defaults.
   - Skips `lm_head.weight` when `transformer.wte.weight` exists because GPT-2 ties input embeddings and the output LM head.
   - Reads each `data/<key>` storage blob once into `storages[key]`, reconstructs strided views via `np.lib.stride_tricks.as_strided(arr[offset:], shape=size, strides=byte_strides)`, and copies into standalone NumPy arrays.
   - Converts `BFloat16Storage` tensors to `float32` via `(arr.astype(np.uint32) << 16).view(np.float32)`.
   - Releases `storages` immediately before returning.

4. **Tokenizer & shutdown:**
   - Loads `tiktoken.get_encoding("gpt2")` (`app.py` sets `TIKTOKEN_CACHE_DIR=/tmp/tiktoken` for the ~1.6 MB BPE table).
   - Clears `state` on shutdown (`state.clear()`).

---

## GPT-2 124M Model & KV-Cache Execution

### `GPTConfig` Dimensions

| Field | Default | Meaning |
| --- | --- | --- |
| `block_size` | `1024` | Maximum context window (`wpe` rows). |
| `vocab_size` | `50304` | Padded vocabulary size (50,257 GPT-2 BPE tokens + 47 padding rows). |
| `n_layer` | `12` | Transformer decoder blocks (`transformer.h.0` .. `transformer.h.11`). |
| `n_head` | `12` | Attention heads per block (`head_dim = 64`). |
| `n_embd` | `768` | Hidden / residual dimension. |

### Memory & Compute Optimizations (`GPT.__init__`)

- **Incremental freeing:** Pops each tensor out of `state_dict` during initialization, then calls `state_dict.clear()` and `gc.collect()`.
- **Half-precision embeddings:** Keeps `self.wte_f16` in contiguous `float16` (`(50304, 768)`, ~77 MB) and casts only the indexed active rows to `float32` during lookup.
- **Pre-transposed BLAS weights:** Converts `lm_head`, `c_attn`, `c_proj`, `c_fc`, and `mlp.c_proj` weights to `float32`, transposes them `(in_features, out_features)`, and stores them C-contiguous (`np.ascontiguousarray`) so matmuls hit fast `h @ W_t + b` BLAS `SGEMM`.

### Layer Equations (`GPT.forward_step`)

1. **Embeddings:** $x = \text{wte}[\text{idx}] + \text{wpe}[\text{start\_pos} : \text{start\_pos} + T]$
2. **Pre-norm LayerNorm (`_layer_norm`):**
   $$\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot w + b, \quad \epsilon = 10^{-5}$$
   Uses population variance (`ddof=0`) matching `torch.nn.LayerNorm`.
3. **Causal Multi-Head Attention + KV Cache:**
   - Projects normalized hidden states via `c_attn` to `(T, 2304)`, splits `q, k, v`, and reshapes to `(12, T, 64)`.
   - Appends `(k, v)` onto `kv_cache[i]` along `axis=1` during decode steps (`kv_cache is not None`).
   - Computes scaled scores `(q @ k^T) * (1 / sqrt(64))`.
   - Applies an upper-triangular `-inf` mask (`np.triu(..., k=total_len - seq_len + 1)`) only on prefill (`seq_len > 1`); single-token decode steps attend to all cached past keys with zero mask allocation.
   - Applies max-subtracted `_softmax` and `att @ v`, then projects back via `c_proj`.
4. **MLP (`_gelu_tanh`):**
   $$\text{GELU}(x) = 0.5\,x\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$
5. **Final Head:** Normalizes and projects **only** the last sequence slice `x[-1:]` through `lm_head_w_t`, returning `(50304,)` logits and `next_cache`.

---

## Tokenization & Context-Budget Packing

All text is encoded with `enc.encode_ordinary(...)` (`tiktoken` `"gpt2"`) so literal control strings inside user prompts cannot inject special tokens like `<|endoftext|>`.

### Chat SFT Format (`build_chat_tokens`)

Historical turns are formatted sequentially:

```text
### User:
{turn.user.strip()}

### Assistant:
{turn.assistant.strip()}<|endoftext|>

```

Appended by the current turn prompt:

```text
### User:
{message.strip()}

### Assistant:

```

**Context packing behavior:**
1. Reserves output room with:
   ```python
   max_prompt_budget = max(64, block_size - min(max_new_tokens, block_size // 2))
   ```
   (`864` tokens at default `max_new_tokens=160`; `724` tokens at `max_new_tokens=300`).
2. Truncates the current `message` to `max(16, max_prompt_budget - len(user_prefix) - len(assist_prefix))`.
3. Iterates over `history` from **newest to oldest** (`reversed(history)`), keeping whole turns while `used + len(turn_toks) <= max_prompt_budget`, then restores chronological order.

### Raw Completion (`POST /generate`)

Tokenizes `req.prompt` without any chat wrapper and keeps at most the trailing `block_size - 16` (`1008`) tokens:

```python
prompt_tokens = enc.encode_ordinary(req.prompt)[-(model.config.block_size - 16):]
```

---

## Sampling Pipeline & Stopping Rules

### Token Sampling (`_sample_next_token`)

Executed in strict order on the `(50304,)` logits vector:

1. **Pad masking:** `logits[50257:] = -np.inf` zeros probability on the 47 padded vocab slots.
2. **Repetition penalty** (`repetition_penalty != 1.0`): for each unique token ID `tid` in `generated_ids[-64:]`, divides positive logits by `repetition_penalty` and multiplies negative logits by `repetition_penalty`.
3. **Greedy shortcut** (`temperature == 0.0`): returns `int(np.argmax(logits))`.
4. **Temperature scaling:** `logits = logits / temperature`.
5. **Top-K filtering** (`top_k > 0`): computes the `k`-th largest logit via `np.partition(logits, -k)[-k]` (`k = min(top_k, vocab_size)`) and masks strictly smaller logits to `-np.inf`.
6. **Top-P (nucleus) filtering** (`0.0 < top_p < 1.0`): sorts descending (`kind="mergesort"`), builds cumulative softmax probabilities, masks `cum_probs > top_p`, shifts the mask right by `1`, and forces `remove[0] = False` so at least the highest-scoring token survives.
7. **Categorical draw:** computes `_softmax` in `float64`, explicitly renormalizes `probs /= probs.sum()` to eliminate `float32` sum drift, and samples with `np.random.default_rng().choice(...)`.

### Stopping Criteria (`_iter_generated_tokens`, `sample_tokens`)

- **Context / output cap:** `allowed_new = max(0, min(max_new_tokens, block_size - len(prompt_tokens)))`.
- **End-of-text:** breaks immediately when `tok_id == 50256` (`<|endoftext|>`) without appending it.
- **Stop marker (`STOP_MARKER = "### User:"`):** enabled on `/chat` and `/chat/stream`, disabled on `/generate`. In non-streaming `sample_tokens`, checks `STOP_MARKER in enc.decode(generated_ids)` every 4 generated tokens, slices before `STOP_MARKER`, and calls `.strip()` (both `/chat` and `/generate` `.strip()` their final output text).

---

## SSE Streaming & Boundary Holdback

`stream_chat_events` (`POST /chat/stream`) prevents two classic BPE streaming glitches:

1. **Split multi-byte UTF-8 characters:** Uses `codecs.getincrementaldecoder("utf-8")(errors="replace")` so partial byte sequences across consecutive BPE tokens wait until a full UTF-8 character is formed before emitting, flushing any tail on stream end via `decoder.decode(b"", final=True)`.
2. **Partial stop-marker leakage (`_holdback_len`):**
   - If the model begins generating `"### User:"` token-by-token (`"###"`, `" User"`, `":"`), emitting chunks eagerly would show `"###"` in the UI.
   - `_holdback_len(pending)` inspects trailing suffixes of length `min(len(pending), 8)` down to `1`; any suffix matching a prefix of `"### User:"` stays buffered in `pending` until the next token confirms or clears it.
   - Once `"### User:"` completes, everything before it is emitted, `pending` is cleared, and generation stops cleanly.
   - Terminates with `data: {"done": true, "tokens_generated": <int>}`.

---

## Concurrency & Rate Limiting

- **Serialized inference (`infer_lock`):** A `threading.Lock()` ensures only one generation pass runs per worker process at a time, preventing CPU thread contention and memory spikes. If an SSE client disconnects mid-stream, Python generator teardown closes `_iter_generated_tokens` and releases `infer_lock`.
- **Sliding-window IP rate limiter (`check_rate_limit`):**
  - Protected by `rate_lock` (`threading.Lock()`).
  - Extracts the first IP from `x-forwarded-for`, falling back to `request.client.host`, then `"unknown"`.
  - Tracks `time.monotonic()` timestamps per IP in `ip_hits: dict[str, deque[float]]` and prunes entries older than `60.0` seconds.
  - Rejects requests at `>= RATE_LIMIT_PER_MIN` (default `15`) with HTTP `429`.
  - Enforced on `/chat`, `/chat/stream`, and `/generate` (`/` and `/health` are unthrottled). State is in-memory per process/serverless instance.

---

## API Reference

### Endpoints Summary

| Method | Path | Rate Limited | Description |
| --- | --- | --- | --- |
| `GET` | `/` | No | Returns model description, auth flag, and route map. |
| `GET` | `/health` | No | Returns `status`, `device`, and `model_loaded` boolean. |
| `POST` | `/chat` | Yes | Synchronous multi-turn SFT chat completion. |
| `POST` | `/chat/stream` | Yes | SSE streaming multi-turn SFT chat completion (`text/event-stream`). |
| `POST` | `/generate` | Yes | Raw next-token text completion without chat formatting. |
| `GET` | `/docs` | No | FastAPI built-in Swagger UI. |

### `GET /` & `GET /health`

```json
// GET /
{
  "model": "GPT-2 124M (Custom Pretrained + SFT)",
  "auth_required": false,
  "endpoints": {
    "chat": "POST /chat",
    "chat_stream": "POST /chat/stream",
    "generate": "POST /generate",
    "docs": "GET /docs"
  }
}

// GET /health
{
  "status": "ok",
  "device": "cpu",
  "model_loaded": true
}
```

### `POST /chat` & `POST /chat/stream` (`ChatRequest`)

| Field | Type | Default | Constraints | Notes |
| --- | --- | --- | --- | --- |
| `message` | `string` | *required* | `1..2000` chars | Current user turn. |
| `history` | `ChatTurn[]` | `[]` | max `10` turns | Each item: `{"user": str (1..2000), "assistant": str (1..2000)}`. |
| `max_new_tokens` | `integer` | `160` | `1..300` | Maximum tokens to generate. |
| `temperature` | `float` | `0.65` | `0.0..2.0` | `0.0` enables greedy decoding. |
| `top_k` | `integer` | `40` | `0..200` | `0` disables top-K filtering. |
| `top_p` | `float` | `0.90` | `> 0.0` to `1.0` | Strictly greater than `0.0`. |
| `repetition_penalty` | `float` | `1.15` | `1.0..2.0` | Applied over unique tokens in `generated_ids[-64:]`. |

- **`POST /chat` response:** `{"reply": "...", "tokens_generated": 42}`
- **`POST /chat/stream` headers:** `Cache-Control: no-cache`, `Connection: keep-alive`, `X-Accel-Buffering: no`
- **`POST /chat/stream` SSE events:**
  ```text
  data: {"token": "Hello"}

  data: {"done": true, "tokens_generated": 1}
  ```

### `POST /generate` (`GenerateRequest`)

| Field | Type | Default | Constraints | Notes |
| --- | --- | --- | --- | --- |
| `prompt` | `string` | *required* | `1..2000` chars | Truncated to trailing `block_size - 16` (`1008`) tokens. |
| `max_new_tokens` | `integer` | `120` | `1..300` | Maximum tokens to generate. |
| `temperature` | `float` | `0.7` | `0.0..2.0` | `0.0` enables greedy decoding. |
| `top_k` | `integer` | `40` | `0..200` | `0` disables top-K filtering. |
| `top_p` | `float` | `0.90` | `> 0.0` to `1.0` | Strictly greater than `0.0`. |
| `repetition_penalty` | `float` | `1.1` | `1.0..2.0` | Applied over unique tokens in `generated_ids[-64:]`. |

- **`POST /generate` response:** `{"completion": "...", "tokens_generated": 20}`

### Error Codes

| Status | Meaning |
| --- | --- |
| `422` | Request body failed Pydantic validation (empty string, `top_p <= 0`, `history > 10`, etc.). |
| `429` | Per-IP sliding-window rate limit exceeded (`RATE_LIMIT_PER_MIN` requests/minute). |
| `503` | Startup `lifespan` has not finished loading the checkpoint or tokenizer (`"Model is still loading"`). |

<details>
<summary><strong>Examples: curl &amp; JavaScript Streaming Fetch</strong></summary>

```bash
# Synchronous chat
curl -X POST https://your-backend.vercel.app/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain self-attention briefly.", "history": []}'

# SSE streaming chat
curl -N -X POST https://your-backend.vercel.app/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain self-attention briefly.", "history": []}'

# Raw text completion
curl -X POST https://your-backend.vercel.app/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "In the winter of 1998,", "max_new_tokens": 60}'
```

```js
const res = await fetch("https://your-backend.vercel.app/chat/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
  body: JSON.stringify({ message: "Hello!", history: [] }),
});
const reader = res.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { value, done } = await reader.read();
  if (done) break;
  console.log(decoder.decode(value, { stream: true }));
}
```

</details>

---

## Environment Variables

| Variable | Default | Read In | Purpose |
| --- | --- | --- | --- |
| `MODEL_PATH` | `""` | `api.py` | Local path to `.pt` weights; bypasses `hf_hub_download` when set. |
| `HF_REPO_ID` | `"Harsh-Kumar-Shaw/gpt2-124M-3.5BT"` | `api.py` | Hugging Face Hub repository ID. |
| `HF_FILENAME` | `"gpt2-124M-3.5BT.pt"` | `api.py` | Weight filename in the Hugging Face repo. |
| `RATE_LIMIT_PER_MIN` | `"15"` | `api.py` | Per-IP 60-second request cap for inference routes. |
| `HF_HOME` | `"/tmp/huggingface"` | `app.py`, `Dockerfile` | Hugging Face cache location. |
| `TIKTOKEN_CACHE_DIR` | `"/tmp/tiktoken"` | `app.py` | `tiktoken` vocabulary cache directory. |
| `OPENBLAS_NUM_THREADS` | `TORCH_NUM_THREADS` or `"2"` | `app.py` | Thread cap for NumPy/OpenBLAS (`set` before `import numpy`). |
| `TORCH_NUM_THREADS` | `"2"` | `app.py` | Legacy fallback read by `app.py` for `OPENBLAS_NUM_THREADS`. |
| `PORT` | `"8080"` | `Dockerfile` | HTTP listen port inside the Docker container. |

---

## Local Development, Vercel & Docker

### Local Development

```bash
git clone https://github.com/OneDev-Harsh/gpt2-124M-3.5BT-backend.git
cd gpt2-124M-3.5BT-backend

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt uvicorn
uvicorn app:app --host 0.0.0.0 --port 8080
```

Launch with `app:app` so `OPENBLAS_NUM_THREADS`, `HF_HOME`, and `TIKTOKEN_CACHE_DIR` are initialized before `api.py` imports `numpy`. Set `MODEL_PATH=/path/to/gpt2-124M-3.5BT.pt` to skip downloading weights on startup.

### Deploying to Vercel

1. Import `OneDev-Harsh/gpt2-124M-3.5BT-backend` in Vercel (or set **Root Directory** to `backend` if deploying from a combined repo).
2. [`vercel.json`](./vercel.json) pins `"framework": "fastapi"`, building [`app.py`](./app.py) + [`requirements.txt`](./requirements.txt) (~100 MB unpacked, well under Hobby's 500 MB function limit).
3. Vercel Hobby Fluid Compute constraints to keep in mind:
   - **Memory / CPU:** 2 GB RAM / 1 vCPU (~560 MB steady-state RAM for weights + runtime).
   - **Ephemeral `/tmp`:** 500 MB writable scratch space (~328 MB used by `gpt2-124M-3.5BT.pt` + `gpt2.tiktoken`).
   - **Max duration:** 300 seconds.
   - **Cold starts:** First invocation on a fresh instance downloads the ~326 MB checkpoint from Hugging Face before serving.

### Docker Deployment

[`Dockerfile`](./Dockerfile) uses `python:3.11-slim` and starts `uvicorn api:app --host 0.0.0.0 --port ${PORT:-8080}`. Because `uvicorn` is intentionally omitted from `requirements.txt` to keep the Vercel bundle minimal, install `uvicorn` inside the container (e.g. `RUN pip install --no-cache-dir -r requirements.txt uvicorn`) when building for Cloud Run, Railway, Render, or Fly.io.
