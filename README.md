# GPT-2 124M SFT Inference Backend

Public, keyless FastAPI inference backend for a custom-trained **GPT-2 124M** language model (pretrained on 3.5B tokens + supervised fine-tuned on chat dialogue), implemented with a **pure-NumPy runtime** and **KV-cache decoding**.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Project Files](#project-files)
3. [Why Pure NumPy Instead of PyTorch](#why-pure-numpy-instead-of-pytorch)
4. [Startup & Checkpoint Loading (`load_pt_checkpoint`)](#startup--checkpoint-loading-load_pt_checkpoint)
5. [GPT-2 124M Forward Pass & KV Cache (`GPT`)](#gpt-2-124m-forward-pass--kv-cache-gpt)
6. [Tokenization & Prompt Construction](#tokenization--prompt-construction)
7. [Sampling Pipeline & Stopping Rules](#sampling-pipeline--stopping-rules)
8. [SSE Streaming & Multi-Byte / Stop-Marker Holdback](#sse-streaming--multi-byte--stop-marker-holdback)
9. [Concurrency & Rate Limiting](#concurrency--rate-limiting)
10. [API Reference](#api-reference)
11. [Environment Variables](#environment-variables)
12. [Running Locally, Docker, and Vercel](#running-locally-docker-and-vercel)

---

## Architecture Overview

```text
HTTP Request (/, /health, /chat, /chat/stream, /generate)
   │
   ├── CORSMiddleware (origins: *, methods: GET, POST, OPTIONS, headers: *)
   │
   ├── [/chat, /chat/stream, /generate]
   │      ├── Pydantic validation (ChatRequest / GenerateRequest -> 422 on error)
   │      ├── check_rate_limit()  [rate_lock, 60s sliding window -> 429 on limit]
   │      ├── _require_model()    [checks state["model"] & state["enc"] -> 503 if loading]
   │      ├── Tokenization        [tiktoken "gpt2" encode_ordinary + budget trim]
   │      └── _iter_generated_tokens() [infer_lock]
   │             ├── Prefill: GPT.forward_step(prompt_tokens, start_pos=0)
   │             ├── Sample:  _sample_next_token() -> check <|endoftext|>
   │             └── Decode:  GPT.forward_step([tok_id], start_pos=cur_pos, kv_cache=...)
   │
   └── Lifespan Startup / Shutdown
          ├── Resolve checkpoint: MODEL_PATH or hf_hub_download(HF_REPO_ID, HF_FILENAME)
          ├── load_pt_checkpoint() -> safe ZIP + whitelisted pickle unpickler
          ├── GPT(config, state_dict) -> transpose/cast weights + gc.collect()
          └── tiktoken.get_encoding("gpt2")
```

---

## Project Files

| File | Purpose |
| --- | --- |
| [`api.py`](./api.py) | Complete FastAPI application, PyTorch `.pt` archive loader, NumPy GPT-2 model, sampler, rate limiter, and endpoint handlers. |
| [`app.py`](./app.py) | Vercel / ASGI entrypoint. Sets `HF_HOME`, `TIKTOKEN_CACHE_DIR`, and `OPENBLAS_NUM_THREADS` before importing `app` from `api` (`__all__ = ["app"]`). |
| [`requirements.txt`](./requirements.txt) | Runtime dependencies (`numpy`, `fastapi`, `huggingface-hub`, `pydantic`, `tiktoken`). |
| [`vercel.json`](./vercel.json) | Declares `"framework": "fastapi"` so Vercel builds `app.py` with the Python runtime and Fluid Compute defaults. |
| [`.vercelignore`](./.vercelignore) | Excludes `__pycache__/`, `*.pyc`, and `Dockerfile` from Vercel uploads. |
| [`Dockerfile`](./Dockerfile) | Container image definition (`python:3.11-slim`, port `8080`, `uvicorn api:app`). |

---

## Why Pure NumPy Instead of PyTorch

CPU-only `torch` pulls in ~521 MB of shared libraries plus transitive dependencies like `sympy` (~69 MB) and `networkx` (~15 MB), producing a **~793 MB** unpacked bundle on Linux—which exceeds Vercel Hobby's **500 MB** Python function size ceiling (`LAMBDA_SIZE_EXCEEDED`).

Replacing `torch` with `numpy`:
- Shrinks dependencies (`numpy`, `fastapi`, `huggingface-hub`, `pydantic`, `tiktoken`) to **~100 MB** unpacked.
- Reads the exact same `.pt` checkpoint directly from Hugging Face without converting or re-uploading weights.
- Eliminates `libtorch_cpu.so` startup overhead and lowers steady-state memory usage.
- Implements exact **KV caching**, turning autoregressive decoding from $O(T^2)$ full-prompt recomputation per token into $O(T)$ single-token steps backed by OpenBLAS `float32` GEMMs.

---

## Startup & Checkpoint Loading (`load_pt_checkpoint`)

When FastAPI enters its `lifespan` context manager (`api.py`):

1. **Checkpoint resolution:**
   - If `MODEL_PATH` is non-empty, loads directly from that local file path.
   - Otherwise calls `huggingface_hub.hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)`.
   - When started via `app.py`, `HF_HOME` defaults to `/tmp/huggingface` so downloads succeed on Vercel's read-only root filesystem (writable `/tmp` has a 500 MB cap; the `gpt2-124M-3.5BT.pt` checkpoint is ~326 MB).

2. **Safe ZIP & Pickle inspection (`load_pt_checkpoint`):**
   PyTorch `.pt` files are standard ZIP archives containing a pickled metadata descriptor (`data.pkl` or `<prefix>/data.pkl`) and raw binary storage files (`data/<key>`).
   - `load_pt_checkpoint` inspects the archive prefix (`f"{names[0].split('/', 1)[0]}/"` if nested, or `""` if flat) and reads `data.pkl`.
   - Instead of `pickle.loads`, it uses `_SafeUnpickler(pickle.Unpickler)`—providing the same safety guarantee as `torch.load(..., weights_only=True)`:
     - `find_class` **only** allows:
       - `collections.OrderedDict`
       - `torch._utils._rebuild_tensor_v2`
       - `torch.<StorageName>` keys present in `_TORCH_DTYPE_MAP`
     - Any other global class raises `pickle.UnpicklingError`.
   - Supported storage types in `_TORCH_DTYPE_MAP`:
     - `HalfStorage` (`float16`), `FloatStorage` (`float32`), `DoubleStorage` (`float64`), `BFloat16Storage` (`uint16` raw), `LongStorage` (`int64`), `IntStorage` (`int32`), `ShortStorage` (`int16`), `CharStorage` (`int8`), `ByteStorage` (`uint8`), `BoolStorage` (`bool`).
   - `persistent_load` maps each `('storage', storage_name, key, location, numel)` tuple to a `_StorageSpec`.

3. **Tensor materialization:**
   - Extracts `GPTConfig(**raw["config"])` if present, otherwise uses `GPTConfig()` defaults.
   - Skips `lm_head.weight` if `transformer.wte.weight` is present because GPT-2 ties input token embeddings and the output LM head (`wte == lm_head`).
   - Reads each `data/<key>` storage blob once into `storages[key]` via `np.frombuffer`, reconstructs strided views with `np.lib.stride_tricks.as_strided(arr[offset:], shape=size, strides=tuple(s * itemsize for s in stride))`, and copies into an independent array.
   - `BFloat16Storage` tensors are decoded to `float32` via bit-shift: `(arr.astype(np.uint32) << 16).view(np.float32)`.
   - Clears `storages` immediately after extracting all tensors.

4. **Tokenizer load:**
   - Loads `tiktoken.get_encoding("gpt2")`. `app.py` sets `TIKTOKEN_CACHE_DIR=/tmp/tiktoken` so the ~1.6 MB BPE vocabulary file caches inside `/tmp`.

5. **Shutdown:**
   - `state.clear()` runs when `lifespan` exits.

---

## GPT-2 124M Forward Pass & KV Cache (`GPT`)

### `GPTConfig` Defaults

| Parameter | Default | Description |
| --- | --- | --- |
| `block_size` | `1024` | Maximum sequence / context length (`wpe` rows). |
| `vocab_size` | `50304` | Padded vocabulary size (50,257 GPT-2 tokens + 47 padded slots for tensor-core alignment). |
| `n_layer` | `12` | Transformer decoder blocks (`transformer.h.0` .. `transformer.h.11`). |
| `n_head` | `12` | Attention heads per block (`head_dim = 768 // 12 = 64`). |
| `n_embd` | `768` | Residual stream / embedding dimension. |

### Weight Preparation & Memory Layout (`GPT.__init__`)

- **Incremental popping:** Every tensor is `.pop()`ped out of `state_dict` during initialization, followed by `state_dict.clear()` and `gc.collect()` to minimize peak startup RAM.
- **Embedding vs. Head storage:**
  - `self.wte_f16`: kept as contiguous `float16` `(50304, 768)` (~77 MB); only the active prompt token rows are cast to `float32` during embedding lookup (`self.wte_f16[idx].astype(np.float32)`).
  - `self.lm_head_w_t`: stored as contiguous `float32` transposed `(768, 50304)` (~154 MB) for fast final-logit projection.
- **Pre-transposed linear weights:** `c_attn`, `c_proj`, `c_fc`, and `mlp.c_proj` weights are converted to `float32`, transposed `(in_features, out_features)`, and copied into C-contiguous buffers (`np.ascontiguousarray(...)`) so every matmul is a direct `h @ W_t + b` BLAS `SGEMM` call.

### Layer Operations

1. **Embeddings:**
   $$x = \text{wte}[\text{idx}] + \text{wpe}[\text{start\_pos} : \text{start\_pos} + T]$$
2. **Pre-Norm LayerNorm (`_layer_norm`):**
   $$\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot w + b, \quad \epsilon = 10^{-5}$$
   Uses population variance (`np.var(..., ddof=0)`), matching `torch.nn.LayerNorm`.
3. **Causal Multi-Head Self-Attention with KV Cache (`forward_step`):**
   - Projects `h` (`(T, 768)`) through `c_attn` to `(T, 2304)`, splits into `q, k, v`, and reshapes to `(12, T, 64)`.
   - If `kv_cache` is provided, concatenates `(prev_k, k)` and `(prev_v, v)` along the sequence axis (`axis=1`), yielding `(12, total_len, 64)`.
   - Computes scaled dot-product scores: `(q @ k^T) * (1 / sqrt(64))`.
   - When `seq_len > 1` (prefill), applies an upper-triangular causal mask (`np.triu(..., k=total_len - seq_len + 1)`) filling future positions with `-inf`. When `seq_len == 1` (incremental decoding), the single new token attends to all `0..cur_pos` cached keys, so no mask is allocated.
   - Numerically stable `_softmax(att, axis=-1)` subtracts row maxima before `exp`, then computes `(att @ v)`, transposes back to `(T, 768)`, and projects via `c_proj`.
4. **MLP (`_gelu_tanh`):**
   - Expands `768 -> 3072` (`c_fc`), applies PyTorch's `tanh`-approximated GELU:
     $$\text{GELU}(x) = 0.5 \, x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\, x^3\right)\right)\right)$$
   - Projects `3072 -> 768` (`mlp.c_proj`) and adds back to the residual stream.
5. **Final Head:**
   - Applies final `ln_f` **only** to the last token slice `x[-1:]` (`(1, 768)`), then projects `x_last @ lm_head_w_t` to produce `(50304,)` next-token logits alongside `next_cache`.

---

## Tokenization & Prompt Construction

All text is tokenized with `tiktoken.get_encoding("gpt2")` using `enc.encode_ordinary(...)`, which prevents user input containing literal strings like `<|endoftext|>` from being encoded as special control tokens.

### Chat Prompt Formatting (`build_chat_tokens`)

Each completed historical turn is encoded as:

```text
### User:
{turn.user.strip()}

### Assistant:
{turn.assistant.strip()}<|endoftext|>

```

Followed by the current turn prompt:

```text
### User:
{message.strip()}

### Assistant:

```

**Context-budget packing:**
1. Computes total prompt token budget:
   ```python
   max_prompt_budget = max(64, block_size - min(max_new_tokens, block_size // 2))
   ```
   For default `block_size = 1024` and `max_new_tokens = 160`, `max_prompt_budget = 864`. At the schema max (`max_new_tokens = 300`), `max_prompt_budget = 724`.
2. Encodes the current user `message` and truncates it to `max(16, max_prompt_budget - len(user_prefix) - len(assist_prefix))`.
3. Iterates over `history` from **newest to oldest** (`reversed(history)`), adding complete turns as long as `used + len(turn_toks) <= max_prompt_budget`, then reverses `kept_turns` back to chronological order.

### Raw Completion Formatting (`POST /generate`)

Tokenizes `req.prompt` directly with `enc.encode_ordinary(req.prompt)` without any template wrappers and keeps at most the trailing `block_size - 16` (`1008`) tokens:

```python
prompt_tokens = enc.encode_ordinary(req.prompt)[-(model.config.block_size - 16):]
```

---

## Sampling Pipeline & Stopping Rules

### Next-Token Selection (`_sample_next_token`)

Executed in this exact order on the `(50304,)` logit vector:

1. **Pad token masking:** `logits[50257:] = -np.inf` masks all 47 padded vocab entries above GPT-2's 50,257 BPE tokens.
2. **Repetition penalty** (when `repetition_penalty != 1.0` and `generated_ids` is non-empty):
   For each unique token ID `tid` in `generated_ids[-64:]`:
   - If `logits[tid] > 0`: `logits[tid] /= repetition_penalty`
   - Else: `logits[tid] *= repetition_penalty`
3. **Greedy decoding** (when `temperature == 0.0`): returns `int(np.argmax(logits))` immediately.
4. **Temperature scaling:** `logits = logits / temperature`.
5. **Top-K filtering** (when `top_k > 0`): finds the `k`-th largest value via `np.partition(logits, -k)[-k]` (`k = min(top_k, vocab_size)`) and masks all logits strictly below it to `-np.inf`.
6. **Top-P (nucleus) filtering** (when `0.0 < top_p < 1.0`):
   - Sorts logits descending with `np.argsort(-logits, kind="mergesort")`.
   - Computes cumulative softmax probabilities `cum_probs`.
   - Marks `cum_probs > top_p`, shifts the mask right by 1 position, and forces `remove[0] = False` so at least the highest-probability token is always kept.
   - Masks removed indices to `-np.inf`.
7. **Multinomial sample:** computes `_softmax(logits)` in `float64`, normalizes `probs /= probs.sum()` to avoid floating-point sum drift, and draws one token via `np.random.default_rng().choice(...)`.

### Stopping Rules (`_iter_generated_tokens`, `sample_tokens`)

- **Token budget:** `allowed_new = max(0, min(max_new_tokens, block_size - len(prompt_tokens)))`.
- **End-of-text token:** stops immediately if sampled `tok_id == enc._special_tokens["<|endoftext|>"]` (`50256`) without appending it to `generated_ids`.
- **Chat stop marker (`STOP_MARKER = "### User:"`):**
  - Enabled on `/chat` and `/chat/stream` (`stop_on_user_tag=True`), disabled on `/generate` (`stop_on_user_tag=False`).
  - In `sample_tokens`, checks `STOP_MARKER in enc.decode(generated_ids)` every 4 generated tokens, then splits on `STOP_MARKER` (keeping index `0`) and calls `.strip()`.
  - Note: `.strip()` also runs on `/generate` completions (`return text.strip(), len(generated_ids)`).

---

## SSE Streaming & Multi-Byte / Stop-Marker Holdback

`POST /chat/stream` uses `stream_chat_events` to solve two subtle streaming hazards:

1. **Split multi-byte UTF-8 characters across BPE tokens:**
   A single UTF-8 character (such as an emoji or curly quote) can span multiple GPT-2 BPE byte tokens. `codecs.getincrementaldecoder("utf-8")(errors="replace")` buffers incomplete byte sequences until a valid UTF-8 codepoint completes—preventing replacement characters (`\ufffd`) mid-stream. Any remaining bytes are flushed at end-of-stream via `decoder.decode(b"", final=True)`.

2. **Stop-marker boundary holdback (`_holdback_len`):**
   If the model begins emitting `"### User:"` across multiple tokens (e.g. `"###"`, `" User"`, `":"`), emitting `"###"` prematurely would leak stop markers to the client.
   - `_holdback_len(pending)` checks suffixes of `pending` from `min(len(pending), len(STOP_MARKER) - 1)` (`8`) down to `1`.
   - If `STOP_MARKER.startswith(pending[-size:])`, those trailing `size` characters are held back in `pending` until the next token confirms or falsifies the match.
   - If `STOP_MARKER` completes inside `pending`, the prefix before `STOP_MARKER` is emitted, `pending` is cleared, and generation terminates cleanly.
   - After generation ends, any remaining buffered `pending` text (not containing `STOP_MARKER`) is flushed, followed by the final event:
     ```text
     data: {"done": true, "tokens_generated": <int>}
     ```

---

## Concurrency & Rate Limiting

- **Inference serialization (`infer_lock`):**
  A `threading.Lock()` ensures only one forward/decoding pass runs at a time inside a worker process, preventing concurrent requests from contending on CPU cores or spiking memory. If a client aborts an SSE stream early, Python's generator cleanup closes `_iter_generated_tokens` and releases `infer_lock`.
- **Per-IP sliding window (`check_rate_limit`):**
  - Protected by `rate_lock` (`threading.Lock()`).
  - Determines client IP from the first comma-separated entry in `x-forwarded-for`, falling back to `request.client.host`, then `"unknown"`.
  - Stores monotonic timestamps (`time.monotonic()`) per IP in `ip_hits: dict[str, deque[float]]`.
  - Prunes entries older than `60.0` seconds on each hit; if `len(q) >= RATE_LIMIT_PER_MIN` (default `15`), raises HTTP `429`.
  - Applied to `POST /chat`, `POST /chat/stream`, and `POST /generate`. `GET /` and `GET /health` are not rate-limited.
  - Because `ip_hits` is stored in-process in memory, counts reset on process restarts and are isolated per serverless instance.

---

## API Reference

### `GET /`

Returns model info and available routes.

**Response (`200 OK`):**
```json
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
```

### `GET /health`

Reports runtime device and checkpoint readiness.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "device": "cpu",
  "model_loaded": true
}
```

### `POST /chat`

Runs synchronous SFT chat generation and returns the complete reply.

**Request Body (`ChatRequest`):**

| Field | Type | Default | Constraints | Notes |
| --- | --- | --- | --- | --- |
| `message` | `string` | *required* | `min_length=1`, `max_length=2000` | Current user prompt. |
| `history` | `ChatTurn[]` | `[]` | `max_length=10` | Prior turns `{ "user": str, "assistant": str }`, each field `1..2000` chars. |
| `max_new_tokens` | `integer` | `160` | `1 <= v <= 300` | Maximum tokens to generate. |
| `temperature` | `float` | `0.65` | `0.0 <= v <= 2.0` | `0.0` switches to greedy argmax decoding. |
| `top_k` | `integer` | `40` | `0 <= v <= 200` | `0` disables top-K filtering. |
| `top_p` | `float` | `0.90` | `0.0 < v <= 1.0` | Strictly `> 0.0`. |
| `repetition_penalty` | `float` | `1.15` | `1.0 <= v <= 2.0` | Applied to unique tokens in last 64 generated tokens. |

**Response (`200 OK`):**
```json
{
  "reply": "Self-attention lets each token attend to earlier tokens in the context.",
  "tokens_generated": 15
}
```

### `POST /chat/stream`

Accepts the same `ChatRequest` schema as `POST /chat` and streams UTF-8 token deltas as Server-Sent Events (`media_type="text/event-stream"`).

**Response Headers:**
- `Cache-Control: no-cache`
- `Connection: keep-alive`
- `X-Accel-Buffering: no`

**Stream Frame Format:**
```text
data: {"token": "Self"}

data: {"token": "-attention"}

data: {"done": true, "tokens_generated": 15}
```

### `POST /generate`

Raw unformatted next-token continuation (no `### User:` / `### Assistant:` wrapping).

**Request Body (`GenerateRequest`):**

| Field | Type | Default | Constraints | Notes |
| --- | --- | --- | --- | --- |
| `prompt` | `string` | *required* | `min_length=1`, `max_length=2000` | Truncated to trailing `block_size - 16` (`1008`) tokens. |
| `max_new_tokens` | `integer` | `120` | `1 <= v <= 300` | Maximum tokens to generate. |
| `temperature` | `float` | `0.7` | `0.0 <= v <= 2.0` | `0.0` switches to greedy argmax decoding. |
| `top_k` | `integer` | `40` | `0 <= v <= 200` | `0` disables top-K filtering. |
| `top_p` | `float` | `0.90` | `0.0 < v <= 1.0` | Strictly `> 0.0`. |
| `repetition_penalty` | `float` | `1.1` | `1.0 <= v <= 2.0` | Applied to unique tokens in last 64 generated tokens. |

**Response (`200 OK`):**
```json
{
  "completion": "the server room stayed quiet until dawn.",
  "tokens_generated": 9
}
```

### `GET /docs`

Built-in FastAPI Swagger UI for interactive testing.

### Error Status Codes

| Status | Cause | Example `detail` |
| --- | --- | --- |
| `422` | Pydantic schema validation failure (empty string, `top_p <= 0`, `history > 10`, etc.). | FastAPI validation error list |
| `429` | Per-IP rate limit exceeded (`RATE_LIMIT_PER_MIN` per 60 seconds). | `"Rate limit exceeded (15 requests/minute)."` |
| `503` | Request arrived before startup `lifespan` finished loading model/tokenizer. | `"Model is still loading"` |

---

## Environment Variables

| Variable | Default | Where Set | Description |
| --- | --- | --- | --- |
| `MODEL_PATH` | `""` | `api.py` | Optional path to a local `.pt` checkpoint. Skips `hf_hub_download` when set. |
| `HF_REPO_ID` | `"Harsh-Kumar-Shaw/gpt2-124M-3.5BT"` | `api.py` | Hugging Face Hub model repository ID. |
| `HF_FILENAME` | `"gpt2-124M-3.5BT.pt"` | `api.py` | Checkpoint filename inside the Hugging Face repository. |
| `RATE_LIMIT_PER_MIN` | `"15"` | `api.py` | Per-IP 60-second sliding-window request limit. |
| `HF_HOME` | `"/tmp/huggingface"` | `app.py`, `Dockerfile` | Cache directory for Hugging Face downloads. |
| `TIKTOKEN_CACHE_DIR` | `"/tmp/tiktoken"` | `app.py` | Cache directory for `tiktoken` encoding files. |
| `OPENBLAS_NUM_THREADS` | `TORCH_NUM_THREADS` or `"2"` | `app.py` | Thread count for NumPy/OpenBLAS GEMMs (read before importing `numpy`). |
| `TORCH_NUM_THREADS` | `"2"` | `app.py` | Fallback env var used to initialize `OPENBLAS_NUM_THREADS`. |
| `PORT` | `"8080"` | `Dockerfile` | Listening port when running the container entrypoint. |

---

## Running Locally, Docker, and Vercel

### Local Development

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt uvicorn
uvicorn app:app --host 0.0.0.0 --port 8080
```

Using `uvicorn app:app` loads `app.py` (which sets `OPENBLAS_NUM_THREADS`, `HF_HOME`, and `TIKTOKEN_CACHE_DIR`) before importing `api.py`. You can also pass `MODEL_PATH=/path/to/gpt2-124M-3.5BT.pt` to avoid network downloads at startup.

### Vercel Deployment

1. Import the backend repository (or set Vercel **Root Directory** to `backend`).
2. [`vercel.json`](./vercel.json) pins `"framework": "fastapi"`, so Vercel builds [`app.py`](./app.py) with [`requirements.txt`](./requirements.txt) (~100 MB unpacked, comfortably within Vercel Hobby's 500 MB function limit).
3. Runtime limits on Vercel Hobby (Fluid Compute):
   - **Memory / CPU:** 2 GB RAM / 1 vCPU (model weights + runtime take ~560 MB steady-state RAM).
   - **Ephemeral `/tmp`:** 500 MB scratch space (~328 MB used after downloading `gpt2-124M-3.5BT.pt` + `gpt2.tiktoken`).
   - **Max duration:** 300 seconds.
   - **Cold starts:** First invocation on a cold instance downloads ~328 MB from Hugging Face and `tiktoken` before serving requests.

### Docker Deployment

[`Dockerfile`](./Dockerfile) installs `requirements.txt` on `python:3.11-slim` and starts `uvicorn api:app --host 0.0.0.0 --port ${PORT:-8080}`. Because `uvicorn` was omitted from `requirements.txt` to minimize Vercel's bundle, install `uvicorn` inside the image (e.g., `pip install uvicorn` alongside `requirements.txt`) if building the Docker image for Cloud Run, Railway, Render, or Fly.io.
