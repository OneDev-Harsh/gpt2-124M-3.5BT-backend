import os

os.environ.setdefault("HF_HOME", "/tmp/huggingface")
os.environ.setdefault("TIKTOKEN_CACHE_DIR", "/tmp/tiktoken")
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.getenv("TORCH_NUM_THREADS", "2"))

from api import app

__all__ = ["app"]
