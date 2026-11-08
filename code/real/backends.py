"""
Backend abstraction for the deployed-memory experiment.

Two capabilities the harness needs, each behind a tiny interface so the rest of
the code never imports a vendor SDK directly:

  EmbeddingBackend.embed(texts)  -> (n, d) float32 array, L2-normalized
  LLMBackend.generate(prompt)    -> str

Three implementations are provided:

  OpenAIBackend : OpenAI-compatible HTTP API (works with OpenAI, Azure, vLLM,
                  Ollama's OpenAI shim, etc.). Reads OPENAI_API_KEY and
                  OPENAI_BASE_URL from the environment. Embeddings and chat are
                  separate model names.
  HFBackend     : local sentence-transformers embedder + a local
                  transformers causal-LM solver. No network at run time once
                  weights are cached.
  MockBackend   : deterministic, dependency-free. Hash-based embeddings and a
                  retrieval-echo "LLM" that returns the majority answer among
                  retrieved exemplars. Exists ONLY so the pipeline can be smoke
                  -tested end to end offline; its outputs are NOT experimental
                  results and must never be reported as such.

Select a backend with make_backends(cfg) using cfg.backend in
{"openai","hf","mock"}.
"""
from __future__ import annotations
import os
import hashlib
from abc import ABC, abstractmethod
from typing import List
import numpy as np


def _l2norm(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


class EmbeddingBackend(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray: ...


class LLMBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str: ...


# --------------------------------------------------------------------------- #
# OpenAI-compatible
# --------------------------------------------------------------------------- #
class OpenAIBackend(EmbeddingBackend, LLMBackend):
    def __init__(self, embed_model="text-embedding-3-small",
                 chat_model="gpt-4o-mini", batch=256, temperature=0.0):
        from openai import OpenAI  # imported lazily so the dep is optional
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
        )
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.batch = batch
        self.temperature = temperature

    def embed(self, texts: List[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i:i + self.batch]
            resp = self.client.embeddings.create(model=self.embed_model, input=chunk)
            out.extend([d.embedding for d in resp.data])
        return _l2norm(np.asarray(out, dtype=np.float32))

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )
        return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------- #
# Local Hugging Face
# --------------------------------------------------------------------------- #
class HFBackend(EmbeddingBackend, LLMBackend):
    def __init__(self, embed_model="sentence-transformers/all-MiniLM-L6-v2",
                 chat_model="Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=32):
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        self.torch = torch
        self.embedder = SentenceTransformer(embed_model)
        self.tok = AutoTokenizer.from_pretrained(chat_model)
        self.lm = AutoModelForCausalLM.from_pretrained(
            chat_model, torch_dtype="auto", device_map="auto")
        self.max_new_tokens = max_new_tokens

    def embed(self, texts: List[str]) -> np.ndarray:
        X = self.embedder.encode(texts, convert_to_numpy=True,
                                 normalize_embeddings=True, batch_size=128,
                                 show_progress_bar=False)
        return X.astype(np.float32)

    def generate(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.lm.device)
        with self.torch.no_grad():
            out = self.lm.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                   do_sample=False)
        gen = out[0][inputs["input_ids"].shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True).strip()


# --------------------------------------------------------------------------- #
# Mock (offline smoke test only)
# --------------------------------------------------------------------------- #
class TfidfLSAEmbedder(EmbeddingBackend):
    """Real, fully local, download-free text embedder: TF-IDF over word n-grams
    followed by Latent Semantic Analysis (TruncatedSVD) to a dense space, then
    L2-normalized so cosine similarity is an inner product. This is classical
    sparse-lexical retrieval with dimensionality reduction, a genuine (non-neural)
    retriever of the BM25/LSA family. It is fit on the first embed() call (the
    memory corpus) and only transforms thereafter, so queries live in the
    memory's vocabulary, exactly as a deployed lexical index would."""
    def __init__(self, dim=256, ngram=(1, 2), min_df=1):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self._Tfidf = TfidfVectorizer
        self._SVD = TruncatedSVD
        self.dim = dim
        self.ngram = ngram
        self.min_df = min_df
        self.vec = None
        self.svd = None

    def embed(self, texts: List[str]) -> np.ndarray:
        if self.vec is None:
            self.vec = self._Tfidf(ngram_range=self.ngram, min_df=self.min_df,
                                   stop_words="english")
            X = self.vec.fit_transform(texts)
            d = min(self.dim, max(2, X.shape[1] - 1), max(2, X.shape[0] - 1))
            self.svd = self._SVD(n_components=d, random_state=0)
            Z = self.svd.fit_transform(X)
        else:
            Z = self.svd.transform(self.vec.transform(texts))
        return _l2norm(Z.astype(np.float32))


class MockBackend(EmbeddingBackend, LLMBackend):
    """Deterministic stand-in. Embeds by hashing token shingles into a fixed
    vector space, so semantically similar questions that share words land
    nearby; 'generates' by echoing the answer carried in the prompt's first
    retrieved exemplar (the harness passes exemplars in a parseable block).
    For smoke-testing wiring only."""
    def __init__(self, dim=256):
        self.dim = dim

    def embed(self, texts: List[str]) -> np.ndarray:
        X = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                X[i, h % self.dim] += 1.0
        return _l2norm(X)

    def generate(self, prompt: str) -> str:
        # The solver builds prompts ending with "ANSWERS: a|b|c\nQ: ...\nA:".
        # Echo the majority of that pipe-separated list to simulate reuse.
        import re
        from collections import Counter
        m = re.search(r"ANSWERS:\s*(.*)", prompt)
        if not m:
            return ""
        cands = [c.strip() for c in m.group(1).split("|") if c.strip()]
        if not cands:
            return ""
        return Counter(cands).most_common(1)[0][0]


def make_backends(cfg):
    """Return (embedder, llm). They may be the same object."""
    b = cfg.backend
    if b == "openai":
        obj = OpenAIBackend(embed_model=cfg.embed_model, chat_model=cfg.chat_model)
        return obj, obj
    if b == "hf":
        obj = HFBackend(embed_model=cfg.embed_model, chat_model=cfg.chat_model)
        return obj, obj
    if b == "mock":
        obj = MockBackend()
        return obj, obj
    if b == "tfidf":
        return TfidfLSAEmbedder(), None      # surrogate solver: no LLM needed
    raise ValueError(f"unknown backend {b!r}")
