import hashlib
import math
import re
from typing import List
import numpy as np
import requests
from config import settings
from services.chunker import STOPWORDS


class EmbeddingService:
    """
    Pluggable embedding generator:
    1. OpenAI text-embedding-3-small (when OPENAI_API_KEY is set)
    2. Gemini text-embedding-004 REST API (when GEMINI_API_KEY is set)
    3. Local deterministic dense hybrid semantic vector (token + stem + char n-gram feature hashing)
       — works offline with zero external downloads and supports exact cosine similarity!
    """

    def __init__(self):
        self.provider = "local-hybrid"
        self.dim = settings.LOCAL_EMBED_DIM
        if settings.GEMINI_API_KEY:
            self.provider = "gemini-embedding"
            self.dim = 768
        elif settings.OPENAI_API_KEY:
            self.provider = "openai-embedding"
            self.dim = 1536

    def embed_texts(self, texts: List[str]) -> tuple[List[List[float]], str, int]:
        if not texts:
            return [], self.provider, self.dim

        # Attempt Gemini embeddings
        if self.provider == "gemini-embedding" and settings.GEMINI_API_KEY:
            try:
                vectors = self._embed_gemini(texts)
                if vectors and len(vectors) == len(texts):
                    return vectors, f"gemini:{settings.EMBED_MODEL_GEMINI}", len(vectors[0])
            except Exception as e:
                print(f"[EmbeddingService] Gemini embedding failed, using local-hybrid: {e}")

        # Attempt OpenAI embeddings
        if self.provider == "openai-embedding" and settings.OPENAI_API_KEY:
            try:
                vectors = self._embed_openai(texts)
                if vectors and len(vectors) == len(texts):
                    return vectors, f"openai:{settings.EMBED_MODEL_OPENAI}", len(vectors[0])
            except Exception as e:
                print(f"[EmbeddingService] OpenAI embedding failed, using local-hybrid: {e}")

        # Reliable offline semantic vector fallback
        vectors = [self._local_embed(t) for t in texts]
        return vectors, "local-hybrid-384", settings.LOCAL_EMBED_DIM

    def embed_query(self, query: str) -> tuple[List[float], str]:
        vecs, used_provider, _ = self.embed_texts([query])
        return vecs[0], used_provider

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = [t[:8000] for t in texts[i : i + batch_size]]
            resp = requests.post(
                "https://api.openai.com/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={"model": settings.EMBED_MODEL_OPENAI, "input": batch},
                timeout=30,
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda x: x["index"])
            vectors.extend(item["embedding"] for item in data)
        return vectors

    def _embed_gemini(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.EMBED_MODEL_GEMINI}:batchEmbedContents"
        headers = {"Content-Type": "application/json", "x-goog-api-key": settings.GEMINI_API_KEY}
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            reqs = [
                {
                    "model": f"models/{settings.EMBED_MODEL_GEMINI}",
                    "content": {"parts": [{"text": t[:6000]}]},
                }
                for t in batch
            ]
            resp = requests.post(url, headers=headers, json={"requests": reqs}, timeout=30)
            resp.raise_for_status()
            for emb in resp.json().get("embeddings", []):
                vectors.append(emb["values"])
        return vectors

    def _local_embed(self, text: str) -> List[float]:
        """
        Signed feature-hashing (Weinberger et al.) dense vector combining:
        - Content unigrams (weight 2.2)
        - Simple morphological stems (weight 1.6)
        - Word bigrams (weight 1.8)
        - Character 4-grams for fuzzy/morphological matching (weight 0.5)
        L2-normalized so dot product == cosine similarity.
        """
        dim = settings.LOCAL_EMBED_DIM
        vec = np.zeros(dim, dtype=np.float32)
        if not text:
            return vec.tolist()

        tokens = re.findall(r"[a-z0-9_+-]{2,}", text.lower())
        content_tokens = [t for t in tokens if t not in STOPWORDS]
        if not content_tokens:
            content_tokens = tokens

        def add_feature(feat: str, weight: float):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest[:4], "little")
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[h % dim] += sign * weight

        # Term frequency sublinear scaling
        tf: dict[str, int] = {}
        for t in content_tokens:
            tf[t] = tf.get(t, 0) + 1

        for tok, count in tf.items():
            w = 1.0 + math.log(count)
            add_feature(f"w:{tok}", 2.2 * w)
            stem = _simple_stem(tok)
            if stem != tok:
                add_feature(f"s:{stem}", 1.6 * w)
            # Character 4-grams for partial/morphological recall
            padded = f"<{tok}>"
            if len(padded) >= 4:
                for idx in range(min(len(padded) - 3, 12)):
                    add_feature(f"c:{padded[idx:idx+4]}", 0.45 * w)

        # Bigrams capture academic phrases like "normal form", "virtual memory", "tcp handshake"
        for i in range(len(content_tokens) - 1):
            add_feature(f"b:{content_tokens[i]}_{content_tokens[i+1]}", 1.8)

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return [round(float(x), 5) for x in vec]


def _simple_stem(word: str) -> str:
    if len(word) <= 4:
        return word
    for suffix in ("ation", "ition", "ment", "ness", "able", "ible", "ing", "ies", "ied", "ers", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "ies":
                return word[:-3] + "y"
            return word[: -len(suffix)]
    return word


embedding_service = EmbeddingService()
