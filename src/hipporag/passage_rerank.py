"""Independent HTTP passage reranker for dense QA candidates."""
from __future__ import annotations

import json
import os
from typing import List, Sequence

import httpx


class PassageReranker:
    """Rank passages through an OpenAI-compatible local reranker endpoint.

    The endpoint is expected to accept ``POST /rerank`` with ``query`` and
    ``documents`` and return either ``{"results": [{"index": ...}]}`` or
    ``{"indices": [...]}``. Failures preserve dense input order.
    """

    def __init__(self, config_or_client, model_name: str | None = None):
        self.client = None
        self.base_url = None
        self.last_usage = {"calls": 0, "cache_hits": 0, "metadata": {}}
        self.model_name = model_name
        if hasattr(config_or_client, "reranker_base_url"):
            self.base_url = config_or_client.reranker_base_url
            self.model_name = self.model_name or config_or_client.reranker_model_name
            if self.base_url:
                api_key = os.getenv(config_or_client.reranker_api_key_env or "OPENAI_API_KEY", "EMPTY")
                self.client = httpx.Client(timeout=120.0, headers={"Authorization": f"Bearer {api_key}"})
        else:
            # Backward-compatible test seam: a fake object exposing infer().
            self.client = config_or_client

    def close(self) -> None:
        if hasattr(self.client, "close"):
            self.client.close()

    def _fallback(self, passages: Sequence[str], top_k: int) -> List[int]:
        return list(range(min(top_k, len(passages))))

    def rerank(self, question: str, passages: Sequence[str], top_k: int, *, strict: bool = False) -> List[int]:
        if not passages or top_k <= 0:
            return []
        if self.client is None:
            if strict: raise ValueError('Strict Dense retrieval requires a reranker service')
            return self._fallback(passages, top_k)
        self.last_usage = {"calls": 1, "cache_hits": 0, "metadata": {}}
        try:
            if self.base_url:
                response = self.client.post(
                    self.base_url.rstrip("/") + "/rerank",
                    json={"model": self.model_name, "query": question, "documents": list(passages), "top_n": top_k},
                )
                response.raise_for_status()
                payload = response.json()
                self.last_usage["metadata"] = {"endpoint": self.base_url, "model": self.model_name, "status_code": response.status_code}
            else:
                prompt = (
                    "Return ONLY JSON {'indices':[...]} ranking passages for the question.\n"
                    f"Question: {question}\n" + "\n".join(f"[{i}] {p}" for i, p in enumerate(passages))
                )
                result = self.client.infer([{"role": "user", "content": prompt}])
                text = result[0] if isinstance(result, (tuple, list)) else result
                payload = json.loads(text)
            if "indices" in payload:
                raw = payload["indices"]
            else:
                raw = [item.get("index") for item in payload.get("results", [])]
            indices = []
            for index in raw:
                if type(index) is int and 0 <= index < len(passages) and index not in indices:
                    indices.append(index)
                if len(indices) == top_k:
                    break
            if strict and (len(indices) != min(top_k, len(passages)) or len(raw) != len(set(raw))
                           or any(type(i) is not int or not 0 <= i < len(passages) for i in raw)):
                raise ValueError('Incomplete or invalid Dense rerank result')
            return indices or self._fallback(passages, top_k)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, httpx.HTTPError) as exc:
            self.last_usage["metadata"] = {"endpoint": self.base_url, "model": self.model_name, "error": repr(exc)}
            if strict: raise
            return self._fallback(passages, top_k)

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        """Return relevance scores aligned with input passages using the reranker endpoint."""
        if not passages or self.client is None or not self.base_url:
            return [0.0 for _ in passages]
        try:
            response = self.client.post(
                self.base_url.rstrip("/") + "/rerank",
                json={"model": self.model_name, "query": query, "documents": list(passages), "top_n": len(passages)},
            )
            response.raise_for_status()
            payload = response.json()
            scores = [0.0 for _ in passages]
            for item in payload.get("results", []):
                idx = item.get("index")
                rel = item.get("relevance_score")
                if isinstance(idx, int) and 0 <= idx < len(passages) and rel is not None:
                    scores[idx] = float(rel)
            return scores
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, httpx.HTTPError):
            return [0.0 for _ in passages]
