"""Lightweight per-question cost/latency instrumentation.

Wraps retrieval, dense retrieval, reranker and embedding entry points of one
HippoRAG instance. It never changes control flow or adds model calls; it only
times and counts calls that the pipeline already performs.
"""
from __future__ import annotations
import time


class Meter:
    def __init__(self):
        self.phases = {}
        self.counts = {'retrieve_calls': 0, 'dense_retrieval_calls': 0, 'reranker_calls': 0,
                       'embedding_calls': 0, 'qa_calls': 0, 'embedding_prompt_tokens': 0,
                       'reranker_documents': 0, 'reranker_queries': 0}
        self._stack = {}

    def _add(self, name, seconds):
        self.phases[name] = self.phases.get(name, 0.0) + seconds

    def timed(self, name, counter=None):
        def decorator(fn):
            def wrapper(*a, **kw):
                if counter:
                    self.counts[counter] = self.counts.get(counter, 0) + 1
                started = time.monotonic()
                try:
                    return fn(*a, **kw)
                finally:
                    self._add(name, time.monotonic() - started)
            return wrapper
        return decorator

    def _count(self, counter, delta=1):
        self.counts[counter] = self.counts.get(counter, 0) + delta

    def observe_embedding(self, model):
        """Accumulate the service-reported prompt tokens of the last embedding request."""
        usage = getattr(model, 'last_usage', None)
        if isinstance(usage, dict) and isinstance(usage.get('prompt_tokens'), int):
            self._count('embedding_prompt_tokens', usage['prompt_tokens'])

    def observe_rerank(self, passages):
        self._count('reranker_queries', 1)
        self._count('reranker_documents', len(passages))

    def patch(self, rag):
        rag.retrieve = self.timed('retrieve_seconds', 'retrieve_calls')(rag.retrieve)
        if hasattr(rag, 'dense_passage_retrieval'):
            rag.dense_passage_retrieval = self.timed('dense_retrieval_seconds', 'dense_retrieval_calls')(rag.dense_passage_retrieval)
        reranker = getattr(rag, 'passage_reranker', None)
        if reranker is not None and hasattr(reranker, 'rerank'):
            inner_rerank = self.timed('rerank_seconds', 'reranker_calls')(reranker.rerank)
            def rerank_wrapped(*a, **kw):
                try:
                    return inner_rerank(*a, **kw)
                finally:
                    passages = a[1] if len(a) > 1 else kw.get('passages', ())
                    self.observe_rerank(passages)
            reranker.rerank = rerank_wrapped
        emb = getattr(rag, 'embedding_model', None)
        if emb is not None:
            for name in ('encode', 'batch_encode'):
                if not hasattr(emb, name):
                    continue
                inner = self.timed('embedding_seconds', 'embedding_calls')(getattr(emb, name))
                def wrapped(*a, __inner=inner, __emb=emb, **kw):
                    try:
                        return __inner(*a, **kw)
                    finally:
                        self.observe_embedding(__emb)
                setattr(emb, name, wrapped)
        qa = getattr(rag, 'qa_llm', None)
        if qa is not None and hasattr(qa, 'infer'):
            qa.infer = self.timed('qa_seconds', 'qa_calls')(qa.infer)
        return self

    def report(self):
        return {**{k: round(v, 6) for k, v in self.phases.items()}, **self.counts}
