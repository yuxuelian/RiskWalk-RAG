"""Retrieval-only bridge-stage hybrid recall check on seed43 MuSiQue (100q), 10 threads.

No end-to-end QA arms. Per gate-triggered question: Gold-blind bridge_q (1 LLM call),
then rank missing-Gold passages under graph / dense / bm25 / rrf_gd / rrf_gdb.
Gold used only for post-hoc Hit@k. Initial QA answers come from the llm cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from common import OUTPUT, SHARED, atomic
from verify_rag_2026_falsification import doc_title, load_gold_titles, load_questions_and_answers
from verify_anchor_adaptive_damping import extract_bridge_anchor
from run_path_a_diagnostics import make_rag

TOK = re.compile(r"\w+")
ARMS = ["graph", "dense", "bm25", "rrf_gd", "rrf_gdb"]


def tok(t: str) -> list[str]:
    return TOK.findall(t.lower())


def rrf(lists: list[list[int]], k: int = 60) -> list[int]:
    s: dict[int, float] = {}
    for lst in lists:
        for r, p in enumerate(lst):
            s[p] = s.get(p, 0.0) + 1.0 / (k + r + 1)
    return [p for p, _ in sorted(s.items(), key=lambda x: -x[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="musique")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()

    from hipporag.egr_gate import decide
    from hipporag.utils.misc_utils import QuerySolution

    ds = args.dataset
    llm_url, llm_model = "http://127.0.0.1:9999/v1", "Qwen3.5-9B-AWQ-4bit"
    rag, cfg = make_rag(ds, SHARED / "02_indexs_seed43", llm_url, llm_model)
    rows = load_questions_and_answers(ds, args.limit)

    # Bridge-anchor cache: reruns must not re-hit the LLM.
    cache_path = OUTPUT / "rag2026-falsification" / "llm_cache" / f"bridge_anchor_{ds}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    anchor_cache: dict[str, str] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    cache_lock = threading.Lock()
    gold_map = load_gold_titles(ds)
    contents = [rag.chunk_embedding_store.get_row(k)["content"] for k in rag.passage_node_keys]
    titles = [doc_title(c) for c in contents]
    bm25 = BM25Okapi([tok(c) for c in contents])

    def work(r):
        q, gt = r["question"], gold_map.get(r["id"], set())
        qfs = rag.get_fact_scores(q)
        ti, tf, _ = rag.rerank_facts(q, qfs)
        if not tf:
            ids, _ = rag.dense_passage_retrieval(q)
        else:
            ids, _ = rag.graph_search_with_fact_entities(
                query=q, link_top_k=5, query_fact_scores=qfs, top_k_facts=tf,
                top_k_fact_indices=ti, passage_node_weight=cfg.passage_node_weight)
        top5 = [int(x) for x in ids[:5]]
        c0_docs = [contents[p] for p in top5]
        c0_set = set(top5)
        ans, _, _ = rag._native_qa([QuerySolution(question=q, docs=list(c0_docs))])
        a0 = str(ans[0].answer).strip()
        if not decide(q, a0, c0_docs).route_to_repair:
            return None
        missing = gt - {doc_title(d) for d in c0_docs}
        if not missing:
            return {"triggered": True, "missing": 0}
        key = hashlib.sha1(q.encode()).hexdigest()
        with cache_lock:
            bq = anchor_cache.get(key)
        if not bq:
            with httpx.Client() as client:
                _, bq = extract_bridge_anchor(client, llm_url, llm_model, q, c0_docs)
            with cache_lock:
                anchor_cache[key] = bq
        bfs = rag.get_fact_scores(bq)
        bi, bf, _ = rag.rerank_facts(bq, bfs)
        if bf:
            g_ids, _ = rag.graph_search_with_fact_entities(
                query=bq, link_top_k=5, query_fact_scores=bfs, top_k_facts=bf,
                top_k_fact_indices=bi, passage_node_weight=cfg.passage_node_weight)
        else:
            g_ids, _ = rag.dense_passage_retrieval(bq)
        d_ids, _ = rag.dense_passage_retrieval(bq)
        b_ids = np.argsort(bm25.get_scores(tok(bq)))[::-1][:300]
        un = lambda lst: [int(p) for p in lst if int(p) not in c0_set]
        g_u, d_u, b_u = un(g_ids[:300]), un(d_ids[:300]), un(b_ids)
        lists = {"graph": g_u, "dense": d_u, "bm25": b_u,
                 "rrf_gd": rrf([g_u, d_u]), "rrf_gdb": rrf([g_u, d_u, b_u])}
        mg = {p for p, t in enumerate(titles) if p not in c0_set and t in missing}
        res = {a: [int(bool(set(lists[a][:k]) & mg)) for k in (3, 10, 30)] for a in ARMS}
        return {
            "triggered": True,
            "missing": len(missing),
            "res": res,
            "mg": sorted(int(p) for p in mg),
            "top": {a: [int(p) for p in lists[a][:30]] for a in ARMS},
        }

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        outs = list(ex.map(work, rows))

    cache_path.write_text(json.dumps(anchor_cache, ensure_ascii=False))

    trig = [o for o in outs if o]
    scored = [o for o in trig if o["missing"] and "res" in o]

    # Union arms: recall ceiling when the injected slot receives the no-rerank
    # concatenation of several retrieval sources at bridge time.
    def interleave(lists: list[list[int]]) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for rank in range(max((len(l) for l in lists), default=0)):
            for l in lists:
                if rank < len(l) and l[rank] not in seen:
                    seen.add(l[rank])
                    out.append(l[rank])
        return out

    union_defs = {
        "graph+dense": ["graph", "dense"],
        "graph+dense+bm25": ["graph", "dense", "bm25"],
    }
    union_inter_leaved: dict[str, list[float]] = {}
    union_set_coverage: dict[str, dict[str, float]] = {}
    for name, srcs in union_defs.items():
        hits = {3: [], 10: [], 30: []}
        anyc, allc = [], []
        for o in scored:
            mg = set(o["mg"])
            merged = interleave([o["top"][s] for s in srcs])
            for k in (3, 10, 30):
                hits[k].append(float(bool(set(merged[:k]) & mg)))
            pool = {p for s in srcs for p in o["top"][s]}
            anyc.append(float(bool(pool & mg)))
            allc.append(float(mg.issubset(pool)))
        union_inter_leaved[name] = {f"hit{k}": (float(np.mean(v)) if v else None) for k, v in hits.items()}
        union_set_coverage[name] = {
            "any_missing_gold": float(np.mean(anyc)) if anyc else None,
            "all_missing_gold": float(np.mean(allc)) if allc else None,
            "mean_pool_size": float(np.mean([len({p for s in srcs for p in o["top"][s]}) for o in scored])) if scored else None,
        }

    summary = {
        "dataset": ds, "n": len(rows), "threads": args.threads,
        "triggered": len(trig), "missing_gold_n": len(scored),
        "elapsed_s": round(time.time() - t0, 1),
        "arms": {a: {f"hit{k}": float(np.mean([o["res"][a][i] for o in scored])) if scored else None
                     for i, k in enumerate((3, 10, 30))} for a in ARMS},
        "union_graph_dense": union_inter_leaved["graph+dense"],
        "union_graph_dense_bm25": union_inter_leaved["graph+dense+bm25"],
        "union_set_coverage": union_set_coverage,
    }
    suffix = "" if ds == "musique" else f"_{ds}"
    atomic(OUTPUT / "rag2026-falsification" / f"bridge_hybrid_recall_retrieval_only{suffix}.json", summary)
    per_q_path = OUTPUT / "rag2026-falsification" / f"bridge_hybrid_recall_per_question{suffix}.json"
    atomic(per_q_path, {"dataset": ds, "rows": scored})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
