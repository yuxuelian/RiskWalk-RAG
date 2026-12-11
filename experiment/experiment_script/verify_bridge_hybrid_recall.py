"""Blueprint-1 verification: bridge-stage-only hybrid recall on seed43 MuSiQue (100q).

Arms on the gate-triggered pool, using the same Gold-blind bridge_q:
  graph      : HippoRAG2 PPR (baseline bridge retrieval)
  dense      : bge-m3 dense passage retrieval on bridge_q
  bm25       : BM25 over corpus passages on bridge_q
  rrf_gd     : RRF(graph, dense)
  rrf_gdb    : RRF(graph, dense, bm25)
Reports Hit@3/10/30 on missing-Gold passages (post-hoc), and end-to-end EM/F1
with C0 + top-3 unseen passages per arm. Gold used only for post-hoc scoring.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from common import OUTPUT, SHARED, atomic
from verify_rag_2026_falsification import doc_title, exact_match, load_gold_titles, load_questions_and_answers
from verify_anchor_adaptive_damping import extract_bridge_anchor, f1_score
from run_path_a_diagnostics import make_rag

TOK = re.compile(r"\w+")


def tok(t: str) -> list[str]:
    return TOK.findall(t.lower())


def rrf(rank_lists: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for lst in rank_lists:
        for r, p in enumerate(lst):
            score[p] = score.get(p, 0.0) + 1.0 / (k + r + 1)
    return [p for p, _ in sorted(score.items(), key=lambda x: -x[1])]


def main():
    from hipporag.egr_gate import decide
    from hipporag.utils.misc_utils import QuerySolution

    ds = "musique"
    llm_url, llm_model = "http://127.0.0.1:9999/v1", "Qwen3.5-9B-AWQ-4bit"
    rag, cfg = make_rag(ds, SHARED / "02_indexs_seed43", llm_url, llm_model)
    rows = load_questions_and_answers(ds, 100)
    gold_map = load_gold_titles(ds)

    contents = [rag.chunk_embedding_store.get_row(k)["content"] for k in rag.passage_node_keys]
    bm25 = BM25Okapi([tok(c) for c in contents])
    key_to_pos = {k: i for i, k in enumerate(rag.passage_node_keys)}

    arms = ["graph", "dense", "bm25", "rrf_gd", "rrf_gdb"]
    hits = {a: {"h3": [], "h10": [], "h30": []} for a in arms}
    em = {a: [] for a in arms}
    f1 = {a: [] for a in arms}
    em_native, f1_native = [], []
    n_trig = 0
    t0 = time.time()

    with httpx.Client() as client:
        for r in rows:
            q, golds, gt = r["question"], r["answers"], gold_map.get(r["id"], set())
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
            c0_titles = {doc_title(d) for d in c0_docs}
            ans0, _, _ = rag._native_qa([QuerySolution(question=q, docs=list(c0_docs))])
            a0 = str(ans0[0].answer).strip()
            em_native.append(int(exact_match(a0, golds)))
            f1_native.append(f1_score(a0, golds))
            if not decide(q, a0, c0_docs).route_to_repair:
                for a in arms:
                    em[a].append(int(exact_match(a0, golds)))
                    f1[a].append(f1_score(a0, golds))
                continue
            n_trig += 1
            _, bq = extract_bridge_anchor(client, llm_url, llm_model, q, c0_docs)

            bfs = rag.get_fact_scores(bq)
            bi, bf, _ = rag.rerank_facts(bq, bfs)
            if bf:
                g_ids, _ = rag.graph_search_with_fact_entities(
                    query=bq, link_top_k=5, query_fact_scores=bfs, top_k_facts=bf,
                    top_k_fact_indices=bi, passage_node_weight=cfg.passage_node_weight)
            else:
                g_ids, _ = rag.dense_passage_retrieval(bq)
            d_ids, _ = rag.dense_passage_retrieval(bq)
            bs = bm25.get_scores(tok(bq))
            b_ids = np.argsort(bs)[::-1][:300]

            def unseen(lst):
                return [int(p) for p in lst if int(p) not in c0_set]

            g_u, d_u, b_u = unseen(g_ids[:300]), unseen(d_ids[:300]), unseen(b_ids)
            lists = {
                "graph": g_u, "dense": d_u, "bm25": b_u,
                "rrf_gd": rrf([g_u, d_u]), "rrf_gdb": rrf([g_u, d_u, b_u]),
            }
            missing = gt - c0_titles
            mg = {p for p, c in enumerate(contents) if p not in c0_set and doc_title(c) in missing} if missing else set()
            for a in arms:
                u = lists[a]
                if mg:
                    hits[a]["h3"].append(int(bool(set(u[:3]) & mg)))
                    hits[a]["h10"].append(int(bool(set(u[:10]) & mg)))
                    hits[a]["h30"].append(int(bool(set(u[:30]) & mg)))
                extra = [contents[p] for p in u[:3]]
                ans, _, _ = rag._native_qa([QuerySolution(question=q, docs=list(c0_docs) + extra)])
                pred = str(ans[0].answer).strip()
                em[a].append(int(exact_match(pred, golds)))
                f1[a].append(f1_score(pred, golds))

    out = {
        "dataset": ds, "n": len(rows), "triggered": n_trig, "missing_gold_n": len(hits["graph"]["h3"]),
        "elapsed_s": round(time.time() - t0, 1),
        "native5": {"em": float(np.mean(em_native)), "f1": float(np.mean(f1_native))},
        "arms": {a: {
            "hit3": float(np.mean(hits[a]["h3"])) if hits[a]["h3"] else None,
            "hit10": float(np.mean(hits[a]["h10"])) if hits[a]["h10"] else None,
            "hit30": float(np.mean(hits[a]["h30"])) if hits[a]["h30"] else None,
            "em": float(np.mean(em[a])), "f1": float(np.mean(f1[a])),
        } for a in arms},
    }
    atomic(OUTPUT / "rag2026-falsification" / "bridge_hybrid_recall_musique.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
