"""Low-cost falsification & verification of rag_2026.md on seed43 sealed indexes.

Tests both:
  1) Original rag_2026.md formulation (passage-node-only Dirichlet boundary)
  2) Code-corrected formulation (provenance-aware edge censoring + entity-only seeds)

Strictly Gold-isolated during retrieval, PPR, and QA; Gold evidence/answers are
loaded ONLY for post-hoc evaluation and diagnostic attribution.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from common import OUTPUT, SHARED, atomic


def _normalize_answer(text: str) -> str:
    import re, string
    text = str(text).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def exact_match(pred: str, golds: list[str]) -> bool:
    p = _normalize_answer(pred)
    return any(p == _normalize_answer(g) for g in golds)


def compute_auroc(y_true: list[int], y_score: list[float]) -> float | None:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def build_transition_matrix(graph) -> sp.csr_matrix:
    """Build row-stochastic transition matrix P from undirected igraph."""
    n = graph.vcount()
    edges = graph.get_edgelist()
    weights = graph.es["weight"] if "weight" in graph.es.attributes() else [1.0] * len(edges)
    rows, cols, vals = [], [], []
    for (u, v), w in zip(edges, weights):
        w = float(w)
        if w <= 0:
            continue
        rows.append(u); cols.append(v); vals.append(w)
        if u != v:
            rows.append(v); cols.append(u); vals.append(w)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    inv_row = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    P = sp.diags(inv_row) @ A
    return P.tocsr()


def power_ppr(P_T: sp.csr_matrix, v: np.ndarray, alpha: float = 0.5, iters: int = 40) -> np.ndarray:
    """Sub-Markovian / standard PPR via power iteration: pi = (1-a)v + a P^T pi."""
    v = np.asarray(v, dtype=np.float64)
    s = float(v.sum())
    if s <= 0:
        return np.zeros_like(v)
    v = v / s
    pi = v.copy()
    for _ in range(iters):
        pi_next = (1.0 - alpha) * v + alpha * (P_T @ pi)
        if np.linalg.norm(pi_next - pi, ord=1) < 1e-8:
            pi = pi_next
            break
        pi = pi_next
    return pi


def build_provenance_edge_weights(
    rag,
    censor_chunk_keys: set[str],
    beta: float,
    include_fact_edges: bool,
) -> np.ndarray:
    """Return ephemeral edge weights suppressing passage edges (and optionally
    entity-entity fact edges whose provenance lies exclusively in censor_chunk_keys).
    """
    base_weights = np.asarray(rag.graph.es["weight"], dtype=np.float64).copy()
    if beta <= 0.0 or not censor_chunk_keys:
        return base_weights
    scale = max(0.0, 1.0 - float(beta))
    names = rag.graph.vs["name"]
    fact_sources = getattr(rag, "_fact_edge_source_counts", {})
    for idx, edge in enumerate(rag.graph.es):
        u_name = names[edge.source]
        v_name = names[edge.target]
        if u_name in censor_chunk_keys or v_name in censor_chunk_keys:
            base_weights[idx] *= scale
            continue
        if include_fact_edges and fact_sources:
            src_map = (
                fact_sources.get((u_name, v_name))
                or fact_sources.get((v_name, u_name))
                or fact_sources.get(tuple(sorted((u_name, v_name))))
            )
            if src_map and set(src_map.keys()).issubset(censor_chunk_keys):
                base_weights[idx] *= scale
    return base_weights


def build_censored_transition_from_edges(graph, edge_weights: np.ndarray) -> sp.csr_matrix:
    """Build sub-stochastic P where censored edges are absorbed (normalized by ORIGINAL degree)."""
    n = graph.vcount()
    edges = graph.get_edgelist()
    orig_w = graph.es["weight"]
    # Original row sums
    orig_deg = np.zeros(n, dtype=np.float64)
    for (u, v), w in zip(edges, orig_w):
        w = float(w)
        if w > 0:
            orig_deg[u] += w
            if u != v:
                orig_deg[v] += w
    rows, cols, vals = [], [], []
    for (u, v), w in zip(edges, edge_weights):
        w = float(w)
        if w <= 0:
            continue
        rows.append(u); cols.append(v); vals.append(w)
        if u != v:
            rows.append(v); cols.append(u); vals.append(w)
    A_cens = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    inv_orig = np.divide(1.0, orig_deg, out=np.zeros_like(orig_deg), where=orig_deg > 0)
    return (sp.diags(inv_orig) @ A_cens).tocsr()


def load_gold_titles(dataset: str) -> dict[str, set[str]]:
    """Load official gold supporting titles ONLY for post-hoc evaluation."""
    gold_path = SHARED / "00_1000_query" / f"{dataset}.official_gold_evidence.jsonl"
    out: dict[str, set[str]] = {}
    for line in gold_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["id"]
        titles = set()
        ge = row.get("gold_evidence", {})
        items = ge.get("evidence", []) if isinstance(ge, dict) else (ge or [])
        for item in items:
            if isinstance(item, dict) and "title" in item:
                titles.add(str(item["title"]).strip())
            elif isinstance(item, (list, tuple)) and item:
                titles.add(str(item[0]).strip())
        out[qid] = titles
    return out


def load_questions_and_answers(dataset: str, limit: int) -> list[dict[str, Any]]:
    src = SHARED / "00_1000_query" / f"{dataset}.jsonl"
    rows = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append({
            "id": row["id"],
            "question": row["question"],
            "answers": row.get("answers", []),
        })
        if len(rows) >= limit:
            break
    return rows


def doc_title(doc_text: str) -> str:
    return doc_text.split("\n", 1)[0].strip()


def run_dataset_falsification(dataset: str, index_root: Path, limit: int, llm_base_url: str, llm_model: str, only_m2: bool = False) -> dict[str, Any]:
    from hipporag import HippoRAG
    from hipporag.egr_gate import decide
    from hipporag.utils.config_utils import BaseConfig
    from hipporag.utils.misc_utils import QuerySolution, compute_mdhash_id

    index_dir = (index_root / dataset).resolve()
    sealed_path = index_dir / "SEALED.json"
    if not sealed_path.is_file():
        raise FileNotFoundError(f"Sealed index missing: {sealed_path}")

    cfg = BaseConfig(
        dataset=dataset,
        save_dir=str(index_dir),
        llm_name=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key_env=None,
        temperature=0,
        max_new_tokens=768,
        max_retry_attempts=0,
        response_format={"type": "json_object"},
        llm_extra_body={"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}},
        embedding_model_name="bge-m3",
        embedding_base_url="http://127.0.0.1:12001/v1",
        embedding_provider="openai",
        embedding_return_as_normalized=True,
        embedding_max_seq_len=2048,
        vector_store_type="parquet",
        openie_mode="online",
        openie_ner_max_tokens=1024,
        openie_triple_max_tokens=768,
        synonymy_edge_topk=2047,
        synonymy_edge_sim_threshold=0.8,
        is_directed_graph=False,
        linking_top_k=5,
        retrieval_top_k=30,
        qa_top_k=5,
        llm_cache_dir=str(OUTPUT / "rag2026-falsification" / "llm_cache" / dataset),
        read_only_index=True,
        force_index_from_scratch=False,
        force_openie_from_scratch=False,
    )
    rag = HippoRAG(global_config=cfg)
    rag.prepare_retrieval_objects()
    # Clear json_object response_format after provenance check so _native_qa returns normal text
    rag.global_config.response_format = None
    if hasattr(rag, "llm_model") and hasattr(rag.llm_model, "global_config"):
        rag.llm_model.global_config.response_format = None

    P_full = build_transition_matrix(rag.graph)
    P_full_T = P_full.T.tocsr()
    alpha = float(cfg.damping or 0.5)
    passage_idxs = np.asarray(rag.passage_node_idxs, dtype=np.int64)
    all_passage_idx_set = set(passage_idxs.tolist())
    all_passage_keys = set(rag.passage_node_keys)

    rows = load_questions_and_answers(dataset, limit)
    gold_titles_map = load_gold_titles(dataset)

    # Pre-map chunk text -> title and vertex idx
    chunk_key_to_vidx = {k: rag.node_name_to_vertex_idx[k] for k in rag.passage_node_keys}
    vidx_to_doc_pos = {int(vidx): pos for pos, vidx in enumerate(passage_idxs)}

    # Results accumulators
    m1_records = []
    m2_records = []
    t0 = time.time()

    for idx, row in enumerate(rows):
        qid = row["id"]
        q = row["question"]
        golds = row["answers"]
        gold_titles = gold_titles_map.get(qid, set())

        # 1) Native retrieval with exact reset_prob
        query_fact_scores = rag.get_fact_scores(q)
        top_k_fact_indices, top_k_facts, _ = rag.rerank_facts(q, query_fact_scores)
        if not top_k_facts:
            dpr_ids, dpr_scores = rag.dense_passage_retrieval(q)
            top30_doc_ids = dpr_ids[:30]
            reset_prob = None
            phrase_only_reset = None
        else:
            ppr_ids, ppr_scores, reset_prob = rag.graph_search_with_fact_entities(
                query=q,
                link_top_k=cfg.linking_top_k,
                query_fact_scores=query_fact_scores,
                top_k_facts=top_k_facts,
                top_k_fact_indices=top_k_fact_indices,
                passage_node_weight=cfg.passage_node_weight,
                return_reset_prob=True,
            )
            top30_doc_ids = ppr_ids[:30]
            phrase_only_reset = reset_prob.copy()
            phrase_only_reset[passage_idxs] = 0.0

        top5_doc_ids = top30_doc_ids[:5]
        c0_docs = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[int(d)])["content"] for d in top5_doc_ids]
        c0_keys = {rag.passage_node_keys[int(d)] for d in top5_doc_ids}
        c0_vidxs = {chunk_key_to_vidx[k] for k in c0_keys}
        c0_titles = {doc_title(t) for t in c0_docs}

        # 2) Native QA (Gold-blind) — skipped when only_m2=True
        if not only_m2:
            sol = QuerySolution(question=q, docs=list(c0_docs))
            answered, _, _ = rag._native_qa([sol])
            a0 = answered[0].answer
            gate = decide(q, a0, c0_docs)
            is_em = exact_match(a0, golds)
        else:
            gate = None
            is_em = False

        # ---- Mechanism 1: Interior-Closed Resolvent Leakage Audit ----
        if not only_m2 and reset_prob is not None and not gate.route_to_repair:
            # Map a0 to graph node(s) U(a0)
            ent_key = compute_mdhash_id(content=str(a0).strip().lower(), prefix="entity-")
            u_nodes = []
            if ent_key in rag.node_name_to_vertex_idx:
                u_nodes = [rag.node_name_to_vertex_idx[ent_key]]
            else:
                # Fallback to matched C_0 passage nodes
                u_nodes = [chunk_key_to_vidx[rag.passage_node_keys[int(top5_doc_ids[i])]] for i in gate.matched_context_indices]

            if u_nodes:
                # (A) Original rag_2026.md: zero out unretrieved passage rows/cols in P, full reset_prob
                pi_full_orig = power_ppr(P_full_T, reset_prob, alpha=alpha)
                mask_in = np.ones(rag.graph.vcount(), dtype=np.float64)
                for vidx in all_passage_idx_set - c0_vidxs:
                    mask_in[vidx] = 0.0
                D_in = sp.diags(mask_in)
                P_in_orig_T = (D_in @ P_full @ D_in).T.tocsr()
                v_in_orig = reset_prob * mask_in
                pi_in_orig = power_ppr(P_in_orig_T, v_in_orig, alpha=alpha)
                pf_o = float(sum(pi_full_orig[u] for u in u_nodes))
                pi_o = float(sum(pi_in_orig[u] for u in u_nodes))
                rho_orig = max(0.0, min(1.0, (pf_o - pi_o) / (pf_o + 1e-12)))

                # (B) Fixed: provenance-aware edge censoring + pure entity seeds
                if float(phrase_only_reset.sum()) > 0:
                    pi_full_fix = power_ppr(P_full_T, phrase_only_reset, alpha=alpha)
                    ext_keys = all_passage_keys - c0_keys
                    ew_in = build_provenance_edge_weights(rag, ext_keys, beta=1.0, include_fact_edges=True)
                    P_in_fix_T = build_censored_transition_from_edges(rag.graph, ew_in).T.tocsr()
                    pi_in_fix = power_ppr(P_in_fix_T, phrase_only_reset, alpha=alpha)
                    pf_f = float(sum(pi_full_fix[u] for u in u_nodes))
                    pi_f = float(sum(pi_in_fix[u] for u in u_nodes))
                    rho_fix = max(0.0, min(1.0, (pf_f - pi_f) / (pf_f + 1e-12)))

                    # Multi-anchor interior bottleneck kappa_min
                    anchor_idxs = np.where(phrase_only_reset > 0)[0]
                    if len(anchor_idxs) >= 2:
                        kappas = []
                        for a_idx in anchor_idxs[:5]:
                            v_a = np.zeros_like(phrase_only_reset)
                            v_a[a_idx] = 1.0
                            pi_a = power_ppr(P_in_fix_T, v_a, alpha=alpha)
                            denom = float(max((pi_a[v] for v in c0_vidxs), default=0.0)) + 1e-12
                            kappas.append(float(sum(pi_a[u] for u in u_nodes)) / denom)
                        kappa_min = float(min(kappas))
                    else:
                        kappa_min = 1.0
                else:
                    rho_fix = rho_orig
                    kappa_min = 1.0

                m1_records.append({
                    "id": qid,
                    "is_wrong": int(not is_em),
                    "ent_matched": ent_key in rag.node_name_to_vertex_idx,
                    "rho_orig": rho_orig,
                    "rho_fix": rho_fix,
                    "neg_kappa_min": -kappa_min,
                })

        # ---- Mechanism 2: Taboo-Boundary Bridge PPR ----
        missing_gold_titles = gold_titles - c0_titles
        if missing_gold_titles and reset_prob is not None:
            # Find doc positions of missing gold passages in corpus
            missing_gold_doc_pos = set()
            for pos, pkey in enumerate(rag.passage_node_keys):
                if pkey in c0_keys:
                    continue
                content = rag.chunk_embedding_store.get_row(pkey)["content"]
                if doc_title(content) in missing_gold_titles:
                    missing_gold_doc_pos.add(pos)

            if missing_gold_doc_pos:
                # Graph shortest-path connectivity from active entity seeds to missing gold
                seed_vidxs = np.where(phrase_only_reset > 0)[0].tolist()
                gold_vidxs = [int(passage_idxs[pos]) for pos in missing_gold_doc_pos]
                min_dist = None
                if seed_vidxs and gold_vidxs:
                    dists = rag.graph.distances(source=seed_vidxs[:10], target=gold_vidxs)
                    flat = [d for row_d in dists for d in row_d if math.isfinite(d)]
                    if flat:
                        min_dist = int(min(flat))

                def eval_ranking(pi_vec: np.ndarray) -> dict[str, Any]:
                    scores = pi_vec[passage_idxs]
                    order = np.argsort(scores)[::-1]
                    unseen = [int(p) for p in order if rag.passage_node_keys[int(p)] not in c0_keys]
                    top3 = set(unseen[:3])
                    top10 = set(unseen[:10])
                    top30 = set(unseen[:30])
                    best_rank = None
                    for r_i, p in enumerate(unseen[:100], start=1):
                        if p in missing_gold_doc_pos:
                            best_rank = r_i
                            break
                    return {
                        "hit3": int(bool(top3 & missing_gold_doc_pos)),
                        "hit10": int(bool(top10 & missing_gold_doc_pos)),
                        "hit30": int(bool(top30 & missing_gold_doc_pos)),
                        "mrr": (1.0 / best_rank) if best_rank is not None else 0.0,
                    }

                rec: dict[str, Any] = {
                    "id": qid,
                    "gate_triggered": (gate.route_to_repair if gate is not None else None),
                    "min_graph_dist": min_dist,
                }
                # Native beta=0
                pi0 = power_ppr(P_full_T, reset_prob, alpha=alpha)
                rec["orig_b0.0"] = eval_ranking(pi0)

                # Original rag_2026.md Taboo-PPR (passage rows scaled by 1-beta)
                for beta in (0.5, 0.9, 1.0):
                    diag = np.ones(rag.graph.vcount(), dtype=np.float64)
                    for vidx in c0_vidxs:
                        diag[vidx] = 1.0 - beta
                    P_b_T = (sp.diags(diag) @ P_full).T.tocsr()
                    pi_b = power_ppr(P_b_T, reset_prob, alpha=alpha)
                    rec[f"orig_b{beta}"] = eval_ranking(pi_b)

                # Fixed Provenance-Edge Taboo-PPR (passage + exclusive fact edges)
                for beta in (0.5, 0.9, 1.0):
                    ew = build_provenance_edge_weights(rag, c0_keys, beta=beta, include_fact_edges=True)
                    P_fix_T = build_censored_transition_from_edges(rag.graph, ew).T.tocsr()
                    pi_f = power_ppr(P_fix_T, reset_prob, alpha=alpha)
                    rec[f"fix_b{beta}"] = eval_ranking(pi_f)

                m2_records.append(rec)

        if (idx + 1) % 25 == 0:
            print(f"[{dataset}] processed {idx+1}/{len(rows)} in {time.time()-t0:.1f}s", flush=True)

    # Aggregate Mechanism 1
    y_true = [r["is_wrong"] for r in m1_records]
    m1_summary = {
        "lexical_pass_count": len(m1_records),
        "wrong_in_lexical_pass": sum(y_true),
        "entity_matched_rate": float(np.mean([r["ent_matched"] for r in m1_records])) if m1_records else 0.0,
        "auroc_rho_orig": compute_auroc(y_true, [r["rho_orig"] for r in m1_records]),
        "auroc_rho_fix": compute_auroc(y_true, [r["rho_fix"] for r in m1_records]),
        "auroc_kappa_min": compute_auroc(y_true, [r["neg_kappa_min"] for r in m1_records]),
    }

    # Aggregate Mechanism 2
    m2_summary: dict[str, Any] = {
        "missing_gold_questions": len(m2_records),
        "connected_rate": float(np.mean([r["min_graph_dist"] is not None for r in m2_records])) if m2_records else 0.0,
        "arms": {},
    }
    for arm in ("orig_b0.0", "orig_b0.5", "orig_b0.9", "orig_b1.0", "fix_b0.5", "fix_b0.9", "fix_b1.0"):
        if m2_records:
            m2_summary["arms"][arm] = {
                "hit3": float(np.mean([r[arm]["hit3"] for r in m2_records])),
                "hit10": float(np.mean([r[arm]["hit10"] for r in m2_records])),
                "hit30": float(np.mean([r[arm]["hit30"] for r in m2_records])),
                "mrr": float(np.mean([r[arm]["mrr"] for r in m2_records])),
            }

    return {
        "dataset": dataset,
        "limit": limit,
        "elapsed_s": round(time.time() - t0, 2),
        "mechanism1": m1_summary,
        "mechanism2": m2_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["two_wiki", "hotpotqa", "musique"])
    parser.add_argument("--index-root", type=Path, default=SHARED / "02_indexs_seed43")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:9999/v1")
    parser.add_argument("--llm-model", default="Qwen3.5-9B-AWQ-4bit")
    parser.add_argument("--out", type=Path, default=OUTPUT / "rag2026-falsification" / "summary.json")
    parser.add_argument("--only-m2", action="store_true")
    args = parser.parse_args()

    results = {}
    for ds in args.datasets:
        print(f"=== Running falsification on {ds} (limit={args.limit}, only_m2={args.only_m2}) ===", flush=True)
        results[ds] = run_dataset_falsification(ds, args.index_root, args.limit, args.llm_base_url, args.llm_model, only_m2=args.only_m2)
        atomic(args.out, results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
