"""Follow-up verification of two concrete alternatives to rag_2026.md on seed43:

1) Alternative Mechanism 1 (Gate): Local cross-encoder (bge-reranker-v2-m3 @ 12002)
   entailment/support scoring on lexical-pass (a0 in C0) blind-spot samples.
2) Alternative Mechanism 2 (Bridge PPR):
   - Higher damping alpha in {0.5, 0.7, 0.85}
   - Zero-LLM Graph Frontier Anchor-Shift: injecting newly exposed frontier entities
     from C0 (entities linked to C0 passages, weighted by IDF/degree, excluding initial seeds)
     into the PPR reset vector v_t, optionally with alpha in {0.5, 0.7, 0.85}.

Reuses the cached _native_qa outputs from rag2026-falsification/llm_cache so it runs
in a few minutes with zero external API cost and strict Gold isolation.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from common import OUTPUT, SHARED, atomic
from verify_rag_2026_falsification import (
    build_transition_matrix,
    compute_auroc,
    doc_title,
    exact_match,
    load_gold_titles,
    load_questions_and_answers,
    power_ppr,
)


def rerank_score(client: httpx.Client, url: str, text_1: str, text_2: str) -> float:
    resp = client.post(
        url,
        json={"model": "bge-reranker-v2-m3", "text_1": text_1, "text_2": text_2},
        timeout=30.0,
    )
    resp.raise_for_status()
    return float(resp.json()["data"][0]["score"])


def best_f1_threshold(y_true: list[int], y_score: list[float]) -> dict[str, float] | None:
    if not y_true or sum(y_true) == 0 or sum(y_true) == len(y_true):
        return None
    best = {"f1": -1.0, "precision": 0.0, "recall": 0.0, "threshold": 0.0}
    for th in sorted(set(y_score)):
        tp = sum(1 for y, s in zip(y_true, y_score) if y == 1 and s >= th)
        fp = sum(1 for y, s in zip(y_true, y_score) if y == 0 and s >= th)
        fn = sum(1 for y, s in zip(y_true, y_score) if y == 1 and s < th)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best["f1"]:
            best = {"f1": f1, "precision": prec, "recall": rec, "threshold": th}
    return best


def run_dataset_alternatives(
    dataset: str,
    index_root: Path,
    limit: int,
    llm_base_url: str,
    llm_model: str,
    reranker_url: str,
) -> dict[str, Any]:
    from hipporag import HippoRAG
    from hipporag.egr_gate import decide
    from hipporag.utils.config_utils import BaseConfig
    from hipporag.utils.misc_utils import QuerySolution

    index_dir = (index_root / dataset).resolve()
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
    rag.global_config.response_format = None
    if hasattr(rag, "llm_model") and hasattr(rag.llm_model, "global_config"):
        rag.llm_model.global_config.response_format = None

    P_full = build_transition_matrix(rag.graph)
    P_full_T = P_full.T.tocsr()
    passage_idxs = np.asarray(rag.passage_node_idxs, dtype=np.int64)
    all_passage_idx_set = set(passage_idxs.tolist())
    chunk_key_to_vidx = {k: rag.node_name_to_vertex_idx[k] for k in rag.passage_node_keys}
    degrees = np.asarray(rag.graph.degree(), dtype=np.float64)

    rows = load_questions_and_answers(dataset, limit)
    gold_titles_map = load_gold_titles(dataset)

    m1_records = []
    m2_records = []
    t0 = time.time()

    with httpx.Client() as client:
        for idx, row in enumerate(rows):
            qid = row["id"]
            q = row["question"]
            golds = row["answers"]
            gold_titles = gold_titles_map.get(qid, set())

            query_fact_scores = rag.get_fact_scores(q)
            top_k_fact_indices, top_k_facts, _ = rag.rerank_facts(q, query_fact_scores)
            if not top_k_facts:
                dpr_ids, _ = rag.dense_passage_retrieval(q)
                top30_doc_ids = dpr_ids[:30]
                reset_prob = None
            else:
                ppr_ids, _, reset_prob = rag.graph_search_with_fact_entities(
                    query=q,
                    link_top_k=cfg.linking_top_k,
                    query_fact_scores=query_fact_scores,
                    top_k_facts=top_k_facts,
                    top_k_fact_indices=top_k_fact_indices,
                    passage_node_weight=cfg.passage_node_weight,
                    return_reset_prob=True,
                )
                top30_doc_ids = ppr_ids[:30]

            top5_doc_ids = top30_doc_ids[:5]
            c0_docs = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[int(d)])["content"] for d in top5_doc_ids]
            c0_keys = {rag.passage_node_keys[int(d)] for d in top5_doc_ids}
            c0_vidxs = {chunk_key_to_vidx[k] for k in c0_keys}
            c0_titles = {doc_title(t) for t in c0_docs}

            sol = QuerySolution(question=q, docs=list(c0_docs))
            answered, _, _ = rag._native_qa([sol])
            a0 = answered[0].answer
            gate = decide(q, a0, c0_docs)
            is_em = exact_match(a0, golds)

            # ---- Alt Mechanism 1: Cross-encoder entailment on lexical-pass samples ----
            if not gate.route_to_repair:
                matched_texts = [c0_docs[i] for i in gate.matched_context_indices] if gate.matched_context_indices else c0_docs[:1]
                qa_pair = f"Question: {q}\nProposed Answer: {a0}"
                qa_scores = [rerank_score(client, reranker_url, qa_pair, txt) for txt in matched_texts]
                q_scores = [rerank_score(client, reranker_url, q, txt) for txt in matched_texts]
                c0_all_qa_scores = [rerank_score(client, reranker_url, qa_pair, txt) for txt in c0_docs]
                m1_records.append({
                    "id": qid,
                    "is_wrong": int(not is_em),
                    "neg_qa_matched_max": -max(qa_scores),
                    "neg_q_matched_max": -max(q_scores),
                    "neg_qa_c0_max": -max(c0_all_qa_scores),
                })

            # ---- Alt Mechanism 2: Damping sweep + Frontier Entity Anchor-Shift ----
            missing_gold_titles = gold_titles - c0_titles
            if missing_gold_titles and reset_prob is not None:
                missing_gold_doc_pos = set()
                for pos, pkey in enumerate(rag.passage_node_keys):
                    if pkey in c0_keys:
                        continue
                    content = rag.chunk_embedding_store.get_row(pkey)["content"]
                    if doc_title(content) in missing_gold_titles:
                        missing_gold_doc_pos.add(pos)

                if missing_gold_doc_pos:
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

                    # Build Frontier Entity Anchor-Shift vector from C0 neighbors
                    frontier_vec = np.zeros_like(reset_prob)
                    orig_ent_seeds = set(np.where((reset_prob > 0) & (~np.isin(np.arange(len(reset_prob)), passage_idxs)))[0].tolist())
                    for c_vidx in c0_vidxs:
                        for nbr in rag.graph.neighbors(c_vidx):
                            if nbr in all_passage_idx_set or nbr in orig_ent_seeds:
                                continue
                            # Inverse-degree weighting favors specific bridge entities over hubs
                            frontier_vec[nbr] += 1.0 / (degrees[nbr] + 1.0)
                    if float(frontier_vec.sum()) > 0:
                        frontier_vec = frontier_vec / float(frontier_vec.sum())

                    base_norm = reset_prob / (float(reset_prob.sum()) + 1e-12)
                    rec: dict[str, Any] = {"id": qid}

                    # 1) Damping-only sweep on native reset_prob
                    for a in (0.5, 0.7, 0.85):
                        pi = power_ppr(P_full_T, base_norm, alpha=a)
                        rec[f"native_a{a}"] = eval_ranking(pi)

                    # 2) Frontier-shifted reset_prob (0.5 * base + 0.5 * frontier) across alpha
                    if float(frontier_vec.sum()) > 0:
                        shifted_50 = 0.5 * base_norm + 0.5 * frontier_vec
                        for a in (0.5, 0.7, 0.85):
                            pi = power_ppr(P_full_T, shifted_50, alpha=a)
                            rec[f"frontier50_a{a}"] = eval_ranking(pi)
                        # Pure frontier entities (100% shifted to C0 newly exposed bridge entities)
                        pi_f100 = power_ppr(P_full_T, frontier_vec, alpha=0.7)
                        rec["frontier100_a0.7"] = eval_ranking(pi_f100)
                    else:
                        for key in ("frontier50_a0.5", "frontier50_a0.7", "frontier50_a0.85", "frontier100_a0.7"):
                            rec[key] = rec["native_a0.5"]

                    m2_records.append(rec)

            if (idx + 1) % 25 == 0:
                print(f"[{dataset}] processed {idx+1}/{len(rows)} in {time.time()-t0:.1f}s", flush=True)

    y_true = [r["is_wrong"] for r in m1_records]
    m1_summary = {
        "lexical_pass_count": len(m1_records),
        "wrong_in_lexical_pass": sum(y_true),
        "auroc_qa_matched_max": compute_auroc(y_true, [r["neg_qa_matched_max"] for r in m1_records]),
        "auroc_q_matched_max": compute_auroc(y_true, [r["neg_q_matched_max"] for r in m1_records]),
        "auroc_qa_c0_max": compute_auroc(y_true, [r["neg_qa_c0_max"] for r in m1_records]),
        "best_f1_qa_matched": best_f1_threshold(y_true, [r["neg_qa_matched_max"] for r in m1_records]),
    }

    arms_list = ("native_a0.5", "native_a0.7", "native_a0.85", "frontier50_a0.5", "frontier50_a0.7", "frontier50_a0.85", "frontier100_a0.7")
    m2_summary: dict[str, Any] = {
        "missing_gold_questions": len(m2_records),
        "arms": {},
    }
    for arm in arms_list:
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
        "alt_mechanism1_reranker_gate": m1_summary,
        "alt_mechanism2_frontier_ppr": m2_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["two_wiki", "hotpotqa", "musique"])
    parser.add_argument("--index-root", type=Path, default=SHARED / "02_indexs_seed43")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:9999/v1")
    parser.add_argument("--llm-model", default="Qwen3.5-9B-AWQ-4bit")
    parser.add_argument("--reranker-url", default="http://127.0.0.1:12002/v1/score")
    parser.add_argument("--out", type=Path, default=OUTPUT / "rag2026-falsification" / "summary_alternatives.json")
    args = parser.parse_args()

    results = {}
    for ds in args.datasets:
        print(f"=== Running alternatives verification on {ds} (limit={args.limit}) ===", flush=True)
        results[ds] = run_dataset_alternatives(ds, args.index_root, args.limit, args.llm_base_url, args.llm_model, args.reranker_url)
        atomic(args.out, results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
