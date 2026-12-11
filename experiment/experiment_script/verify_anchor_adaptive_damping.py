"""Paired 100-question end-to-end ablation on seed43 MuSiQue:
  Arm A: Native5 HippoRAG2 (alpha=0.5)
  Arm B: Standard black-box bridge repair (text seed, alpha=0.5, +3 unseen docs)
  Arm C: Breakpoint-Anchored + Adaptive-Damping PPR (explicit e_known in reset_prob, alpha=0.70, +3 unseen docs)

Also logs retrieval Hit@3/@10/@30 & MRR for alpha in {0.50, 0.65, 0.70, 0.75} on the exact
same bridge queries. Strictly Gold-isolated during retrieval/bridge/QA; Gold used only post-hoc.
"""
from __future__ import annotations

import argparse
import json
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from common import OUTPUT, SHARED, atomic
from verify_rag_2026_falsification import (
    build_transition_matrix,
    doc_title,
    exact_match,
    load_gold_titles,
    load_questions_and_answers,
    power_ppr,
)


def _norm(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def f1_score(pred: str, golds: list[str]) -> float:
    p_toks = _norm(pred).split()
    best = 0.0
    for g in golds:
        g_toks = _norm(g).split()
        if not p_toks and not g_toks:
            return 1.0
        if not p_toks or not g_toks:
            continue
        common = Counter(p_toks) & Counter(g_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(p_toks)
        rec = num_same / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def extract_bridge_anchor(client: httpx.Client, llm_url: str, llm_model: str, question: str, c0_docs: list[str]) -> tuple[str, str]:
    """Gold-blind single-call bridge solver: returns (bridge_entity, bridge_query)."""
    ctx_block = "\n\n".join(f"[{i+1}] {d[:600]}" for i, d in enumerate(c0_docs))
    prompt = (
        "You are solving a multi-hop question, but the current passages are missing a needed bridge passage.\n"
        f"Question: {question}\n\n"
        f"Current Passages:\n{ctx_block}\n\n"
        "Identify:\n"
        "1. bridge_entity: the single most important intermediate entity already mentioned in the question or passages that links to the missing fact (short noun phrase, no explanation).\n"
        "2. bridge_query: a concise follow-up search query using bridge_entity to retrieve the missing fact.\n"
        'Respond strictly in JSON: {"bridge_entity": "...", "bridge_query": "..."}'
    )
    resp = client.post(
        f"{llm_url.rstrip('/')}/chat/completions",
        json={
            "model": llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 128,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    try:
        obj = json.loads(content)
        ent = str(obj.get("bridge_entity", "")).strip()
        qry = str(obj.get("bridge_query", "")).strip() or question
        return ent, qry
    except Exception:
        return "", question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="musique")
    parser.add_argument("--index-root", type=Path, default=SHARED / "02_indexs_seed43")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:9999/v1")
    parser.add_argument("--llm-model", default="Qwen3.5-9B-AWQ-4bit")
    parser.add_argument("--anchor-weight", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=OUTPUT / "rag2026-falsification" / "anchor_adaptive_damping_musique.json")
    args = parser.parse_args()

    from hipporag import HippoRAG
    from hipporag.egr_gate import decide
    from hipporag.utils.config_utils import BaseConfig
    from hipporag.utils.misc_utils import QuerySolution, compute_mdhash_id

    index_dir = (args.index_root / args.dataset).resolve()
    cfg = BaseConfig(
        dataset=args.dataset,
        save_dir=str(index_dir),
        llm_name=args.llm_model,
        llm_base_url=args.llm_base_url,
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
        llm_cache_dir=str(OUTPUT / "rag2026-falsification" / "llm_cache" / args.dataset),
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
    rows = load_questions_and_answers(args.dataset, args.limit)
    gold_titles_map = load_gold_titles(args.dataset)

    t0 = time.time()
    records = []

    with httpx.Client() as client:
        for idx, row in enumerate(rows):
            qid = row["id"]
            q = row["question"]
            golds = row["answers"]
            gold_titles = gold_titles_map.get(qid, set())

            # 1) Initial Native5 retrieval + QA
            qfs = rag.get_fact_scores(q)
            tk_idx, tk_facts, _ = rag.rerank_facts(q, qfs)
            if not tk_facts:
                top30, _ = rag.dense_passage_retrieval(q)
                top5 = top30[:5]
            else:
                ppr_ids, _ = rag.graph_search_with_fact_entities(
                    query=q,
                    link_top_k=cfg.linking_top_k,
                    query_fact_scores=qfs,
                    top_k_facts=tk_facts,
                    top_k_fact_indices=tk_idx,
                    passage_node_weight=cfg.passage_node_weight,
                )
                top5 = ppr_ids[:5]

            c0_keys = {rag.passage_node_keys[int(d)] for d in top5}
            c0_docs = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[int(d)])["content"] for d in top5]
            c0_titles = {doc_title(t) for t in c0_docs}

            sol0 = QuerySolution(question=q, docs=list(c0_docs))
            ans0_sol, _, _ = rag._native_qa([sol0])
            a0 = ans0_sol[0].answer
            gate = decide(q, a0, c0_docs)

            em_native = int(exact_match(a0, golds))
            f1_native = f1_score(a0, golds)

            rec: dict[str, Any] = {
                "id": qid,
                "gate_triggered": gate.route_to_repair,
                "em_native": em_native,
                "f1_native": f1_native,
                "em_base_a0.5": em_native,
                "f1_base_a0.5": f1_native,
                "em_anchor_a0.7": em_native,
                "f1_anchor_a0.7": f1_native,
                "anchor_matched_in_graph": False,
                "retrieval": None,
            }

            if gate.route_to_repair:
                bridge_ent, bridge_q = extract_bridge_anchor(client, args.llm_base_url, args.llm_model, q, c0_docs)
                # Build bridge reset_prob from bridge_q
                bfs = rag.get_fact_scores(bridge_q)
                btk_idx, btk_facts, _ = rag.rerank_facts(bridge_q, bfs)
                if not btk_facts:
                    bdpr_ids, _ = rag.dense_passage_retrieval(bridge_q)
                    base_unseen = [int(p) for p in bdpr_ids if rag.passage_node_keys[int(p)] not in c0_keys]
                    anchor_unseen = base_unseen
                    ret_eval = None
                else:
                    _, _, b_reset = rag.graph_search_with_fact_entities(
                        query=bridge_q,
                        link_top_k=cfg.linking_top_k,
                        query_fact_scores=bfs,
                        top_k_facts=btk_facts,
                        top_k_fact_indices=btk_idx,
                        passage_node_weight=cfg.passage_node_weight,
                        return_reset_prob=True,
                    )
                    b_norm = b_reset / (float(b_reset.sum()) + 1e-12)

                    # Inject explicit breakpoint entity e_known if present in graph
                    ent_key = compute_mdhash_id(content=bridge_ent.lower(), prefix="entity-") if bridge_ent else ""
                    anchor_vidx = rag.node_name_to_vertex_idx.get(ent_key, None) if ent_key else None
                    if anchor_vidx is not None:
                        rec["anchor_matched_in_graph"] = True
                        v_anchor = np.zeros_like(b_norm)
                        v_anchor[anchor_vidx] = 1.0
                        w = float(args.anchor_weight)
                        b_anchored = (1.0 - w) * b_norm + w * v_anchor
                    else:
                        b_anchored = b_norm

                    def rank_unseen(pi_vec: np.ndarray) -> list[int]:
                        order = np.argsort(pi_vec[passage_idxs])[::-1]
                        return [int(p) for p in order if rag.passage_node_keys[int(p)] not in c0_keys]

                    pi_base_05 = power_ppr(P_full_T, b_norm, alpha=0.5)
                    pi_anc_065 = power_ppr(P_full_T, b_anchored, alpha=0.65)
                    pi_anc_070 = power_ppr(P_full_T, b_anchored, alpha=0.70)
                    pi_anc_075 = power_ppr(P_full_T, b_anchored, alpha=0.75)

                    base_unseen = rank_unseen(pi_base_05)
                    anchor_unseen = rank_unseen(pi_anc_070)

                    # Post-hoc retrieval eval against missing gold titles
                    missing_gold_titles = gold_titles - c0_titles
                    if missing_gold_titles:
                        mg_pos = {
                            pos for pos, pk in enumerate(rag.passage_node_keys)
                            if pk not in c0_keys and doc_title(rag.chunk_embedding_store.get_row(pk)["content"]) in missing_gold_titles
                        }
                        if mg_pos:
                            ret_eval = {}
                            for name, pi_v in (
                                ("base_a0.5", pi_base_05),
                                ("anchor_a0.65", pi_anc_065),
                                ("anchor_a0.70", pi_anc_070),
                                ("anchor_a0.75", pi_anc_075),
                            ):
                                u = rank_unseen(pi_v)
                                ret_eval[name] = {
                                    "hit3": int(bool(set(u[:3]) & mg_pos)),
                                    "hit10": int(bool(set(u[:10]) & mg_pos)),
                                    "hit30": int(bool(set(u[:30]) & mg_pos)),
                                }
                        else:
                            ret_eval = None
                    else:
                        ret_eval = None

                rec["retrieval"] = ret_eval

                # Arm B QA: C0 + top-3 unseen from base_a0.5
                extra_b = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[p])["content"] for p in base_unseen[:3]]
                sol_b = QuerySolution(question=q, docs=list(c0_docs) + extra_b)
                ans_b, _, _ = rag._native_qa([sol_b])
                rec["em_base_a0.5"] = int(exact_match(ans_b[0].answer, golds))
                rec["f1_base_a0.5"] = f1_score(ans_b[0].answer, golds)

                # Arm C QA: C0 + top-3 unseen from anchor_a0.70
                extra_c = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[p])["content"] for p in anchor_unseen[:3]]
                if extra_c == extra_b:
                    rec["em_anchor_a0.7"] = rec["em_base_a0.5"]
                    rec["f1_anchor_a0.7"] = rec["f1_base_a0.5"]
                else:
                    sol_c = QuerySolution(question=q, docs=list(c0_docs) + extra_c)
                    ans_c, _, _ = rag._native_qa([sol_c])
                    rec["em_anchor_a0.7"] = int(exact_match(ans_c[0].answer, golds))
                    rec["f1_anchor_a0.7"] = f1_score(ans_c[0].answer, golds)

            records.append(rec)
            if (idx + 1) % 25 == 0:
                print(f"[{args.dataset}] {idx+1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    triggered = [r for r in records if r["gate_triggered"]]
    ret_rows = [r["retrieval"] for r in records if r["retrieval"] is not None]
    wins_c_vs_b = sum(1 for r in records if r["em_anchor_a0.7"] > r["em_base_a0.5"])
    losses_c_vs_b = sum(1 for r in records if r["em_anchor_a0.7"] < r["em_base_a0.5"])

    summary = {
        "dataset": args.dataset,
        "limit": args.limit,
        "elapsed_s": round(time.time() - t0, 2),
        "gate_triggered_count": len(triggered),
        "anchor_matched_rate": float(np.mean([r["anchor_matched_in_graph"] for r in triggered])) if triggered else 0.0,
        "end_to_end_100q": {
            "native5_em": float(np.mean([r["em_native"] for r in records])),
            "native5_f1": float(np.mean([r["f1_native"] for r in records])),
            "repair_base_a0.5_em": float(np.mean([r["em_base_a0.5"] for r in records])),
            "repair_base_a0.5_f1": float(np.mean([r["f1_base_a0.5"] for r in records])),
            "repair_anchor_a0.7_em": float(np.mean([r["em_anchor_a0.7"] for r in records])),
            "repair_anchor_a0.7_f1": float(np.mean([r["f1_anchor_a0.7"] for r in records])),
            "paired_anchor_vs_base_wins": wins_c_vs_b,
            "paired_anchor_vs_base_losses": losses_c_vs_b,
        },
        "bridge_retrieval_missing_gold_n": len(ret_rows),
        "bridge_retrieval": {
            name: {
                "hit3": float(np.mean([rr[name]["hit3"] for rr in ret_rows])),
                "hit10": float(np.mean([rr[name]["hit10"] for rr in ret_rows])),
                "hit30": float(np.mean([rr[name]["hit30"] for rr in ret_rows])),
            }
            for name in ("base_a0.5", "anchor_a0.65", "anchor_a0.70", "anchor_a0.75")
        } if ret_rows else {},
    }
    atomic(args.out, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
