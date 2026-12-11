"""Path A Diagnostics:
  1) Three-dataset Semantic Gate Recall vs Strict EM Gate Recall (reusing seed43 100q cache).
  2) MuSiQue repair failure pool 5-bucket anatomy on seed43 100q.

Uses local Qwen3.5-9B-AWQ-4bit (http://127.0.0.1:9999/v1) for strict semantic equivalence
judging ONLY post-hoc on already-generated answers.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from common import OUTPUT, SHARED, atomic
from verify_rag_2026_falsification import (
    doc_title,
    exact_match,
    load_gold_titles,
    load_questions_and_answers,
)
from verify_anchor_adaptive_damping import extract_bridge_anchor


def judge_semantic_equiv(client: httpx.Client, llm_url: str, llm_model: str, question: str, pred: str, golds: list[str]) -> tuple[bool, str]:
    prompt = (
        "You are a strict QA evaluator. Decide whether the Predicted Answer is semantically equivalent "
        "to at least one Gold Answer for the given Question.\n"
        "Count as equivalent ONLY if it refers to the exact same entity, date, number, or fact "
        "(e.g., 'Margaret Thatcher' == 'Prime Minister Margaret Thatcher', 'Miles Davis' == 'Miles Dewey Davis III', "
        "'India' == 'Indian', '3,500,000' == 'around 3,500,000.').\n"
        "Count as NOT equivalent if it is a different entity, wrong yes/no polarity, too vague/generic "
        "(e.g., 'A coal mining town' vs 'Coalwood'), or factually wrong.\n\n"
        f"Question: {question}\n"
        f"Predicted Answer: {pred}\n"
        f"Gold Answers: {json.dumps(golds, ensure_ascii=False)}\n\n"
        'Respond strictly in JSON: {"semantic_equivalent": true/false, "reason": "short reason"}'
    )
    resp = client.post(
        f"{llm_url.rstrip('/')}/chat/completions",
        json={
            "model": llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 96,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    try:
        obj = json.loads(content)
        return bool(obj.get("semantic_equivalent", False)), str(obj.get("reason", ""))
    except Exception:
        return False, "parse_error"


def make_rag(dataset: str, index_root: Path, llm_url: str, llm_model: str):
    from hipporag import HippoRAG
    from hipporag.utils.config_utils import BaseConfig

    index_dir = (index_root / dataset).resolve()
    cfg = BaseConfig(
        dataset=dataset,
        save_dir=str(index_dir),
        llm_name=llm_model,
        llm_base_url=llm_url,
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
    return rag, cfg


def main():
    index_root = SHARED / "02_indexs_seed43"
    llm_url = "http://127.0.0.1:9999/v1"
    llm_model = "Qwen3.5-9B-AWQ-4bit"
    limit = 100

    from hipporag.egr_gate import decide
    from hipporag.utils.misc_utils import QuerySolution

    diag1_out: dict[str, Any] = {}
    diag2_out: dict[str, Any] = {}

    with httpx.Client() as client:
        for ds in ("two_wiki", "hotpotqa", "musique"):
            t0 = time.time()
            rag, cfg = make_rag(ds, index_root, llm_url, llm_model)
            rows = load_questions_and_answers(ds, limit)
            gold_titles_map = load_gold_titles(ds)

            trig_total = 0
            trig_em_wrong = 0
            trig_sem_wrong = 0
            pass_total = 0
            pass_em_wrong = 0
            pass_em_false_neg_format = 0
            pass_true_sem_wrong = 0
            pass_samples = []

            # For MuSiQue Diag 2
            buckets = {"A_em_format_false_wrong": 0, "B_all_gold_in_cfinal_but_wrong": 0, "C_missing_gold_not_in_top30": 0, "D_in_top30_not_in_top3": 0, "E_parse_or_empty_error": 0}
            m2_failed_total = 0

            for r in rows:
                qid = r["id"]
                q = r["question"]
                golds = r["answers"]
                gt = gold_titles_map.get(qid, set())

                qfs = rag.get_fact_scores(q)
                tk_idx, tk_facts, _ = rag.rerank_facts(q, qfs)
                if not tk_facts:
                    top5, _ = rag.dense_passage_retrieval(q)
                    top5 = top5[:5]
                else:
                    ppr_ids, _ = rag.graph_search_with_fact_entities(
                        query=q, link_top_k=5, query_fact_scores=qfs,
                        top_k_facts=tk_facts, top_k_fact_indices=tk_idx,
                        passage_node_weight=cfg.passage_node_weight,
                    )
                    top5 = ppr_ids[:5]

                c0_keys = {rag.passage_node_keys[int(d)] for d in top5}
                c0_docs = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[int(d)])["content"] for d in top5]
                c0_titles = {doc_title(d) for d in c0_docs}
                sol = QuerySolution(question=q, docs=list(c0_docs))
                ans_sol, _, _ = rag._native_qa([sol])
                a0 = str(ans_sol[0].answer).strip()
                gate = decide(q, a0, c0_docs)
                is_em = exact_match(a0, golds)

                if gate.route_to_repair:
                    trig_total += 1
                    if not is_em:
                        trig_em_wrong += 1
                        eq, _ = judge_semantic_equiv(client, llm_url, llm_model, q, a0, golds)
                        if not eq:
                            trig_sem_wrong += 1
                    # Diag 2 on MuSiQue triggered pool
                    if ds == "musique":
                        _, bridge_q = extract_bridge_anchor(client, llm_url, llm_model, q, c0_docs)
                        bfs = rag.get_fact_scores(bridge_q)
                        btk_idx, btk_facts, _ = rag.rerank_facts(bridge_q, bfs)
                        if not btk_facts:
                            b_ids, _ = rag.dense_passage_retrieval(bridge_q)
                        else:
                            b_ids, _ = rag.graph_search_with_fact_entities(
                                query=bridge_q, link_top_k=5, query_fact_scores=bfs,
                                top_k_facts=btk_facts, top_k_fact_indices=btk_idx,
                                passage_node_weight=cfg.passage_node_weight,
                            )
                        unseen = [int(p) for p in b_ids if rag.passage_node_keys[int(p)] not in c0_keys]
                        extra_3 = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[p])["content"] for p in unseen[:3]]
                        cfinal_docs = list(c0_docs) + extra_3
                        cfinal_titles = {doc_title(d) for d in cfinal_docs}
                        top30_titles = {doc_title(rag.chunk_embedding_store.get_row(rag.passage_node_keys[p])["content"]) for p in unseen[:30]}

                        sol_r = QuerySolution(question=q, docs=cfinal_docs)
                        ans_r, _, _ = rag._native_qa([sol_r])
                        a_rep = str(ans_r[0].answer).strip()
                        if not exact_match(a_rep, golds):
                            m2_failed_total += 1
                            if not a_rep or a_rep.lower().startswith("error"):
                                buckets["E_parse_or_empty_error"] += 1
                            else:
                                eq_r, _ = judge_semantic_equiv(client, llm_url, llm_model, q, a_rep, golds)
                                if eq_r:
                                    buckets["A_em_format_false_wrong"] += 1
                                elif gt.issubset(cfinal_titles):
                                    buckets["B_all_gold_in_cfinal_but_wrong"] += 1
                                elif (gt - c0_titles).issubset(top30_titles):
                                    buckets["D_in_top30_not_in_top3"] += 1
                                else:
                                    buckets["C_missing_gold_not_in_top30"] += 1
                else:
                    pass_total += 1
                    if not is_em:
                        pass_em_wrong += 1
                        eq, reason = judge_semantic_equiv(client, llm_url, llm_model, q, a0, golds)
                        if eq:
                            pass_em_false_neg_format += 1
                        else:
                            pass_true_sem_wrong += 1
                        pass_samples.append({
                            "id": qid, "a0": a0, "golds": golds,
                            "semantic_equiv": eq, "reason": reason,
                            "all_gold_in_C0": gt.issubset(c0_titles),
                        })

            strict_em_recall = trig_em_wrong / max(1, trig_em_wrong + pass_em_wrong)
            semantic_recall = trig_sem_wrong / max(1, trig_sem_wrong + pass_true_sem_wrong)
            gate_prec_em = trig_em_wrong / max(1, trig_total)
            gate_prec_sem = trig_sem_wrong / max(1, trig_total)

            diag1_out[ds] = {
                "limit": limit,
                "elapsed_s": round(time.time() - t0, 1),
                "gate_triggered": trig_total,
                "gate_passed": pass_total,
                "pass_em_wrong": pass_em_wrong,
                "pass_em_format_false_wrong": pass_em_false_neg_format,
                "pass_em_format_false_wrong_ratio": round(pass_em_false_neg_format / max(1, pass_em_wrong), 4),
                "pass_true_semantic_wrong": pass_true_sem_wrong,
                "strict_em_gate_recall": round(strict_em_recall, 4),
                "semantic_gate_recall": round(semantic_recall, 4),
                "gate_precision_em": round(gate_prec_em, 4),
                "gate_precision_semantic": round(gate_prec_sem, 4),
            }
            if ds == "musique":
                diag2_out = {
                    "triggered_total": trig_total,
                    "repair_failed_em_total": m2_failed_total,
                    "buckets_count": buckets,
                    "buckets_ratio": {k: round(v / max(1, m2_failed_total), 4) for k, v in buckets.items()},
                }

    out = {"diag1_semantic_gate_recall": diag1_out, "diag2_musique_failure_anatomy": diag2_out}
    out_path = OUTPUT / "rag2026-falsification" / "path_a_diagnostics.json"
    atomic(out_path, out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
