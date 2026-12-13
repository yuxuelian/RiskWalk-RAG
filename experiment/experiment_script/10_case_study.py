"""Pick and export one complete post-hoc repair trace for the case-study table.

Selection is deterministic and Gold-side only for choosing the example: the
initial answer must be wrong, the gate must have routed the item, at least one
bridge round must recover a supporting passage, and the final answer must be
correct. The trace itself is read verbatim from the run log; nothing is
paraphrased or recomputed.
"""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

from common import OUTPUT, SHARED, atomic


def norm(s):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', str(s).lower()).split())


def em(pred, answers):
    return int(any(norm(pred) == norm(a) for a in answers))


def chunk_id(content):
    return 'chunk-' + hashlib.md5(content.encode()).hexdigest()


def load_passages(shared_root, dataset):
    path = Path(shared_root) / '01_corpora' / dataset / 'corpus.jsonl'
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            content = json.loads(line)['content']
            out[chunk_id(content)] = content
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', default='seed42-main')
    ap.add_argument('--dataset', default='musique')
    ap.add_argument('--arm', default='dense-egr')
    ap.add_argument('--shared', default=str(Path(SHARED)))
    ap.add_argument('--out', default=None)
    ap.add_argument('--plan-source', default=None,
                    help='writable cache-source JSONL holding S(q); defaults to <shared>/cache-source/<dataset>.jsonl')
    a = ap.parse_args()

    run_dir = OUTPUT / a.name / a.dataset / a.arm / 'full'
    gold = {}
    gold_path = Path(a.shared) / '00_1000_query' / f'{a.dataset}.official_gold_evidence.jsonl'
    for row in map(json.loads, gold_path.read_text().splitlines()):
        evidence = row['gold_evidence']['evidence']
        gold[row['id']] = {'answers': row['answers'],
                           'ids': {chunk_id(v['title'] + '\n' + v['text']) for v in evidence}}
    passages = load_passages(a.shared, a.dataset)

    candidates = []
    for path in sorted((run_dir / 'items').glob('*.json')):
        item = json.loads(path.read_text())
        meta = item.get('metadata') or {}
        if not meta.get('egr_chain_called'):
            continue
        true = gold[item['id']]
        if em(meta.get('native_answer') or '', true['answers']):
            continue
        if not em(item['answer'], true['answers']):
            continue
        trace = (meta.get('egr') or {})
        events = trace.get('events') or []
        retrievals = [e for e in events if e.get('kind') == 'retrieval']
        hit = [e for e in retrievals if set(e['attempt']['new_context_ids']) & true['ids']]
        if not hit:
            continue
        candidates.append((len(hit), len(retrievals), item, events, trace))

    if not candidates:
        raise SystemExit(f'no qualifying case in {run_dir}')
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]['id']))
    _, _, item, events, trace = candidates[0]
    meta = item['metadata']
    first_retrieval = next(e for e in events if e.get('kind') == 'retrieval')
    attempt = first_retrieval['attempt']
    joint = [e for e in events if e.get('kind') == 'joint_response']
    steps = joint[0]['result']['steps'] if joint else []
    change = [e for e in events if e.get('kind') == 'answer_consistency_check']
    recovered = {cid: passages.get(cid) for cid in attempt['new_context_ids']}
    gold_ids = gold[item['id']]['ids']
    key_sentence = None
    for cid, text in recovered.items():
        if cid in gold_ids and text:
            body = text.split('\n', 1)[1] if '\n' in text else text
            sentences = [s for s in re.split(r'(?<=[.!?])\s+', body) if s.strip()]
            key_sentence = sentences[0] if sentences else body[:300]
            break
    case = {
        'dataset': a.dataset, 'arm': a.arm, 'id': item['id'],
        'question': item['question'],
        'gold_answers': gold[item['id']]['answers'],
        'gold_passage_titles': sorted({passages.get(cid, '').split('\n')[0] for cid in gold_ids}),
        'initial_answer': meta.get('native_answer'),
        'gate': meta.get('egr_gate'),

        'chain_steps': steps,
        'breakpoint': attempt,
        'recovered_passage': key_sentence,
        'recovered_passage_ids': attempt['new_context_ids'],
        'recovered_passage_in_gold': sorted(set(attempt['new_context_ids']) & gold_ids),
        'rescue_rounds': trace.get('rescue_rounds'),
        'chain_status': trace.get('status'),
        'verifier_before_after': change,
        'final_answer': item['answer'],
        'final_k': len(item['context_ids']),
    }
    plan_path = Path(a.plan_source) if a.plan_source else Path(a.shared) / 'cache-source' / f'{a.dataset}.jsonl'
    plan_rows = [json.loads(line) for line in plan_path.read_text().splitlines() if line.strip()]
    case['sub_questions'] = next(r.get('decomposed_questions') for r in plan_rows if r['id'] == item['id'])
    out = Path(a.out) if a.out else OUTPUT / 'analysis' / a.name / f'case-study-{a.dataset}.json'
    atomic(out, case)
    print(json.dumps({k: v for k, v in case.items() if k != 'chain_steps'}, ensure_ascii=False, indent=2)[:4000])
    print('candidates:', len(candidates))
    print('out:', out)


if __name__ == '__main__':
    main()
