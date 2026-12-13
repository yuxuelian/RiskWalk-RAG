"""Score a baseline run directory that was produced outside this runner.

The aligned SDRAG / S2G-RAG adaptations write per-question ``items/<sha256(id)>.json``
records with ``answer`` and ``context_ids``. Their bundled offline scorers embed
absolute paths from a worktree that no longer exists, so this script reproduces the
same metric definitions (identical normalisation to ``05_score_run.py``) against the
official evidence sidecar of the batch that was actually run.

Usage:
  python 12_score_external_run.py --run-dir <dir with items/> --dataset musique \
      --gold experiment/shared/00_1000_query/musique.official_gold_evidence.jsonl \
      --name seed43-rep --condition sdrag
"""
import argparse
import collections
import hashlib
import json
import re
import statistics
from pathlib import Path

from common import OUTPUT, atomic


def norm(s):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', str(s).lower()).split())


def tokens(s):
    return norm(s).split()


def em(pred, answers):
    return int(any(norm(pred) == norm(a) for a in answers))


def f1(pred, answers):
    p = tokens(pred)
    if not p:
        return 0.0
    best = 0.0
    for answer in answers:
        a = tokens(answer)
        overlap = sum((collections.Counter(p) & collections.Counter(a)).values())
        best = max(best, 0.0 if not overlap else 2 * overlap / (len(p) + len(a)))
    return best


def normalise_key(key):
    """Some runners label a passage with its content ('chunk-<title\ntext>')."""
    key = str(key)
    if key.startswith('chunk-') and len(key) > 64:
        return 'chunk-' + hashlib.md5(key[6:].encode()).hexdigest()
    return key


def chunk_id(title, text):
    return 'chunk-' + hashlib.md5((title + '\n' + text).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--gold', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--condition', required=True)
    ap.add_argument('--passage-ids', type=Path, default=None,
                    help='JSONL with id/title/text of the runner\'s own passage ids; maps them to corpus chunk ids')
    a = ap.parse_args()

    gold = {}
    for row in map(json.loads, a.gold.read_text().splitlines()):
        gold[row['id']] = {'answers': row['answers'],
                           'ids': {chunk_id(v['title'], v['text']) for v in row['gold_evidence']['evidence']}}
    external_map = {}
    if a.passage_ids is not None:
        for row in map(json.loads, a.passage_ids.read_text().splitlines()):
            external_map[row['id']] = chunk_id(str(row['title']).strip(), str(row['text']).strip())
    items = [json.loads(p.read_text()) for p in sorted((a.run_dir / 'items').glob('*.json'))]
    assert items, f'no items under {a.run_dir}'
    sample_keys = [k for it in items[:50]
                   for k in next((it[f] for f in ('context_ids', 'qa_context_keys', 'retrieved_passage_keys', 'contexts') if f in it), [])]
    chunk_id_space = bool(sample_keys) and all(
        (external_map.get(k, normalise_key(k)) or '').startswith('chunk-') for k in sample_keys)
    rows = []
    for item in items:
        true = gold[item['id']]
        # The aligned baseline runners name the delivered passage ids differently.
        for field in ('context_ids', 'qa_context_keys', 'retrieved_passage_keys', 'contexts'):
            if field in item:
                final = {external_map.get(k, normalise_key(k)) for k in item[field]}
                break
        else:
            raise KeyError(f'no passage-id field in {sorted(item)}')
        prediction = item.get('answer', item.get('final_answer', ''))
        rows.append({'id': item['id'], 'em': em(prediction, true['answers']),
                     'f1': f1(prediction, true['answers']),
                     'final_recall': (len(true['ids'] & final) / len(true['ids'])) if chunk_id_space else None,
                     'final_complete': int(true['ids'] <= final) if chunk_id_space else None,
                     'k_final': len(final)})
    mean = lambda key: statistics.mean(r[key] for r in rows)
    summary = {'dataset': a.dataset, 'condition': a.condition, 'n': len(rows),
               'em': 100 * mean('em'), 'f1': 100 * mean('f1'),
               'r_match': (100 * mean('final_recall')) if chunk_id_space else None,
               'ar_match': (100 * mean('final_complete')) if chunk_id_space else None,
               'evidence_id_space': 'corpus_chunk_ids' if chunk_id_space else 'runner_specific_keys',
               'k_mean': mean('k_final'),
               'llm_calls_per_q': None}
    manifest_path = a.run_dir / 'run-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        cost = manifest.get('cost_totals') or {}
        for key in ('llm', 'embedding', 'reranker'):
            block = cost.get(key)
            if isinstance(block, dict):
                for field, value in block.items():
                    summary[f'{key}_{field}_per_q'] = value / len(rows)
    out = OUTPUT / 'analysis' / a.name / f'{a.condition}-{a.dataset}.json'
    atomic(out, summary)
    (out.parent / f'{a.condition}-{a.dataset}.per-question.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('written:', out)


if __name__ == '__main__':
    main()
