"""Stage the seed=43 replication batch for the S2G-RAG baseline repository.

The archived S2G-RAG control run consumed the seed=42 projection of the three
benchmarks (`expected_documents: 9819/6375/11515`). To run the same untouched
pipeline on the disjoint seed=43 batch, that repository's `experiment/shared`
must hold the seed=43 questions and their context projection in exactly the
layout `s2g_support.common.input_paths` expects:

    shared/00_1000_query/<name>.jsonl              full records (hotpotqa/two_wiki/musique)
    shared/00_1000_query/<key>/runtime.jsonl       id+question only (key: hotpotqa/2wiki/musique)
    shared/01_corpora/<key>/passages.jsonl         one row per unique (title, text)

Passage ids are a deterministic sha256 of the `title\\ntext` document form the
retriever indexes; the pipeline only needs stable, unique ids that match the
official-evidence (title, text) lookup.
"""
import argparse
import hashlib
import json
from pathlib import Path

DATASETS = (('hotpotqa', 'hotpotqa'), ('2wiki', 'two_wiki'), ('musique', 'musique'))


def passage_id(title, text):
    return hashlib.sha256(f'{title}\n{text}'.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True, help='seed=43 query directory with <name>.jsonl')
    ap.add_argument('--shared', type=Path, required=True, help='S2G experiment/shared directory to populate')
    a = ap.parse_args()

    counts = {}
    for key, name in DATASETS:
        rows = [json.loads(line) for line in (a.source / f'{name}.jsonl').read_text().splitlines() if line.strip()]
        assert len(rows) == 1000, (name, len(rows))

        (a.shared / '00_1000_query').mkdir(parents=True, exist_ok=True)
        (a.shared / '00_1000_query' / f'{name}.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')

        runtime_dir = a.shared / '00_1000_query' / key
        runtime_dir.mkdir(parents=True, exist_ok=True)
        (runtime_dir / 'runtime.jsonl').write_text(
            ''.join(json.dumps({'id': r['id'], 'question': r['question']}, ensure_ascii=False) + '\n'
                    for r in rows), encoding='utf-8')

        seen = {}
        for row in rows:
            for context in row['contexts']:
                title = str(context['title']).strip()
                text = str(context['text']).strip()
                seen.setdefault((title, text), passage_id(title, text))
        corpus_dir = a.shared / '01_corpora' / key
        corpus_dir.mkdir(parents=True, exist_ok=True)
        payload = ''.join(json.dumps({'id': seen[(t, x)], 'title': t, 'text': x}, ensure_ascii=False) + '\n'
                          for (t, x) in seen)
        (corpus_dir / 'passages.jsonl').write_text(payload, encoding='utf-8')
        counts[key] = len(seen)

        gold_src = a.source / f'{name}.official_gold_evidence.jsonl'
        if gold_src.exists():
            (a.shared / '00_1000_query' / f'{name}.official_gold_evidence.jsonl').write_text(
                gold_src.read_text(), encoding='utf-8')
    print(json.dumps(counts, indent=2))
    print('expected_documents for s2g_reproduction.yaml:', counts)


if __name__ == '__main__':
    main()
