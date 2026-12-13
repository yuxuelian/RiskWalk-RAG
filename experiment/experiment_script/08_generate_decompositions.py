"""Offline, Gold-blind sub-question chain generation for a frozen question set.

Every question in the runtime file is decomposed once by the unified local model
before any arm runs, so all arms and all comparison conditions share the exact
same ``S(q)``. Results are written into the writable ``--cache-source`` JSONL
copy using the audited ``LazyPlans`` code path (same prompt, same validation,
same metadata), so a later runner reuses them with zero online LLM calls.

The script never reads Gold and never retrieves.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path

from common import OUTPUT, atomic


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['hotpotqa', 'two_wiki', 'musique'], required=True)
    ap.add_argument('--runtime', type=Path, required=True)
    ap.add_argument('--cache-source', type=Path, required=True)
    ap.add_argument('--common-config', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--repair-restated-tail', action='store_true',
                    help='drop a trailing subquestion that only restates the original question '
                         '(explicitly forbidden by the frozen prompt) when the model emits >4 steps')
    ap.add_argument('--retry-failed', action='store_true',
                    help='move failed attempt checkpoints of still-unplanned IDs to superseded/ and retry them')
    a = ap.parse_args()

    rows = [json.loads(line) for line in a.runtime.read_text().splitlines() if line.strip()]
    assert rows and all(set(r) == {'id', 'question'} for r in rows)
    assert len({r['id'] for r in rows}) == len(rows)

    if not a.cache_source.exists():
        a.cache_source.parent.mkdir(parents=True, exist_ok=True)
        a.cache_source.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows),
                                  encoding='utf-8')
    else:
        stored = [json.loads(line) for line in a.cache_source.read_text().splitlines() if line.strip()]
        assert [r['id'] for r in stored] == [r['id'] for r in rows], 'cache source order changed'
        assert all(s['question'] == r['question'] for s, r in zip(stored, rows)), 'cache source question changed'

    cfg = {'dataset': a.dataset, 'native_cache_source': str(a.cache_source),
           'common_config': str(a.common_config)}
    from shared_cache import LazyPlans
    plans = LazyPlans(cfg, OUTPUT)
    if a.retry_failed:
        import hashlib
        import shutil
        missing = [r['id'] for r in plans.store.rows if not r.get('decomposed_questions')]
        moved = 0
        for qid in missing:
            key = hashlib.sha256(str(qid).encode()).hexdigest()
            cache = OUTPUT / 'shared-decomposition' / plans.store.path.stem / key
            if not cache.is_dir():
                continue
            superseded = cache / 'superseded'
            superseded.mkdir(exist_ok=True)
            for path in sorted(cache.glob('attempt-*.json')):
                shutil.move(str(path), str(superseded / f'{len(list(superseded.glob("*.json")))}-{path.name}'))
                moved += 1
        print(json.dumps({'retry_failed': len(missing), 'moved_attempts': moved}), flush=True)

    def repair(qid, question):
        """Contract-specific repair for a reply that repeats the original question as a step."""
        import hashlib
        from decomposition_prompt import decomposition_messages
        key = hashlib.sha256(str(qid).encode()).hexdigest()
        cache = OUTPUT / 'shared-decomposition' / plans.store.path.stem / key
        for path in sorted(list(cache.glob('attempt-*.json')) + list(cache.glob('superseded/*.json'))):
            entry = json.loads(path.read_text())
            if entry.get('question') != question or entry.get('prompt_sha256') != plans.prompt_hash:
                continue
            raw = entry.get('raw') or ''
            try:
                sub = json.loads(raw[raw.find('{'):raw.rfind('}') + 1])['subquestions']
            except (ValueError, KeyError):
                continue
            if not isinstance(sub, list) or len(sub) <= 4:
                continue
            import re
            norm = lambda t: set(re.sub(r'[^a-z0-9 ]', ' ', str(t).lower()).split())
            tail = norm(sub[-1])
            restated = bool(tail) and len(tail & norm(question)) / len(tail) >= 0.8
            candidate = sub[:-1] if restated else sub[:4]
            if not plans.valid(candidate):
                continue
            entry = dict(entry, status='success', plan=candidate,
                         repair={'rule': 'drop_restated_tail_subquestion', 'dropped': [sub[-1]] if restated else sub[4:],
                                 'original_length': len(sub), 'reason': 'frozen prompt forbids restating the original question as a subquestion'},
                         prompt_sha256=plans.prompt_hash)
            (cache / 'repaired.json').write_text(json.dumps(entry, ensure_ascii=False, indent=2) + '\n')
            plans.save(qid, candidate, entry)
            return candidate, entry['repair']
        return None, None

    def one(row):
        plans.bind_id(row['id'])
        plan = plans.get(row['question'])
        events = getattr(plans.local, 'events', {})
        return row['id'], plan, events

    done, failed = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(one, row): row['id'] for row in rows}
        for future in concurrent.futures.as_completed(futures):
            qid = futures[future]
            try:
                _, plan, events = future.result()
                done[qid] = plan
                failed.pop(qid, None)
                if len(done) % 100 == 0:
                    print(json.dumps({'dataset': a.dataset, 'planned': len(done), 'of': len(rows)}), flush=True)
            except Exception as error:  # noqa: BLE001 - reported per ID
                failed[qid] = f'{type(error).__name__}: {error}'
    repaired = {}
    if a.repair_restated_tail and failed:
        rows_by_id = {r['id']: r['question'] for r in rows}
        for qid in list(failed):
            plan, note = repair(qid, rows_by_id[qid])
            if plan is not None:
                done[qid] = plan
                repaired[qid] = note
                failed.pop(qid)
    report = {'dataset': a.dataset, 'repaired_restated_tail': repaired, 'runtime': str(a.runtime.resolve()),
              'cache_source': str(a.cache_source.resolve()), 'requested': len(rows),
              'planned': len(done), 'failed': failed,
              'plan_lengths': {str(n): sum(1 for v in done.values() if len(v) == n) for n in range(1, 5)}}
    out = OUTPUT / 'decomposition-reports' / f'{a.dataset}.json'
    atomic(out, report)
    print(json.dumps({k: report[k] for k in ('dataset', 'requested', 'planned', 'plan_lengths')}))
    if failed:
        raise SystemExit(f'{len(failed)} questions failed decomposition; inspect {out}')


if __name__ == '__main__':
    main()
