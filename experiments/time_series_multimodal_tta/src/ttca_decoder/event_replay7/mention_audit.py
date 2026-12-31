"""Retrospective literal coverage check only. Never used for retrieval, rewards or decisions."""
from collections import Counter
from pathlib import Path
import re
from replay_data import OUT, SEEDS, TASKS, FROZEN, ArgumentParser, read, publish, sha, table
from replay_archive import archive, MANIFEST
from replay_retrieve import actions_path, requests_path
from replay_plan import AUTOMATIC, TARGET, INIT, ALT, MAIN, SHUFFLE
from write_direct import FRESH, EXTRA_FREEZE, S
from read_direct import PATH
from replay_score import DONE

OUTPUT = OUT / 'diagnosis'
ARMS = (AUTOMATIC, TARGET, INIT, ALT, MAIN, SHUFFLE, FRESH)


def inspect(task, expression, source, examples):
    pattern = re.compile(expression, re.IGNORECASE)
    docs = source['docs']
    eligible, seen, candidates = [], set(), set()
    for requests, primary, generated in examples:
        if primary['task'] != task:
            continue
        uid = requests['id']
        v = source['views'][uid]
        assert uid == generated['id'] == primary['id'] and uid not in seen
        assert v['part'] == S and v['task'] == task
        assert primary['cut'] == v['cut'] == generated['cut']
        seen.add(uid)
        candidates.update(v['items'])
        eligible.append((v, requests, primary, generated))
    match = {u for u in candidates if pattern.search(docs[u]['title']+' '+docs[u]['body'])}
    total = {arm: Counter() for arm in ARMS}
    matched_dates = 0
    for v, requests, primary, generated in eligible:
        available = bool(match.intersection(v['items']))
        matched_dates += int(available)
        for index in range(len(SEEDS)):
            for arm in ARMS:
                if arm == FRESH:
                    hit = generated['hits'][str(index)]
                else:
                    tag = requests['choices'][arm][index] if arm in (MAIN, SHUFFLE) else arm
                    hit = primary['hits'][tag]
                acc = total[arm]
                acc['assigned'] += 1
                key = hit['article']
                if not key:
                    continue
                assert key in v['items'] and docs[key]['ts'] == hit['published'] < v['cut']
                acc['read'] += 1
                if key not in match:
                    continue
                acc['matched_article'] += 1
                doc = docs[key]
                start, end = doc['ranges'][hit['passage']]
                title_hit = bool(pattern.search(doc['title']))
                body_hit = bool(pattern.search(doc['body'][start:end]))
                acc['matched_title'] += int(title_hit)
                acc['matched_passage'] += int(body_hit)
                acc['matched_visible'] += int(title_hit or body_hit)
    for arm, cnt in total.items():
        assert cnt['assigned'] == len(seen)*len(SEEDS)
        assert cnt['matched_visible'] <= cnt['matched_article'] <= matched_dates*len(SEEDS)
        yield dict(task=task, arm=arm, pattern=expression, dates=len(seen), dates_with_match=matched_dates,
                   available_articles=len(candidates), articles_with_match=len(match),
                   **{field:cnt[field] for field in ('assigned','read','matched_article','matched_title',
                                                    'matched_passage','matched_visible')})


def run(terms):
    assert len(terms) == len(TASKS) and set(dict(terms)) == set(TASKS)
    spec = dict(terms)
    log = read(DONE)
    assert log['training_only'] and not log['original_test_accessed']
    assert log['freeze'] == sha(FROZEN) and log['extra_freeze'] == sha(EXTRA_FREEZE)
    record = read(FROZEN)['spec']
    assert record['actions'] == sha(actions_path(S)) and record['lookup'] == sha(requests_path(S))
    assert read(EXTRA_FREEZE)['spec']['search'] == sha(PATH)
    examples = list(zip(read(actions_path(S))['rows'], read(requests_path(S))['rows'],
                        read(PATH)['rows'], strict=True))
    db = archive()
    assert len(examples) == log['positions']
    records = [r for t in TASKS for r in inspect(t, spec[t], db, examples)]
    assert sum(r['dates'] for r in records if r['arm'] == MAIN) == log['positions']
    checksum = table(OUTPUT / 'mentions.csv', records)
    publish(OUTPUT / 'mentions.json', dict(code=sha(Path(__file__)), scores=sha(DONE), archive=sha(MANIFEST),
            terms=spec, result=checksum, descriptive_only=True, targets_read=False))
    for row in records:
        if row['arm'] == MAIN:
            print(row['task'], row['dates_with_match'], '/', row['dates'], 'dates with candidate mentions')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--term', nargs=2, action='append', required=True, metavar=('TASK', 'PATTERN'))
    run(cli.parse_args().term)
