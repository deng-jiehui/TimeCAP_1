"""Trace query variation to actual forecast changes using only immutable forecasts and saved scores."""
import csv
from pathlib import Path
import numpy as np
from replay_data import OUT, TASKS, SEEDS, FROZEN, read, publish, sha, table, ArgumentParser
from replay_feedback import CREDIT
from replay_lora import MODEL_MARK
from replay_plan import BASE, INIT, ALT, MAIN, SHUFFLE, AUTOMATIC, TARGET, ARMS
from replay_retrieve import actions_path
from replay_archive import archive, signature, file_at
from replay_data import SPEC
from collections import defaultdict
from replay_language import simple, CALENDAR
from replay_read import file
from replay_score import DONE, FINAL
from replay_predict import OUTPUT, STRENGTH
from write_direct import FRESH, EXTRA, EXTRA_FREEZE, ADDED, QUERIES, S
from read_direct import PATH, RESPONSES
from joint_replay import check
from check_base import vote


REPORT = OUT / 'diagnosis'
ROUTES = (INIT, ALT, MAIN, SHUFFLE, FRESH, AUTOMATIC, TARGET)
BASELINES = (INIT, AUTOMATIC, TARGET, BASE)
PAIRS = [(a, b) for a in (MAIN, FRESH) for b in BASELINES] + [
    (MAIN, SHUFFLE), (MAIN, ALT), (FRESH, MAIN), (MAIN, 'agent_title'),
    (FRESH, 'generate_title'), (AUTOMATIC, 'auto_title'), (INIT, BASE)]
FIELDS = ('p', 'pred', 'article', 'hash', 'key', 'request', 'status')


def frozen(task):
    result = {}
    ids = None
    for folder, receipt, arms in [(OUTPUT, FROZEN, ARMS), (EXTRA / 'forecasts', EXTRA_FREEZE, ADDED)]:
        path = folder / (task + '.npz')
        assert sha(path) == read(receipt)['files'][task]
        with np.load(path, allow_pickle=False) as bank:
            assert bank['arms'].tolist() == list(arms) and bank['seeds'].tolist() == list(SEEDS)
            if ids is None:
                ids = bank['ids'].tolist()
            assert ids == bank['ids'].tolist()
            columns = {k: bank[k] for k in FIELDS}
            for j, arm in enumerate(arms):
                result[arm] = {k: val[j] for k, val in columns.items()}
                result[arm]['alpha'] = float(bank['weights'][j])
    for source, title in [(MAIN, 'agent_title'), (FRESH, 'generate_title'), (AUTOMATIC, 'auto_title')]:
        for k in ('article', 'hash', 'request', 'status'):
            np.testing.assert_array_equal(result[source][k], result[title][k])
    return ids, result


def inputs():
    meta = check()
    assert meta['methods'] == len(ARMS) + len(ADDED) + 1 and meta['training_only']
    seal = read(EXTRA_FREEZE)
    assert not seal['test'] and seal['spec']['strength'] == sha(STRENGTH)
    assert seal['spec']['reading'] == sha(RESPONSES) and seal['spec']['search'] == sha(PATH)
    assert read(PATH)['spec']['groups'] == sha(QUERIES)
    assert read(RESPONSES)['spec']['main'] == sha(file(S))
    assert read(FROZEN)['spec']['actions'] == sha(actions_path(S))
    initial = read(actions_path(S))['rows']
    generated = read(QUERIES)['rows']
    assert len(initial) == len(generated) == meta['positions']
    entries = {}
    for a, new in zip(initial, generated, strict=True):
        uid = a['id']
        assert uid == new['id'] and uid not in entries
        assert len(new['questions']) == len(SEEDS)
        entries[uid] = a, new
    raw = read(file(S))['raw']
    for k, v in read(RESPONSES)['raw'].items():
        assert raw.setdefault(k, v) == v
    return entries, raw


def request_text(ids, entries, arm, route):
    matrix = np.empty((len(SEEDS), len(ids)), dtype=object)
    for j, uid in enumerate(ids):
        a, item = entries[uid]
        for b in range(len(SEEDS)):
            if arm == FRESH:
                q = item['questions'][b]
                assert uid == q['id']
                tag, status, text = FRESH, q['status'], q['query']
            else:
                tag = a['choices'][arm][b] if arm in (MAIN, SHUFFLE) else arm
                status, text = a['requests'][tag]
            assert tag == route['request'][b, j]
            actual = route['status'][b, j]
            assert actual == status or (status == 'search' and actual == 'empty')
            matrix[b, j] = text if status == 'search' else ''
    return matrix


def compare(a, b):
    """A change in evidence need not cause a change in the majority decision."""
    read_a, read_b = a['key'] != '', b['key'] != ''
    prob = np.any(a['p'] != b['p'], axis=-1)
    diff = a['pred'] != b['pred']
    k = a['p'].shape[-1]
    majority = vote(a['pred'], k) != vote(b['pred'], k)
    same = a['key'] == b['key']
    if a['alpha'] == b['alpha']:
        assert not (prob & same).any()
    assert not (diff & ~prob).any()
    return dict(n=len(majority), assigned=prob.size, document=int((a['article'] != b['article']).sum()),
                span=int((a['hash'] != b['hash']).sum()), prompt=int((~same).sum()),
                one_sided=int((read_a ^ read_b).sum()), posterior=int(prob.sum()),
                individual=int(diff.sum()), votes=int(majority.sum()), dates_any=int(diff.any(0).sum()),
                probability_max=float(np.abs(a['p']-b['p']).max()),
                probability_mean=float(np.abs(a['p']-b['p']).max(-1).mean()))


def outside(x, first, second):
    return (x != '') & (x != first) & (x != second)


def preference_signs(cases):
    """Two negatives still yield a preference. Do not infer anything about class flips from signs."""
    rows = []
    for name in (*TASKS, 'all'):
        assigned = [r for r in cases if name == 'all' or name == r['task']]
        pairs = [r for r in assigned if r['direction']]
        totals = dict(both_negative=0, opposite=0, both_positive=0, exactly_one_zero=0)
        for r in pairs:
            a, b = r['first'], r['second']
            assert np.sign(a-b) == r['direction']
            if max(a,b) < 0:
                totals['both_negative'] += 1
            elif min(a,b) > 0:
                totals['both_positive'] += 1
            elif a*b < 0:
                totals['opposite'] += 1
            else:
                assert a == 0 or b == 0
                totals['exactly_one_zero'] += 1
        rows.append(dict(task=name, fit=len(assigned), preferences=len(pairs), **totals))
    return rows


def reader_difference(a, b, raw):
    """Decompose changes of prompt on a pair of completed reads, including abstention."""
    kept = (a['key'] != '') & (b['key'] != '') & (a['key'] != b['key'])
    def top(k):
        p = raw[k]
        i = int(np.argmax(p))
        return i if i < len(p)-1 else -1
    bins = dict(both_insufficient=0, becomes_insufficient=0, becomes_directional=0,
                same_direction=0, different_direction=0)
    for x, y in zip(a['key'][kept], b['key'][kept], strict=True):
        i, j = top(x), top(y)
        if i == j == -1:
            bins['both_insufficient'] += 1
        elif i == -1:
            bins['becomes_insufficient'] += 1
        elif j == -1:
            bins['becomes_directional'] += 1
        elif i == j:
            bins['same_direction'] += 1
        else:
            bins['different_direction'] += 1
    assert sum(bins.values()) == kept.sum()
    return bins


def inspect(task, routes, words, raw):
    canonical = {k: np.vectorize(simple, otypes=[object])(v) for k, v in words.items()}
    for arm in ROUTES:
        a = routes[arm]
        b = routes[INIT]
        text = words[arm]
        ok = (a['key'] != '')
        assert np.array_equal(ok, a['status'] == 'search')
        masses = [raw[k] for k in a['key'][ok]]
        new_words = outside(canonical[arm], canonical[INIT], canonical[ALT])
        new_doc = outside(a['article'], b['article'], routes[ALT]['article'])
        new_span = outside(a['hash'], b['hash'], routes[ALT]['hash'])
        changed = a['pred'] != b['pred']
        unknown = sum(np.argmax(v) == len(v)-1 for v in masses)
        submitted = [q for q in text.ravel() if q]
        calendar = sum(bool(CALENDAR.search(q)) for q in submitted)
        numeric = sum(any(ch.isdigit() for ch in q) for q in submitted)
        length = sum(not 6 <= len(q.split()) <= 16 for q in submitted)
        assert not (new_doc & ~ok).any()
        yield dict(task=task, arm=arm, alpha=a['alpha'], assigned=text.size, read=int(ok.sum()),
            submitted=len(submitted), calendar_pattern=calendar, contains_digits=numeric,
            outside_suggested_length=length, abstain_largest=int(unknown), evidence_mass=sum(sum(v[:-1]) for v in masses),
            alternate=int((a['request'] == ALT).sum()), different_text=int((text != words[INIT]).sum()),
            different_normalized=int((canonical[arm] != canonical[INIT]).sum()),
            text_outside_pair=int(outside(text, words[INIT], words[ALT]).sum()),
            normalized_outside_pair=int(new_words.sum()), article_outside_pair=int(new_doc.sum()),
            passage_outside_pair=int(new_span.sum()), changes_outside_pair=int((new_span & changed).sum()),
            unique_dates_with_new_passage=int(new_span.any(0).sum()),
            seeds_disagree_on_text=int(np.any(text != text[:1], axis=0).sum()),
            seeds_disagree_on_passage=int(np.any(a['hash'] != a['hash'][:1], axis=0).sum()),
            untouched=int((a['p'] == routes[BASE]['p']).all(-1).sum()))


def check_sources(items, task, ids, methods, docs, views):
    """Match each frozen hit to the actual archive version that was available before the cutoff."""
    for a in ROUTES:
        m = methods[a]
        for i, uid in enumerate(ids):
            view = views[uid]
            assert view['part'] == S and view['task'] == task and view['cut'] <= view['start']
            for j in range(len(SEEDS)):
                doc_id = m['article'][j,i]
                if not doc_id:
                    assert m['status'][j,i] != 'search'
                    continue
                assert doc_id in view['items']
                doc = docs[doc_id]
                age = view['cut'] - doc['ts']
                assert 0 < age <= file_at(doc)
                row = (doc_id, m['hash'][j,i], age / 3600)
                items[task,a].append(row)
                items[SPEC[task]['calendar'],a].append(row)


def source_summary(items, docs):
    hashes = {}
    for (scope,arm), rows in items.items():
        for doc_id, body, _ in rows:
            if doc_id not in hashes:
                doc = docs[doc_id]
                hashes[doc_id] = {signature(doc['body'][lo:hi]) for lo,hi in doc['ranges']}
            assert body in hashes[doc_id]
        articles, spans, ages = zip(*rows)
        lo, median, hi = np.quantile(ages, [.25,.5,.75])
        yield dict(scope=scope, arm=arm, reads=len(rows), documents=len(set(articles)),
                   passages=len(set(spans)), hours_q25=lo, hours_median=median, hours_q75=hi,
                   hours_min=min(ages), hours_max=max(ages))


def run():
    entries, raw = inputs()
    with (FINAL / 'changes.csv').open(encoding='utf-8-sig') as f:
        recorded = {(r['task'], r['left'], r['right']): r for r in csv.DictReader(f)}
    summary, pairs, seen = [], [], set()
    db, items = archive(), defaultdict(list)
    for t in TASKS:
        ids, methods = frozen(t)
        assert not seen.intersection(ids) and len(set(ids)) == len(ids)
        seen.update(ids)
        check_sources(items, t, ids, methods, db['docs'], db['views'])
        texts = {a: request_text(ids, entries, a, methods[a]) for a in ROUTES}
        summary.extend(inspect(t, methods, texts, raw))
        for a, b in PAIRS:
            counts = compare(methods[a], methods[b])
            row = recorded[t, a, b]
            for k in ('n', 'assigned', 'document', 'span', 'posterior', 'individual', 'votes'):
                assert counts[k] == int(row[k]), (t, a, b, k)
            reader = reader_difference(methods[a], methods[b], raw)
            assert sum(reader.values()) + counts['one_sided'] == counts['prompt']
            pairs.append(dict(task=t, left=a, right=b, **counts, **reader,
                              fixes=int(row['fixes']), harms=int(row['harms'])))
    assert seen == set(entries)
    assert read(MODEL_MARK)['spec']['credit'] == sha(CREDIT)
    signs = preference_signs(read(CREDIT)['cases'])
    outputs = {k: table(REPORT / k, rows) for k, rows in [('routes.csv', summary),
               ('changes.csv', pairs), ('preferences.csv', signs),
               ('sources.csv', list(source_summary(items,db['docs'])))]}
    publish(REPORT / 'verified.json', dict(scores=sha(DONE), credit=sha(CREDIT), code=sha(Path(__file__)), outputs=outputs,
            positions=len(seen), assignments=len(seen)*len(SEEDS), targets_read=False))
    print('Matched frozen retrieval and forecast records for', len(seen), 'time points and', len(pairs), 'contrasts.')


if __name__ == '__main__':
    ArgumentParser().parse_args()
    run()
