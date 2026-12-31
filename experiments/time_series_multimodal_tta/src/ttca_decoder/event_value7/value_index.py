"""Shared frozen Qwen3-Embedding-0.6B vectors. Cache identity depends only on exact input text."""
from value_data import (OUT,CACHE,HERE,PARTS,SEED,TASKS,SPEC,read,sha,data,targets,utc,Path,
             ArgumentParser,monotonic,digest,Counter,lru_cache,old)
from value_archive import archive,MARK,signature
import value_writer as writer
import replay_index as vi
from replay_index import vector_text,section,query
from replay_data import clean,flock,LOCK_NB,LOCK_EX
from unittest.mock import patch
from contextlib import contextmanager
import sqlite3

META=OUT/'vectors'
DB=CACHE/'passages.sqlite'
AUTO='history'
TARGET='target'
TOPICS=writer.TAGS
BASIC=(AUTO,TARGET)
PROMPTS=BASIC+TOPICS


def controls(t,z,i):
    problem=SPEC[t]['question']
    return {AUTO:('search',clean(problem+' '+str(z['summary'][i]))),TARGET:('search',problem)}


def queries(stage,topics=True):
    generated=[writer.rows(stage,s) for s in TOPICS] if topics else []
    for j,(t,i) in enumerate(targets(stage)):
        z=data(t)
        uid=str(z['ids'][i])
        args=controls(t,z,i)
        for k,rows in enumerate(generated):
            r=rows[j]
            assert (r['id'],r['t'],r['i'],r['cut'])==(uid,t,i,z['times'][i])
            args[TOPICS[k]]=writer.w.decode(r['raw'])
            assert args[TOPICS[k]]==(r['status'],r['query'])
        yield uid,args


def items(stage,kind):
    if kind=='docs':
        a=archive()
        for uid,fields in queries(stage,False):
            for _,q in fields.values():yield query(q)
        keys=set()
        for t,i in targets(stage):
            keys.update(a['views'][str(data(t)['ids'][i])]['items'])
        for k in sorted(keys):
            d=a['docs'][k]
            for j in range(len(d['ranges'])):yield vector_text(d,j)
    else:
        for uid,fields in queries(stage):
            for tag in TOPICS:
                if fields[tag][0]=='search':yield query(fields[tag][1])


def ledgers(stage,kind):
    return dict(code=sha(Path(__file__)),archive=sha(MARK),tags=kind,stage=stage,
          parent=sha(vi.BOOK),questions={s:sha(writer.file(stage,s))for s in TOPICS} if kind!='docs' else {})


@contextmanager
def storage():
    # Upstream ingest opens prior vectors in SQLite read-only mode and commits each new 768-row batch.
    with patch.multiple(vi,STORE=DB,PRIOR=vi.STORE,META=META,MANIFEST=MARK,FROZEN=OUT/'frozen.json'):
        yield


def tag(stage,kind):
    return stage+'_'+kind


def load(stage,kind='docs'):
    note=META/(tag(stage,kind)+'.json')
    assert read(note)['spec']['training']==ledgers(stage,kind)
    with storage():
        return vi.check_vectors(items(stage,kind),note)


def inspect(stage,kind):
    start=monotonic()
    grouped={signature(s) for s in items(stage,kind)}
    n=len(grouped)
    for d in (DB,vi.STORE):
        if not d.exists():continue
        with sqlite3.connect(f'file:{d}?mode=ro',uri=True)as f:
            grouped.difference_update(r[0] for r in f.execute('SELECT id FROM vectors'))
    print(stage,kind,'needed',n,'absent',len(grouped),'seconds',round(monotonic()-start,1))


def create(stage,kind,physical):
    note=ledgers(stage,kind)
    assert not (OUT/'frozen.json').exists()
    print(utc(),'preparing',stage,kind)
    with storage():
        vi.ingest(tag(stage,kind),items(stage,kind),physical,note)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('requests',nargs='+',choices=[tag(s,k) for k in ('docs','queries')for s in PARTS])
    p.add_argument('--physical',type=int,choices=(0,1))
    p.add_argument('--inspect',action='store_true')
    opt=p.parse_args()
    if not opt.inspect and len(opt.requests)!=1: p.error('Use one indexing process per stage, with a fresh GPU availability check.')
    for task in opt.requests:
        stage,kind=task.split('_')
        if opt.inspect:inspect(stage,kind)
        else:
            assert opt.physical in (0,1)
            create(stage,kind,opt.physical)
