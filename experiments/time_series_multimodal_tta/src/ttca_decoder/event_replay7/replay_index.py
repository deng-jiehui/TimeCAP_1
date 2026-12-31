"""One shared Qwen3 index, resumable after every batch. No retrieval or model-specific ranking here."""
from replay_data import (Path, OUT, CACHE, HERE, SEED, ROOT, SEEDS, PARTS, ready, monotonic, json, sha,
                         utc, publish, digest, read, each, data, SPEC, ArgumentParser, clean, FROZEN,
                         np, LOCK_EX, LOCK_NB, flock, lru_cache, hashlib)
from replay_archive import archive, MANIFEST, signature
from vector_full import model, embed, EMB, LIMIT
from events import query
import sqlite3

STORE=CACHE/'passages.sqlite'
PRIOR=ROOT/'timecap_event_evolve7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26'/'vectors/vectors.sqlite'
META=OUT/'index'
BOOK=META/'documents.json'


def auto(t,part,i):
    return clean(SPEC[t]['question']+' '+str(data(t,part)['summary'][i]))


def section(d,j):
    a,b=d['ranges'][j]
    return d['body'][a:b]


def vector_text(d,j):
    return clean(d['title']+' '+section(d,j))


def documents():
    for doc in archive()['docs'].values():
        for j in range(len(doc['ranges'])):
            yield vector_text(doc,j)
    for part in PARTS:
        for t,i in each(part):
            yield query(auto(t,part,i))
            yield query(SPEC[t]['question'])


def counts():
    with sqlite3.connect(f'file:{STORE}?mode=ro',uri=True) as c:
        return c.execute('SELECT count(*) FROM vectors').fetchone()[0]


def ingest(tag,texts,physical,training=None):
    start=monotonic()
    output=META/(tag+'.json')
    groups={signature(s):s for s in texts}
    spec=dict(code=sha(Path(__file__)),parent=sha(MANIFEST),seed=SEED,model=EMB.name,
              size=len(groups),order=digest(list(groups)),training=training,limit=LIMIT)
    if ready(output,spec):
        print('already complete',tag,spec['size'])
        return
    assert not FROZEN.exists()
    META.mkdir(parents=True,exist_ok=True)
    with (META/'writing.lock').open('a+') as lock,sqlite3.connect(STORE) as db:
        flock(lock,LOCK_EX|LOCK_NB)
        db.execute('CREATE TABLE IF NOT EXISTS vectors(id TEXT PRIMARY KEY, embedding BLOB NOT NULL)')
        existing={r[0] for r in db.execute('SELECT id FROM vectors')}
        copied=0
        if PRIOR.is_file():
            with sqlite3.connect(f'file:{PRIOR}?mode=ro',uri=True) as old:
                for key,value in old.execute('SELECT id,embedding FROM vectors'):
                    if key not in groups or key in existing:
                        continue
                    assert len(value)==4096
                    db.execute('INSERT INTO vectors VALUES (?,?)',(key,value))
                    existing.add(key)
                    copied+=1
            db.commit()
        missing=[k for k in groups if k not in existing]
        print(utc(),len(groups),'vectors, copied',copied,'missing',len(missing),flush=True)
        gpu=None
        for pos in range(0,len(missing),768):
            if gpu is None:
                # The shared loader checks physical RTX 3090 0/1, logical 2/3 and UUID before loading.
                tok,net,gpu=model(physical)
            keys=missing[pos:pos+768]
            x=embed(tok,net,[groups[k]for k in keys])
            np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=.001)
            db.executemany('INSERT INTO vectors VALUES (?,?)',[(k,a.astype('<f4').tobytes())
                              for k,a in zip(keys,x,strict=True)])
            db.commit()
            print(utc(),tag,'indexed',pos+len(keys),'/',len(missing),round(monotonic()-start,2),flush=True)
        state=hashlib.sha256()
        for k in groups:
            buf=db.execute('SELECT embedding FROM vectors WHERE id=?',(k,)).fetchone()[0]
            assert len(buf)==4096
            state.update(buf)
        publish(output,dict(spec=spec,seconds=monotonic()-start,utc=utc(),gpu=gpu,copied=copied,
                new=len(missing),checksum=state.hexdigest()))
    print('sealed',tag,spec['size'],counts())


def check_vectors(items,path):
    meta=read(path)
    keys=[signature(x) for x in items]
    unique=list(dict.fromkeys(keys))
    assert digest(unique)==meta['spec']['order']
    sig=hashlib.sha256()
    result={}
    with sqlite3.connect(f'file:{STORE}?mode=ro',uri=True) as db:
        for k in unique:
            b=db.execute('SELECT embedding FROM vectors WHERE id=?',(k,)).fetchone()[0]
            result[k]=np.frombuffer(b,dtype='<f4')
            sig.update(b)
    assert sig.hexdigest()==meta['checksum']
    return result


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--physical',type=int,choices=[0,1],required=True)
    options=p.parse_args()
    ingest('documents',documents(),options.physical)
