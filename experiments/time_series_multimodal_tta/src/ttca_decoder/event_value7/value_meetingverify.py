"""Restore only an issuer broken by typographic spaces on a cover page; keep all source files intact."""
from value_meetingtext import (SEED,SEEDS,PATH,SHELF,Path,read,publish,table,digest,sha,utc,monotonic,
         lru_cache,Counter,ArgumentParser,normalized,corpus as original,INDEX as PREVIOUS,LOCK,prepare,
         archive,authenticate,pdf_pages,hashkey,save,re,visible,LIFE)
import value_meetingtext

DOCUMENTS=SHELF/'cover.json'
INDEX=PATH/'cover.json'
SPELLING=re.compile(r'(?<![A-Za-z])' + r'\s*'.join('BankofJapan')+r'(?![A-Za-z])',re.I)


def correct(pages):
    cover,n=SPELLING.subn('Bank of Japan',pages[0],count=1)
    if n!=1:raise ValueError('unknown publisher')
    return [cover,*pages[1:]]


def config():
    return dict(algorithm=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),old=sha(PREVIOUS),files=sha(LOCK),
        previous=sha(Path(value_meetingtext.__file__)),scope='Rejected cover only; no edition-date override')


def verify():
    tic=monotonic();cfg=config()
    if not INDEX.exists():
        docs=list(original());old,links=prepare()
        seen={v['fingerprint']for v in docs}|old
        rows=[]
        for r in read(LOCK)['rows']:
            if r['status']!='archived':continue
            p=SHELF/'verified'/(r['raw']+'.json')
            if not p.exists()or read(p).get('why')!='publisher not confirmed':continue
            raw=archive(r['url'],pdf=True,offline=True)
            assert hashkey(raw)==r['raw']and r['url']not in links
            date,pages=pdf_pages(raw)
            try:full=authenticate(r,date,correct(pages))
            except ValueError as exc:why=str(exc)
            else:
                key=full['fingerprint']
                if key in seen:why='duplicate'
                else:
                    why='accepted';docs.append(full);seen.add(key)
            rows.append(dict(url=r['url'],source=r['raw'],status=why,release=r['listed']))
        assert len(rows)==read(PREVIOUS)['status'].get('publisher not confirmed',0)
        docs.sort(key=lambda d:(d['published'],d['url']))
        save(DOCUMENTS,docs)
        publish(INDEX,dict(cfg=cfg,file=sha(DOCUMENTS),table=table(INDEX.with_suffix('.csv'),rows),
              count=len(docs),added=dict(Counter(r['status']for r in rows)),utc=utc(),seconds=monotonic()-tic))
    v=read(INDEX)
    assert v['cfg']==cfg and v['table']==sha(INDEX.with_suffix('.csv'))and v['file']==sha(DOCUMENTS)
    print(utc(),v['count'],v['added'],flush=True)


@lru_cache(1)
def corpus():
    d=read(INDEX)
    assert d['cfg']==config()and sha(DOCUMENTS)==d['file']
    entries=read(DOCUMENTS)
    assert len(entries)==d['count']==len({u['fingerprint']for u in entries})
    return entries


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['recover'])
    p.parse_args();verify()
