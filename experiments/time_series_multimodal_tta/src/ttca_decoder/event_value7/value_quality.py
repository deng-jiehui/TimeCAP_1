"""Header-body audit and an append-only verified issue. No labels or downstream outcomes."""
from value_data import (np,DAY,OUT,CACHE,SEEDS,TASKS,PARTS,Path,read,publish,digest,sha,table,
                        utc,Counter,monotonic,lru_cache,ArgumentParser)
from value_archive import archive,MARK,admit,signature,split_body
from value_sources import (get,ALLOWED,report,pdf_pages,save,timezone,datetime,re,hashkey)
from value_retrieve import output,records
from value_index import PROMPTS
from itertools import combinations

DIR=OUT/'archive/quality'
EXTRA=CACHE/'editions/wisconsin_20161114.json'
PUBLIC='https://www.slh.wisc.edu/wp-content/uploads/2016/11/161114_Lab-Surveillance-Report-161114.pdf'
RECEIPT=DIR/'complete.json'
CONTROL={'with','from','says','into','that','this'}


def terms(text):
    return set(re.findall(r'[a-z]{4,}',text.lower()))-CONTROL


def audit(doc):
    # Screening for manual verification only. Absence of shared terms does not prove a mismatch.
    h=terms(doc['title'])
    b=terms(doc['body'])
    return len(h),len(b),len(h&b)


def add_issue():
    ALLOWED.add('www.slh.wisc.edu')
    raw=get(PUBLIC,'wisconsin_20161114.pdf',True)
    checksum='0bd9fae4624e8ef273b4e94c92c9d9b46c46a8171ea0e60f93d90bb959f1758d'
    assert hashkey(raw)==checksum
    edition,body=pdf_pages(raw)
    pub=datetime(2016,11,14,tzinfo=timezone.utc)
    assert pub==edition and 'November 14, 2016' in body[0] and 'National Influenza Update (CDC)' in body[0]
    items={}
    report('WSLH',PUBLIC,'Laboratory surveillance report, national and Wisconsin influenza updates',
           pub,raw,PUBLIC.encode(),items,0,2**32)
    d=next(iter(items.values()))
    doc=dict(d,uid=digest([d['ts'],d['content'],d['url']]),origin='verified supplement',
             stream='flu',ranges=list(split_body(d['body'])))
    assert signature(doc['body'])==doc['content']
    save(EXTRA,doc)
    return doc


def run():
    start=monotonic()
    spec=dict(archive=sha(MARK),source=sha(Path(__file__)),
              actions={stage:sha(output(stage))for stage in PARTS})
    if RECEIPT.exists():
        assert read(RECEIPT)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    doc=add_issue()
    db=archive()
    docs=db['docs']
    news={k:audit(d)for k,d in docs.items()if d['stream']=='news'}
    n_bad=sum(n==0 for _,_,n in news.values())
    print(utc(),'zero headline/body token overlap',n_bad,'/',len(news))
    notes=[]
    for v in db['views'].values():
        if admit(v,doc):
            notes.append(dict(id=v['id'],phase=v['part'],prior=len(v['items']),
                              age_days=(v['cut']-doc['ts'])/DAY))
    gaps={v['id']for v in db['views'].values() if not v['items']}
    filled={r['id']for r in notes if r['prior']==0}
    print('old empty',len(gaps),'newly supplied',len(filled),'remaining',len(gaps-filled))
    assert filled<=gaps
    rows=[];paired=[]
    for stage in PARTS:
        cases=records(stage)
        for task in TASKS:
            selected=[r['hits']for r in cases if db['views'][r['id']]['task']==task]
            for label in PROMPTS:
                used=[r[label]['article']for r in selected]
                old=[u for u in used if u in news]
                rows.append(dict(stage=stage,task=task,arm=label,n=len(used),empty=used.count(''),
                            news=len(old),no_shared_terms=sum(news[u][-1]==0 for u in old),
                            no_title_terms=sum(news[u][0]==0 for u in old)))
            for a,b in combinations(PROMPTS,2):
                valid=[r for r in selected if r[a]['article'] and r[b]['article']]
                paired.append(dict(stage=stage,task=task,a=a,b=b,n=len(selected),both=len(valid),
                   distinct_source=sum(docs[r[a]['article']]['stream']!=docs[r[b]['article']]['stream']for r in valid),
                   distinct_doc=sum(r[a]['article']!=r[b]['article'] for r in valid),
                   distinct_text=sum(r[a]['body']!=r[b]['body'] for r in valid)))
    tables={k:table(DIR/(k+'.csv'),a)for k,a in [('coverage',notes),('retrieval',rows),('matched',paired)]}
    publish(RECEIPT,dict(spec=spec,extra=sha(EXTRA),utc=utc(),seconds=monotonic()-start,tables=tables,
            news=len(news),no_overlap=n_bad,covered=len(db['views'])-len(gaps-filled),
            applied_to_original_run=False,missing=sorted(gaps-filled),filled=sorted(filled)))


if __name__=='__main__':run()
