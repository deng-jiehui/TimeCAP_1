"""Audit explicit identifiers in the assertion against the actual text supplied to the reader."""
from value_factfinder import (BODY,TRAIN,CLOSE,PROTOCOL,Path,read,sha,utc,monotonic,
    np,publish,table,ArgumentParser,tickets,readout,articles,book,retrieve,clean,SEEDS,SEED,TASKS,
    OBSERVER,BASE,path as label,MISTAKE,AUTHORED,enabled)
import value_factfinder,re
from functools import lru_cache

ANCHORS=re.compile(r'(?<![A-Za-z0-9])(?:[A-Z]{2,}(?:[0-9]+[A-Z]*)*|[0-9]+[A-Z][A-Z0-9]*|[A-Z][0-9][A-Z0-9]+)(?![a-zA-Z0-9])')
WORD=re.compile('[A-Za-z0-9]+')
LOG=OBSERVER/'identifiers'


def required(claim):
    return frozenset(k.lower()for k in ANCHORS.findall(claim))


def expressed(name,title,body):
    # Do not count the assertion in the prompt or the system-provided release timestamp as evidence.
    return frozenset(WORD.findall(' '.join((str(name),title,body)).lower()))


@lru_cache(32000)
def mentioned(i):
    j=int(book()['owner'][i])
    title,whole,_,_=retrieve(i)
    return expressed(articles()['publisher'][j],clean(title),clean(whole))


@lru_cache(21)
def eligibility(t,s):
    cases,d=tickets(t,s)
    eligible=np.zeros_like(d['segment'],bool)
    for j,r in enumerate(cases):
        if not enabled(r):continue
        needs=required(r['fact'])
        valid=np.flatnonzero(d['segment'][:,j]>=0)
        if not needs:eligible[valid,j]=True;continue
        for i in valid:eligible[i,j]=needs<=mentioned(int(d['segment'][i,j]))
    return eligible


def review(s):
    start=monotonic()
    root=LOG/s;f=root/'complete.json'
    cfg=dict(seed=SEED,seeds=list(SEEDS),stage=s,algorithm=sha(Path(__file__)),reader=sha(Path(value_factfinder.__file__)),
            source=sha(label(s,BASE,BODY)),inputs=sha(PROTOCOL))
    if f.exists():
        row=read(f)
        assert row['spec']==cfg and row['per_question']==sha(f.with_suffix('.csv'))
        return
    out=[]
    for t in TASKS:
        rows,_=tickets(t,s);yes=eligibility(t,s)
        a,found=readout(t,s,BODY,(BASE,))
        sign=(a[...,:2].max(-1)>a[...,2])
        for j,r in enumerate(rows):
            if not enabled(r) or r['arm']!=MISTAKE:continue
            criteria=required(r['fact'])
            voiced=sign[:,j];held=yes[:,j]
            item=dict(task=t,topic=r['topic'],form=r['form'],identifiers=' '.join(sorted(criteria)),
                   hits=int(found[:,j].sum()),voiced=int(voiced.sum()),anchored=int((held&voiced).sum()),
                   supported=int((voiced&(a[:,j,0]>a[:,j,1])).sum()),mismatch=int((voiced&~held).sum()))
            assert item['voiced']==item['anchored']+item['mismatch']<=item['hits']
            out.append(item)
            if r['form']==AUTHORED:print(s,t,r['topic'],item['identifiers'],item['hits'],item['voiced'],item['anchored'])
    publish(f,dict(spec=cfg,per_question=table(f.with_suffix('.csv'),out),utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(TRAIN,CLOSE,'review'));review(p.parse_args().stage)
