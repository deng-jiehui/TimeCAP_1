"""Seal ex-ante choices and factorial substitutions without reading the current date's index."""
from value_bodypolicy import (INITIAL,SECOND,TRAIN,CLOSE,AUTO,SEED,SEEDS,TASKS,SPEC,OUT,np,sha,Path,read,
    publish,monotonic,utc,digest,ArgumentParser,table,lru_cache,Counter,HOME,PRICED,MISTAKE,UPDATE,HIDDEN,
    PLAIN,BAG,COLD,SHAM,SHIFT,READY,KEYWORD,WAYS,LEDGER,final,informative,records,choose)
from value_linebatch import (ROUTES,PRIOR,PRIMARY,CLOUD,base,metadata,PHASES)
import value_bodypolicy

LOG=HOME/'reservations'
PREFERRED='both'
ALONE='agent'
ROBOT='machine'
TARGETS=(ALONE,ROBOT)
JOINT={'initial':MISTAKE,'revised':UPDATE,'initial_words':MISTAKE+KEYWORD,
       'revised_words':UPDATE+KEYWORD}
REVISIONS={'scored':UPDATE,'unlabelled':HIDDEN,'misleading':SHIFT}
ORIGINS={'example':MISTAKE,'no_sign':COLD,'shuffled':SHAM,'no_example':PLAIN}
LEXICAL={'old':MISTAKE+KEYWORD,'old_bag':MISTAKE+BAG,'updated':UPDATE+KEYWORD,'updated_bag':UPDATE+BAG}
CELLS={'lexical':LEXICAL,'purchase':JOINT,'feedback':REVISIONS,'background':ORIGINS}


def equivalent(rows,q,author):
    lookup={r['tag']:i for i,r in enumerate(rows)if r['author']==author}
    out=np.full(len(q),-1,int)
    for i in np.flatnonzero(q>=0):
        r=rows[q[i]]
        j=lookup.get(r['tag'])
        if j is None or rows[j]['status']!=READY:continue
        assert all(rows[j][k]==r[k]for k in ('task','tag','target','sign'))
        out[i]=j
    return out


def reserve(rows,ops):
    r={k:v.copy()for k,v in ops.items()}
    for a in TARGETS:
        q=ops[a]
        for group,mapping in CELLS.items():
            selections={name:equivalent(rows,q,author)for name,author in mapping.items()}
            # Equalize at the plan stage, before any outcome, retrieval score or result is visible.
            valid=np.logical_and.reduce([v>=0 for v in selections.values()])
            for name,item in selections.items():
                prefix=a+'_'+group+'_'+name
                r[prefix]=item
                r[prefix+'_common']=np.where(valid,item,-1)
    return r


def spec(s):
    return dict(stage=s,algorithm=sha(Path(__file__)),policy=sha(Path(value_bodypolicy.__file__)),
          prices=sha(PRICED),anchors=metadata(s),groups=CELLS,seed=SEED,seeds=list(SEEDS),
          target=PRIMARY+'_'+PREFERRED,comparisons=['machine','paired','metadata','fixed prior'])


def note(s):return LOG/s/'complete.json'


def issue(s):
    tic=monotonic();f=note(s);cfg=spec(s)
    if f.exists():assert read(f)['spec']==cfg;return
    records_={};stats=[]
    for t in TASKS:
        roster=final()[t];records_[t]={}
        for label in ROUTES:
            z=base(t,s,label);n=len(z['ids']);h=records(t)
            if h:assert max(h['mature'])<min(z['times'])
            raw=choose(t,z)
            calls=reserve(roster,raw)
            for k,q in calls.items():
                assert len(q)==n and np.min(q)>=-1
                ok=q>=0
                assert all(roster[j]['status']==READY for j in q[ok])
                use=Counter(roster[j]['author']for j in q[ok])
                assert t in informative() or not ok.any()
                stats.append(dict(task=t,prior=label,arm=k,n=n,requests=int(ok.sum()),
                    agent=sum(v for r,v in use.items()if r in WAYS),machine=sum(v for r,v in use.items()if r in AUTO),
                    unchanged=int((q<0).sum())))
            np.testing.assert_array_equal(calls[PREFERRED]>=0,calls['paired']>=0)
            np.testing.assert_array_equal(calls[ALONE]>=0,calls['matched']>=0)
            records_[t][label]=dict(ids=digest(z['ids'].tolist()),requests={k:v.tolist()for k,v in calls.items()})
        print(utc(),s,t,len(calls),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,orders=records_,stats=table(f.with_suffix('.csv'),stats),utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def checks(s):
    f=note(s);g=read(f)
    assert g['spec']==spec(s)and g['stats']==sha(f.with_suffix('.csv'))
    return g['orders']


def plans(t,s,label):
    z=base(t,s,label);item=checks(s)[t][label]
    assert item['ids']==digest(z['ids'].tolist())
    return {k:np.asarray(v,int)for k,v in item['requests'].items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);issue(p.parse_args().stage)
