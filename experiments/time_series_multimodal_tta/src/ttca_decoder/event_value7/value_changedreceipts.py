"""Audit changed retrieved objects under identical dates and delivery. Aggregate no raw posts."""
from value_data import (TASKS,OUT,SEED,SEEDS,DAY,digest,read,publish,table,sha,
                        Path,np,Counter,monotonic,utc,ArgumentParser,vote,training)
from value_livepair import load_,mark as archive,CROWD,DESK
from value_topicviews import open_terms,match,ALL as LATEST
from value_trials import result,pick,mark
from value_routeattribution import CLOSE,EXCHANGE,JOINT,EQUAL,MECHANICAL
from value_streamtext import connection,lexical,tokenized
from value_tworeceipts import hypotheses,DIRECT,TRIAL
import value_livepair,value_topicviews,value_streamtext

PAIR=('autonomous_even','statistical_even')
FOLDER=OUT/'diagnosis'/'receipts'
SOURCE=TRIAL[DIRECT]


def message(db,info,entry):
    cut=entry['cutoff'];terms=entry['words']
    query=None if tuple(terms)==LATEST else ' '.join(terms)
    hit=match(db,info,cut,query,span=DAY,cap=entry['length'])
    assert len(hit)==entry['length']and entry['issued']==info['at'][hit[0]]
    assert digest([CROWD,tuple(map(int,hit))])==entry['receipt']
    return hit


def aggregate(src,info,entry,idx):
    words=()if tuple(entry['words'])==LATEST else entry['words']
    terms=set(lexical(tokenized(' '.join(words))))
    counts=Counter()
    for i in idx:
        text=src.execute('SELECT body FROM comments WHERE seq=?',(int(info['seq'][i]),)).fetchone()[0]
        terms_=terms.intersection(lexical(tokenized(text)))
        assert not words or terms_
        counts.update(terms_)
    at=info['at'][idx];v=info['vote'][idx];cut=entry['cutoff']
    assert np.all((at<cut)&(at>=cut-DAY))
    return dict(n=len(idx),oldest=int(cut-min(at)),newest=int(cut-max(at)),
             positive=int((v>0).sum()),negative=int((v<0).sum()),silent=int((v==0).sum())),counts


def summarize():
    tic=monotonic();f=FOLDER/'complete.json'
    spec=dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),archive=sha(archive(CLOSE)),
       parents=[sha(mark(s,CLOSE))for s in (JOINT,EXCHANGE,SOURCE)],
       sources=[sha(Path(m.__file__))for m in (value_livepair,value_topicviews,value_streamtext)])
    if f.exists():
        m=read(f);assert m['spec']==spec
        for k,v in m['files'].items():assert sha(FOLDER/(k+'.csv'))==v
        return
    assert not (OUT/'frozen.json').exists()
    u=load_(CLOSE);records=u['record'];rows=[];fees=[];tokens=[]
    with open_terms()as(db,info),connection()as src:
        for t in TASKS:
            d=result(JOINT,t,CLOSE);p=result(EXCHANGE,t,CLOSE);q=result(SOURCE,t,CLOSE)
            for m in (p,q):np.testing.assert_array_equal(d['ids'],m['ids'])
            y=training(t)[d['ix']];k=d['p'].shape[-1]
            arrays=[pick(d,a)for a in (EQUAL,MECHANICAL)]
            left,right=[vote(w['pred'],k)for w in arrays]
            turns=[[vote(pick(p,a)['pred'],k)for a in step]for step in
                   (('aa_aa','mm_aa'),('aa_mm','mm_mm'))]
            flags=[pick(q,a)['request'][0]for a in ('even_aa','even_mm')]
            observed=[pick(q,a)['observed'][0]for a in ('even_aa','even_mm')]
            np.testing.assert_array_equal(*observed)
            hypotheses_,desc=hypotheses(DIRECT,t,CLOSE)
            tags=u['orders'][t]
            for i,(a,b)in enumerate(zip(*(tags[m]for m in PAIR),strict=True)):
                assert bool(a)==bool(b)
                diff=0;qty=0;kind='';prior=0;other=0
                if a:
                    v,w=records[a],records[b];cut=d['times'][i]
                    assert v['service']==w['service']and v['length']==w['length']
                    assert v['cutoff']==w['cutoff']==cut
                    kind=v['service'];qty=int(v['length']);prior=int(v['words']!=w['words'])
                    diff=int(v['receipt']!=w['receipt'])
                    if kind==CROWD:
                        packet=[message(db,info,entry)for entry in (v,w)]
                        other=len(np.setdiff1d(packet[0],packet[1]))
                        for label,r,idx in zip(PAIR,(v,w),packet,strict=True):
                            data,hits=aggregate(src,info,r,idx)
                            text=' '.join(r['words'])
                            fees.append(dict(task=t,row=i,arm=label,query=text,different=diff,
                                        uncommon=other,**data))
                            for term,h in hits.items():
                                tokens.append(dict(task=t,row=i,arm=label,query=text,word=term,matched=h))
                    else:assert kind==DESK
                j,l=(int(v[i])for v in flags)
                present=int(observed[0][i])
                assert (j>=0)==(l>=0)
                new=int(j>=0 and hypotheses_[j]['words']!=hypotheses_[l]['words'])
                content=0
                if present:
                    # Compare actual segment identities, separately from the requested words.
                    assert min(desc['segment'][i,j],desc['segment'][i,l])>=0
                    content=int(desc['segment'][i,j]!=desc['segment'][i,l])
                rows.append(dict(task=t,row=i,qty=qty,service=kind,query_change=prior,
                       document_change=diff,new_posts=other,called=int(j>=0),paired=present,
                       phrase_change=new,section_change=content,changed=int(left[i]!=right[i]),
                       fixed=int(left[i]==y[i]and right[i]!=y[i]),broken=int(left[i]!=y[i]and right[i]==y[i]),
                       article_with_agent=int(turns[0][0][i]!=turns[0][1][i]),
                       article_with_auto=int(turns[1][0][i]!=turns[1][1][i])))
    assert len(rows)==1067
    files={k:table(FOLDER/(k+'.csv'),v)for k,v in (('rows',rows),('costs',fees),('terms',tokens))}
    publish(f,dict(spec=spec,files=files,seconds=monotonic()-tic,utc=utc()))
    for t in TASKS:
        slots=[r for r in rows if r['task']==t]
        print(t,*(sum(r[k]for r in slots)for k in list(rows[0])[4:]))


if __name__=='__main__':
    ArgumentParser().parse_args()
    summarize()
