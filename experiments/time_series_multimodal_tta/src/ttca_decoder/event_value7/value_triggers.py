"""Price the change from a specific article against BOTH the prior and the automatic query on the same issue."""
from value_data import (OUT,CACHE,TASKS,SEEDS,SETUP,SEED,Path,np,read,publish,sha,digest,utc,table,monotonic,
        ArgumentParser,lru_cache,Counter,defaultdict,SPEC,save_npz)
from value_unique import aligned,mark,logical_clock,periods,feasible
from value_witness import estimate,cycles,batch,phases,condition
from value_schemas import revision
from value_check import brier
import value_witness
import value_brief
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from itertools import chain
import re

ROOT=OUT/'catalogue/regret'
RULE='independent_joint'
FIXED='target'
STEP=2.
EPS=1.e-9
MIN=12
EXCLUDE=set('january february march april may june july august september october november december '
       'utc edt cdt pst est cst pdt gmt report issued published unspecified periods http www com '
       'monday tuesday wednesday thursday friday saturday sunday jan feb mar apr jun jul aug sep oct '
       'nov dec mon tue wed thu fri sat sun'.split()) | set(ENGLISH_STOP_WORDS)
WORD=re.compile('[a-z]{3,}')
NORMAL=re.compile(r'\s+')


def words(text):
    ts=[v for v in WORD.findall(text.lower())if v not in EXCLUDE]
    return ts


def topics(text):
    keys=words(text)
    extend={' '.join(pair)for pair in zip(keys,keys[1:])}
    return set(keys)|extend


def origin(release):
    return release['issuer'],release['published'],release['article']


def fetch(stage):
    ref={}
    for part in phases(stage):
        bank,docs=aligned(part)
        for uid,r in bank.items():
            opts=r['options']
            example={k[6:]:docs[v]for k,v in opts.items()if k.startswith('genre/')}
            if FIXED in opts:
                ex=docs[opts[FIXED]]
                # The first hit within this publishing channel is the hit for the basic target query.
                assert example[ex['source']]['body']==ex['body']
                ref[uid]=ex['source']
    return ref


def lexicon(rows,values):
    # Phrases identify a report to consider. A previous number or a specific calendar value is never copied.
    freq=Counter();publisher=Counter();n=0
    totals=defaultdict(float)
    for d,g in zip(rows,values,strict=True):
        terms=sorted(topics(d['quote']))
        publisher.update(set(words(d['headline'])))
        freq.update(terms)
        for term in terms:totals[term]+=float(g)
        n+=1
    hints=' '.join(q for q,c in sorted(publisher.items(),key=lambda v:(-v[1],v[0]))[:7]if c*2>=n)
    power={}
    for k,c in freq.items():
        if c<4 or n-c<4:continue
        # Reward held-out error reduction associated with the presence of this phrase.
        power[k]=(totals[k]-np.mean(values)*c)/np.sqrt((n-c)*c+25.)
    terms=[];used=set()
    for k in sorted(power,key=lambda q:(-abs(power[q]),q)):
        if set(k.split()) & used:continue
        terms.append((k,float(power[k])))
        used.update(k.split())
        if len(terms)==4:break
    return hints,terms


def contrasts(rows,ref):
    n=len(rows);early,mid,last=periods(rows)
    first=[r for i,r in enumerate(rows)if early[i]]
    held=np.flatnonzero(mid|last)
    # Apply one early-trained editor on a later prefix. There is no forecast here for the support cases.
    assert max(r[2]for r in first)<min(rows[i][1]for i in held)
    idx=[(i,k)for i in held for k in sorted(rows[i][5])]
    doc=[rows[i][5][k]for i,k in idx]
    view,profile=estimate(first,doc)
    p=np.stack([rows[i][3]for i,k in idx])
    y=np.asarray([rows[i][4]for i,k in idx])
    q=condition(p,revision(p,view[RULE],STEP))
    gain=brier(p,y)-brier(q,y)
    table_={t:g for t,g in zip(idx,gain,strict=True)}
    feedback={}
    for i,k in idx:
        uid=rows[i][0]
        default=ref.get(uid)
        old=table_.get((i,default),0.)
        feedback[i,k]=float(table_[i,k]),float(old)
    return feedback,profile,mid,last

def lessons(rows,contrast,mid,last,shuffle):
    result={}
    seen=set()
    rg=np.random.default_rng(SEED)
    history=defaultdict(list)
    for i,k in contrast:
        record=rows[i][5][k]
        edition=record['issuer'],record['published']
        if edition in seen:continue
        seen.add(edition)
        history[k].append(i)
    for k,indices in sorted(history.items()):
        ix=np.asarray(indices)
        for_idea=mid[ix]
        check=last[ix]
        if min(for_idea.sum(),check.sum())<MIN:continue
        pay=np.array([contrast[i,k]for i in ix])
        if shuffle:
            # Break the contextual assignment, preserving both feedback fields and all availability.
            for h in (for_idea,check):pay[h]=rg.permutation(pay[h])
        lead=np.column_stack([pay[:,0],pay[:,0]-pay[:,1]])
            # Use predictive gain itself to name clues. For the decision, separately demand gain vs both.
        clue=[rows[i][5][k]for i in ix[for_idea]]
        heading,terms=lexicon(clue,lead[for_idea,0])
        latest=max(int(rows[i][2])for i in ix)
        x=np.stack([rows[i][3]for i in ix[check]])
        signal=lead[check]
        prior=lead[for_idea].mean(axis=0)
        result[k]=dict(topic=k,n=len(ix),n_early=int(for_idea.sum()),n_late=int(check.sum()),last=latest,
             description=heading,terms=terms,early=prior.tolist(),late=signal.mean(axis=0).tolist(),
             p=x.tolist(),utility=signal.tolist(),positive=int((signal.min(-1)>0).sum()),
             negative=int((signal.max(-1)<0).sum()))
    return result


def rank(entry,p,metric='paired'):
    memory=np.asarray(entry['p'])
    local=np.exp(-np.square(p-memory).sum(-1)/.125)
    value=np.asarray(entry['utility'])
    a=np.asarray(entry['early'])
    b=(local@value+value.sum(0))/(local.sum()+len(local))
    # Fixed equal weight. No advantage over a substitute, no positive value for an extra search.
    s=.5*(a+b)
    if metric=='prior':return float(s[0])
    if metric=='reference':return float(s[1])
    if metric=='both_periods':return float(min(a.min(),b.min()))
    assert metric=='paired'
    return float(s.min())


def memory(stage):
    return ROOT/stage/'complete.json'


def config(stage):
    return dict(historical=[sha(mark(p))for p in phases(stage)],background=sha(SETUP),seed=SEED,
         price=sha(Path(__file__)),model=sha(Path(value_witness.__file__)),rule=RULE,
         step=STEP,baseline=FIXED,min_editions=MIN)


@lru_cache(None)
def experience(stage):
    m=read(memory(stage))
    assert m['spec']==config(stage)
    return m['policies']


def order(t,stage,mode,p,cost='paired'):
    h=experience(stage)[t][mode]
    return sorted([(rank(v,p,cost),v)for v in h.values()],key=lambda kv:(-kv[0],kv[1]['topic']))


def run(stage):
    tick=monotonic()
    note=memory(stage)
    specification=config(stage)
    if note.exists():
        assert read(note)['spec']==specification
        return
    assert not (OUT/'frozen.json').exists()
    bank={};cost=[];registry=fetch(stage)
    for tasks,rows in cycles(stage):
        directory=note.parent/(tasks[0]+'.json')
        if directory.exists():
            prior=read(directory)
            assert prior['spec']==specification
            offset=prior['lessons'];summary=prior['fit']
        else:
            prices,summary,mid,late=contrasts(rows,registry)
            offset={name:lessons(rows,prices,mid,late,name=='shuffle')for name in ('history','shuffle')}
            publish(directory,dict(lessons=offset,fit=summary,spec=specification))
        print(utc(),tasks,[(k,*(round(1.e4*q,2)for q in [*v['early'],*v['late']]))
                   for k,v in offset['history'].items()])
        cost.append(summary)
        for t in tasks:bank[t]=offset
    publish(note,dict(spec=specification,policies=bank,early=cost,seconds=monotonic()-tick,utc=utc()))


def count(stage):
    for t in TASKS:
        z=batch(t,stage)
        p=z['p'].mean(0)
        counts={}
        for m in ('prior','reference','paired','both_periods'):
            selected=Counter()
            for i,r in enumerate(p):
                proposals=order(t,stage,'history',r,m)
                assert all(v['last']<z['times'][i]for _,v in proposals)
                selected[proposals[0][1]['topic']if proposals and proposals[0][0]>0 else 'STOP']+=1
            counts[m]=dict(selected)
        print(utc(),t,counts)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    stage=p.parse_args().stage
    run(stage)
    count(stage)
