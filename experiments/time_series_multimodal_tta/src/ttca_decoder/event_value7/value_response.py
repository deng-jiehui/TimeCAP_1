"""Audit all paid readings and credit each physical report only once, independent of query identity."""
from value_seekindex import (SEED,SEEDS,TASKS,STAGES,AREA,OUT,Path,sha,digest,read,table,publish,
         sqlite3,mark as issues,delivered,expanded,literal,combined,Counter,lru_cache,ArgumentParser,
         np,monotonic,utc,signature,section,store,topic_key,FAMILIES,FREE,BASE,topics,strips)
from value_tracks import features,scores,group,stamp as learned
from value_consistency import subject,innovation,state,records,stamp as prepared
from value_seek import TIME_ONLY,best
from value_bid import level
from value_repeatable import lead,priors,posterior,strict,absent,phases,freeze,review_calibration
from value_credit import publication,features as context,pay
from value_native import ALL_AGENT,ALL_AUTO,DEPLOY
from value_contrast import condition
from value_data import training,DAY,SETUP
from collections import defaultdict
import value_seekindex,value_consistency,value_tracks,value_bid

VERIFIED=AREA/'readings'
VIEWS=('one','several','global','local','strict','direct','scramble','lead','hours','others','release','mean')
EPS=1.e-10
SEPARATE=1.
EMPTY='?'
H=64.


def identity(g,title,delay):
    return digest([g,title,float(delay)])


def topics_at(t,s,permuted=False):
    log=scores(s)['permuted'if permuted else 'settled'][t]
    rulebook=records(s)['negative'if permuted else 'learn'][t]
    fresh={identity(*topic_key(item)):item for item in log['subjects']}
    regular={r['group']:r for r in rulebook['rules']}
    return fresh,regular


def compact(z,a,db):
    facts=combined()
    gaps=lead(z)[:,0]
    seen={};data=[];source=Counter()
    access=np.full(a['doc'].shape,-1,int)
    for i,uid in enumerate(z['ids']):
        index=literal(facts,uid)
        view=db['views'][uid]
        assert z['times'][i]==view['cut']
        valid=set(view['items'])
        for j,key in enumerate(a['doc'][i]):
            if not key:continue
            section_id=a['passage'][i,j]
            token=(i,key,section_id)
            if token not in seen:
                d=db['docs'][key]
                assert key in valid and d['ts']==a['time'][i,j]<z['times'][i]
                pos=next(p for p in range(len(d['ranges']))if signature(section(d,p))==section_id)
                assert 0<len(section(d,pos))<=1500
                if d.get('origin')=='chronological record':
                    assert pos==0
                    g=identity(group(d),d['title'],gaps[i])
                    fields=features(key)
                    src='temporal'
                elif (key,section_id)in index:
                    item=facts['facts'][index[key,section_id]]
                    assert item['time']==d['ts']
                    g=subject(item)
                    fields=item['fields']
                    src='printed'
                else:
                    g=EMPTY;fields={};src='unstructured'
                seen[token]=len(data)
                data.append(dict(i=i,uid=uid,key=key,body=section_id,fields=fields,topic=g,
                       name=d['title'],issuer=d['issuer'],time=d['ts'],source=src))
                source[src]+=1
            access[i,j]=seen[token]
    assert np.array_equal(access>=0,a['doc']!='')
    return data,access,dict(source)


def choices(rules,style):
    if style=='release':
        rows=[r for r in rules if r.get('field')in TIME_ONLY]
    else:rows=[r for r in rules if r.get('field')not in TIME_ONLY]
    if style in ('one','strict','direct','mean','hours','others'):rows=rows[:1]
    if style=='lead':rows=[r for r in rows if r.get('window')in ('level','high','low')][:1]
    return rows


def correction(z,d,rulebooks,style):
    """One signed forecast only. A verbal question cannot consume another publication's contents."""
    k=z['p'].shape[-1]
    change=np.zeros((len(d),k));ok=np.zeros(len(d),bool)
    measured=np.zeros(len(d),bool)
    reference=defaultdict(list)
    for j,obs in enumerate(d):reference[obs['topic']].append(j)
    x=state(z)
    for g,indices in reference.items():
        if g==EMPTY:continue
        temporal=g in rulebooks[0]
        usable=temporal or g in rulebooks[1]
        if not usable:continue
        if (temporal and style=='others')or (not temporal and style in ('hours','lead','release')):continue
        rules=rulebooks[0][g]['rules']if temporal else [rulebooks[1][g]]
        signals=np.zeros((len(indices),k));total=np.zeros(len(indices))
        for r in choices(rules,style):
            if style in ('direct','mean'):beta=1.
            elif style in ('local','release'):beta=r['local']
            elif style=='strict':beta=level(r,'strict')
            else:beta=r['global']
            pos=np.array([j for j,a in enumerate(indices)if r['key']in d[a]['fields']],int)
            if not len(pos):continue
            ids=np.asarray(indices)[pos]
            measured[ids]=True
            if beta<=EPS:continue
            values=np.array([d[j]['fields'][r['key']]for j in ids])
            at=np.array([d[j]['i']for j in ids])
            assert np.isfinite(values).all()
            if style=='mean':values=np.full(len(ids),np.median(r['levels']))
            step=innovation(r,x[at],values)
            # Weighted averaging protects against repeated encodings of an identical temporal measurement.
            weight=r['support']**2*beta
            scale=1. if style=='several'else beta
            signals[pos,r['outcome']]+=weight*scale*step
            total[pos]+=weight
        change[indices]=signals/np.maximum(EPS,total)[:,None]
        ok[indices]=total>EPS
    np.testing.assert_array_equal(change[~ok],0.)
    assert np.all(~ok|measured)
    return change,ok,measured


def issued(t,s,db):
    z,a,defs=delivered(t,s)
    docs,access,source=compact(z,a,db)
    rules=[topics_at(t,s,k)for k in (False,True)]
    contents={k:np.array([r[k]for r in docs])for k in ('i','key','body','topic','time','source','name','issuer')}
    merged=dict(ids=z['ids'],ix=z['ix'],access=access,methods=[q['arm']for q in defs],**contents)
    for v in VIEWS:
        signal,ok,seen=correction(z,docs,rules[int(v=='scramble')],v)
        merged[v]=signal;merged[v+'_ok']=ok;merged[v+'_observed']=seen
    details=dict(task=t,stage=s,n=len(z['ids']),answers=len(docs),
             **{k:source.get(k,0)for k in ('temporal','printed','unstructured')},
             usable=int(merged['one_ok'].sum()),measured=int(merged['one_observed'].sum()))
    return merged,details


def stamp(s):return VERIFIED/s/'complete.json'


def spec(s):
    return dict(questions=sha(issues(s)),learning=[sha(learned(s)),sha(prepared(s))],inputs=sha(SETUP),
                sources=[sha(Path(m.__file__))for m in (value_seekindex,value_tracks,value_consistency,value_bid)],
                code=sha(Path(__file__)),views=list(VIEWS),seed=SEED,seeds=list(SEEDS))


def assess(s,db):
    tic=monotonic();note=stamp(s);cfg=spec(s)
    if note.exists():
        assert read(note)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    tasks={};rows=[]
    for t in TASKS:
        q=note.parent/(t+'.npz');f=q.with_suffix('.json')
        if not f.is_file():
            pack,summary=issued(t,s,db)
            publish(f,dict(spec=cfg,output=store(q,pack),metrics=summary))
        r=read(f)
        assert r['spec']==cfg and sha(q)==r['output']
        tasks[t]=sha(f)
        rows.append(r['metrics'])
        print(utc(),s,t,rows[-1]['answers'],rows[-1]['usable'],round(monotonic()-tic,1))
    publish(note,dict(spec=cfg,tasks=tasks,details=table(note.parent/'coverage.csv',rows),
                      seconds=monotonic()-tic,utc=utc()))


@lru_cache(21)
def load(t,s):
    z,a,defs=delivered(t,s)
    note=stamp(s);f=note.parent/(t+'.json');q=f.with_suffix('.npz')
    r=read(note)
    assert r['spec']==spec(s)and sha(f)==r['tasks'][t]and sha(q)==read(f)['output']
    with np.load(q,allow_pickle=False)as inp:d=dict(inp)
    np.testing.assert_array_equal(d['ids'],z['ids'])
    np.testing.assert_array_equal(d['ix'],z['ix'])
    assert list(d['methods'])==[b['arm']for b in defs]
    return z,a,defs,d


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    a=p.parse_args()
    db=expanded()
    for s in a.stages:assess(s,db)
