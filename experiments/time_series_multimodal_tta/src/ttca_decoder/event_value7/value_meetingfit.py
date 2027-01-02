"""Compare fixed proposals, numerical purchases, and prediction rules before and after archive expansion."""
from value_meetingread import (np,Path,sha,SEED,SEEDS,TASKS,PATH,SHELF,read,publish,table,utc,
     digest,ArgumentParser,monotonic,lru_cache,Counter,FOUNDATION,LATER,PHASES,STATIC,write_file,
     OLD,EXPAND,LONG,BOTH,MODES,REPORT,SUMMARY,RELEASE,MISSING,labels,evidence,publication,
     TEST,part,offset,take,scores,early,later)
from value_clueactions import (TURN,VALID,CHECK,ACTIONS,MUTE,ACTUAL,DIRECT,BELIEF,DEFAULT,
     prior,forecast,recorded,finish,fit,apply,UNION,joint,pay)
from value_cluereplay import (ROUTINE,ADAPT,MATCH,ONLY,AUTO_TEXT,TEXT_MATCH,FORCE_KEY,
     FIXED,STAGES,revise,orders,POSITION,POLICY,SIGNAL,LIMIT,SEALED,frozen,TRACK)
from value_clueanchor import concepts,contains,baseline,NAME
import value_meetingread,value_cluereplay,value_clueactions,value_clueanchor

DEST=PATH/'replay'
LOCAL=SHELF/'replay'
ORIGIN=PATH/'early.json'
PROOF=DEST/'table.json'
ARMS=(ADAPT,MATCH,ACTUAL,FORCE_KEY,ONLY,TEXT_MATCH,AUTO_TEXT)


def tag(source,name):return source+'_'+name


def lock(k):
    return dict(stage=k,seed=SEED,seeds=list(SEEDS),realized=sha(finish(k)),reader=sha(scores(part(k))),
         source=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in (
           value_meetingread,value_clueactions,value_cluereplay,value_clueanchor)])


def authors(k):
    s=part(k);terms=labels(s)
    i=terms.index(early.BOTH if k==TURN else later.tag(ACTUAL,later.BOTH))
    assert terms[:len(DEFAULT)]==DEFAULT
    return i


def readings(t,k):
    z=prior(t,k);v=recorded(t,k)
    np.testing.assert_equal(z['ids'],v['ids'])
    group=evidence(t,k)
    model=fit(t,k,UNION)
    output=[]
    for mode in range(len(MODES)):
        proposal={a:group[a][:,mode]for a in ('rating','stamp')}
        response=apply(z,proposal,model)
        response.update({a:group[a][:,mode]for a in ('match','key','source','fresh','stamp')})
        output.append(response)
    ref=output[0]
    for key,src in (('shift','shift'),('hit','hit'),('specific','specific')):
        np.testing.assert_allclose(ref[key][:,:LIMIT],v['old_'+src],rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(ref[key][:,LIMIT:],v['reader_'+src],rtol=0.,atol=1.e-12)
    np.testing.assert_equal(ref['key'][:,:LIMIT],v['automatic'])
    np.testing.assert_equal(ref['key'][:,LIMIT:],v['score'])
    return z,v,output


def lookup(t,k):
    row=baseline()[t]if k==TURN else later.decode()[t]
    return [row.get(str(uid),{}).get(NAME if k==TURN else ACTUAL,{})for uid in prior(t,k)['ids']]


@lru_cache(40000)
def inspect(source,index,aliases):
    if not aliases or source<0:return False
    d=publication(source,index)
    return contains(d['issuer']+' '+d['headline']+' '+d['excerpt'],aliases)


def details(t,k,z,v,docs):
    keys=[concepts(q.get('topic',''),q.get('phrase',''))for q in lookup(t,k)]
    names=np.array(list(map(bool,keys)))
    result=[];m=authors(k)
    for mode,h in zip(MODES,docs,strict=True):
        signals=h['shift'][:,m]
        together,oppose=joint(*forecast(z),v['shift'][:,list(v['names']).index(MUTE)],signals)
        r=pay(z,np.stack((signals,together),axis=1))
        if mode==OLD:np.testing.assert_allclose(together,v['shift'][:,list(v['names']).index(ACTUAL)],
                                                atol=1.e-12,rtol=0.)
        hit=np.array([inspect(int(src),int(ix),name)for name,src,ix in
                     zip(keys,h['source'][:,m],h['match'][:,m],strict=True)])
        assert not hit[~names].any()
        result.append(dict(task=t,period=k,mode=mode,n=len(v['ask']),requested=int(v['ask'].sum()),
            named=int(names.sum()),matched=int(hit.sum()),direct_name=int((hit&h['specific'][:,m]).sum()),
            changed=int(h['fresh'][:,m].sum()),extra=int((h['source'][:,m]==RELEASE).sum()),
            returned=int(h['hit'][:,m].sum()),clear=int(h['specific'][:,m].sum()),
            old_clear=int((h['specific'][:,m]&~h['fresh'][:,m]).sum()),clashes=int(oppose.sum()),
            active=int(r['active'][:,0].sum()),gain=float(r['brier'][:,0].sum()),net=float(r['net'][:,0].sum()),
            combined_gain=float(r['brier'][:,1].sum()),combined_net=float(r['net'][:,1].sum())))
    return result


def replay(k,z,v,order,item):
    assert k in STAGES
    np.testing.assert_equal(v['ids'],order['ids'])
    same=order[POSITION]%LIMIT
    i=np.arange(len(same));picked=authors(k);paying=order[POLICY];answer=order['ask']
    scales=order[SIGNAL];buy=order['buy']
    a,b=forecast(z)
    words=item['shift'][:,picked]
    automatic=item['shift'][i,same]
    baseline=v[ACTUAL+'_shift'][i,same]
    meter=v['shift'][:,list(v['names']).index(MUTE)]
    raw=joint(a,b,meter,words)[0]
    auto=joint(a,b,np.where(buy[:,None],baseline,0.),automatic)[0]
    matched=joint(a,b,meter,automatic)[0]
    result={};logs={}
    for key,shift in zip(ARMS,(raw,auto,raw,auto,words,automatic,matched),strict=True):
        active=paying if key in (ADAPT,MATCH)else answer
        j=picked if key in (ADAPT,ACTUAL,ONLY)else same
        rate=scales if key in (ADAPT,MATCH)else None
        result[key]=revise(z,shift,rate,active)
        logs[key]=dict(articles=active,quantities=buy&active,replaced=active&item['fresh'][i,j],
                new=active&(item['source'][i,j]==RELEASE),miss=active&~item['hit'][i,j],
                informative=active&item['specific'][i,j],key=np.where(active,item['key'][i,j],''),
                active=result[key]['active'],changed=result[key]['changed'])
    return result,logs


def prepare(t):
    original=frozen(t)
    counts=[];examples={}
    original_index=list(original['arms']).index
    compare=['p','pred']
    for k in STAGES:
        z,v,x=readings(t,k);order=orders(t,k)
        selection=original['stages']==k
        np.testing.assert_equal(z['ids'],original['ids'][selection])
        counts.extend(details(t,k,z,v,x))
        for mode,item in zip(MODES,x,strict=True):
            a,r=replay(k,z,v,order,item)
            for method,record in a.items():
                label=tag(mode,method);j=original_index(method)
                if mode==OLD:
                    for key in compare:np.testing.assert_equal(record[key],original[key][j][:,selection])
                for key in ('articles','quantities'):
                    np.testing.assert_equal(r[method][key],original[key][j,selection])
                examples.setdefault(label,[]).append({**record,**r[method]})
    export={key:original[key]for key in ('ids','times','ix','dates','stages')}
    export['arms']=np.array([*examples,ROUTINE,FIXED])
    for key in examples[next(iter(examples))][0]:
        results=[np.concatenate([q[key]for q in ab],axis=int(key in compare))for ab in examples.values()]
        for choice in (ROUTINE,FIXED):
            results.append(original[key][original_index(choice)]if key in compare else np.zeros_like(results[0]))
        export[key]=np.stack(results)
    return export,counts


def early_audit():
    tic=monotonic();cfg=lock(TURN)
    if not ORIGIN.exists():
        records=[]
        for t in TASKS:
            records.extend(details(t,TURN,*readings(t,TURN)))
            print(utc(),t,round(monotonic()-tic,1),flush=True)
        publish(ORIGIN,dict(cfg=cfg,table=table(ORIGIN.with_suffix('.csv'),records),
                utc=utc(),seconds=monotonic()-tic))
    d=read(ORIGIN)
    assert d['cfg']==cfg and d['table']==sha(ORIGIN.with_suffix('.csv'))


def config():
    return dict(seed=SEED,seeds=list(SEEDS),predictions=sha(SEALED),steps=[lock(v)for v in STAGES],
        fact=list(MODES),controls=list(ARMS),scope='Fixed original reader, questions, quantities, prices and dates.')


def names(t):return DEST/(t+'.json'),LOCAL/(t+'.npz')


def run():
    cfg=config();tic=monotonic()
    if not PROOF.exists():
        files={};rows=[]
        for t in TASKS:
            g,p=names(t)
            if not g.exists():
                d,r=prepare(t);write_file(p,d)
                publish(g,dict(cfg=cfg,records=r,sha=sha(p)))
            v=read(g);assert v['cfg']==cfg and sha(p)==v['sha']
            rows+=v['records'];files[t]=sha(g)
            print(utc(),t,round(monotonic()-tic,1),flush=True)
        publish(PROOF,dict(cfg=cfg,files=files,table=table(PROOF.with_suffix('.csv'),rows),
                  utc=utc(),seconds=monotonic()-tic))
    d=read(PROOF)
    assert d['cfg']==cfg and d['table']==sha(PROOF.with_suffix('.csv'))


def results(t):
    g,p=names(t);d=read(PROOF);a=read(g)
    assert d['cfg']==config()and sha(g)==d['files'][t]and a['sha']==sha(p)
    with np.load(p,allow_pickle=False)as h:return dict(h)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('period',choices=['early','later'])
    if p.parse_args().period=='early':early_audit()
    else:run()
