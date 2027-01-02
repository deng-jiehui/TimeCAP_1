"""Join the precommitted external article and requested readout. No post-delivery substitution."""
from value_cluecredit import (np,Path,SEED,SEEDS,TASKS,sha,read,publish,table,digest,utc,ArgumentParser,
     monotonic,Counter,lru_cache,prior,eligible,part,offset,NAME,TURN,VALID,CHECK,WARMUP,FOUNDATION,
     LATER,FOLDER,STORE,baseline,path,FIELD,PUBLIC,DECLINE,PRICES,WHOLE,DEFAULT,COLD,DIRECT,BELIEF,
     INVERSE,ACTIONS,GUIDED,pay,forecast,write_file,history,mark,SNAPSHOT,ISSUER,TOPIC,QUOTE,BOTH,
     TEXT,story,joint,READS,METER,WRITER,COMBINE,news,apply,files as training_files)
from value_cluepast import send,FOIL,SWAP
from value_cluetrial import (STUDY,ACTUAL,CONCEAL,PLACEBO,INDEPENDENT,MAIN,OTHER,ARMS,OUTCOME,
     decode,tag,values,score,config,ARMS_TEXT,SWAPS)
from value_dayanswer import take,TOL,MAXIMUM
from value_wirecheck import fit,subset,UNION,score as archive_score
import value_cluecredit,value_cluepast,value_cluetrial,value_dayanswer,value_wirecheck,value_signalresponse

PHASES=(TURN,VALID,CHECK)
DESK=FOLDER/'returns'
DATA=STORE/'returns'
SINGLE='read'
DUAL='both'
NUMERIC='numeric'
RAW='unverified'
ONLY='words'
MUTE='meter'
HYPOTHESIS='hypothesis'
ALTERNATES=(FOIL,SWAP)
CUSTOM=(ACTUAL,RAW,ONLY,MUTE,INVERSE,FOIL,SWAP)
SKIP='silent'
READER=('key','stamp','specific','outside','hit','news','shift')
QUANTITY=('field','stamp','hit','ready','shift')
METRICS=('brier','net','numerator','denominator','active','sign')


def labels(k):
    assert k in PHASES
    return (ACTUAL,)if k==TURN else ARMS


def mainkey(k):
    return TEXT if k==TURN else ARMS_TEXT


def action(key,k=BOTH):return tag(key,k)


def source(k,t):
    if k==TURN:return story(t)
    assert k in (VALID,CHECK)
    return take(values(STUDY,LATER,t,config),offset(t,k))


def listed(j,names,query):
    if j==TURN:return names.index(query[1])
    return names.index(action(*query))


def forecast_inputs(z,text,empirical):
    x=apply(z,text,empirical)
    h={**text,**x}
    assert np.all(h['stamp']<z['times'][:,None])
    np.testing.assert_equal(h['key']!='',h['hit'])
    return {k:h[k]for k in READER}


def automatic(z,computed,news):
    # Both observations are fixed by the same pre-query text.
    v={};b,a=forecast(z)
    for j,m in enumerate(DEFAULT):
        shift=computed['shift'][:,j]
        w=news['shift'][:,j]
        x,c=joint(b,a,shift,w)
        v[action(m,SINGLE)]=w
        v[action(m,DUAL)]=x
        v[action(m,NUMERIC)]=shift
    return v


def policy(z,choice,article):
    b,a=forecast(z)
    n=choice['shift']
    belief=n[:,ACTIONS.index(BELIEF)]
    x,c=joint(b,a,belief,article)
    v={ACTUAL:x,RAW:joint(b,a,n[:,ACTIONS.index(DIRECT)],article)[0],
       ONLY:article,MUTE:belief}
    for mode in (INVERSE,*ALTERNATES):
        v[mode]=joint(b,a,n[:,ACTIONS.index(mode)],article)[0]
    assert list(v)==list(CUSTOM)
    return v,c


def pack(z,answers):
    keys=list(answers)
    shift=np.stack(list(answers.values()),axis=1)
    assert np.max(np.abs(shift))<=MAXIMUM+1.e-10 and np.max(abs(shift.sum(-1)))<1.e-7
    earned=pay(z,shift)
    return dict(names=np.asarray(keys),shift=shift,**{k:earned[k]for k in METRICS})


def reference(t,z,x):
    # The earlier lessons and this training ledger must identify exactly the same revisions and returns.
    m=read(SNAPSHOT);f,p=training_files(t)
    assert m['files'][t]==sha(f)and sha(p)==read(f)['data']
    with np.load(p,allow_pickle=False)as v:
        np.testing.assert_equal(z['ids'],v['ids'])
        for name,old in ((ACTUAL,COMBINE),(ONLY,WRITER),(MUTE,METER)):
            for key in ('shift','brier','net','active'):
                np.testing.assert_allclose(x[key][:,list(x['names']).index(name)],
                    v[key][:,READS.index(old)],atol=1.e-12,rtol=0.)


def actions(t,k):
    z=prior(t,k)
    model=fit(t,k,UNION)
    static=forecast_inputs(z,subset(t,k,UNION,True),model)
    stories=forecast_inputs(z,source(k,t),model)
    ledger=dict(ids=z['ids'],times=z['times'],end=z['end'],p=z['p'].mean(0),
                score=stories['key'],automatic=static['key'])
    for key in READER[1:]:
        ledger['reader_'+key]=stories[key];ledger['old_'+key]=static[key]
    answers={};rlabels=labels(k)
    for role in rlabels:
        h=history(t,GUIDED)if k==TURN else send(t,k,role,decode()[t])
        np.testing.assert_equal(h['ids'],z['ids'])
        d=role+'_'
        for key in (*QUANTITY,'status','agree','disagree','declared'):ledger[d+key]=h[key]
        requested=np.isin(h['status'],(FIELD,PUBLIC))
        quantities=h['status']==FIELD
        np.testing.assert_equal(quantities,h['field'][:,ACTIONS.index(DIRECT)]>=0)
        if role==ACTUAL:
            answers.update(automatic(z,h,static))
            record=h
        else:
            for name in QUANTITY:np.testing.assert_equal(record[name][:,:4],h[name][:,:4])
        j=listed(k,mainkey(k),(role,BOTH))
        hit=stories['hit'][:,j]
        assert not hit[~requested].any()
        text=stories['shift'][:,j]
        shifts,clash=policy(z,h,text)
        ledger[d+'conflict']=clash
        if role==ACTUAL:answers.update(shifts)
        else:answers[role]=shifts[ACTUAL]
        assert not shifts[ACTUAL][~requested].any()
        if role==ACTUAL:
            ledger.update(ask=requested,buy=quantities,received=hit)
            for name in mainkey(k):
                a=stories['shift'][:,mainkey(k).index(name)]
                answers[action('prose',name)]=a
                answers[action('hold_meter',name)]=joint(*forecast(z),shifts[MUTE],a)[0]
    x=pack(z,answers)
    ledger.update(x)
    if k==TURN:reference(t,z,x)
    if t not in eligible():assert not x['active'].any() and not ledger['ask'].any()
    return ledger


def summarize(t,k,v):
    def add(j,role):
        n=role+'_'
        repeated=role in labels(k)
        status=v[n+'status']if repeated else np.full(len(v['ids']),SKIP)
        hit=v['reader_hit'][:,listed(k,mainkey(k),(role,BOTH))]if repeated else np.zeros(len(status),bool)
        return dict(task=t,period=k,arm=role,n=len(status),news=int((status==PUBLIC).sum()),
             quantity=int((status==FIELD).sum()),received=int(hit.sum()),stops=int((status==DECLINE).sum()),
             errors=int((~np.isin(status,(FIELD,PUBLIC,DECLINE,'control',SKIP))).sum()),
             clashes=int(v[n+'conflict'].sum())if repeated else 0,active=int(v['active'][:,j].sum()),
             gain=float(v['brier'][:,j].sum()),net=float(v['net'][:,j].sum()))
    return [add(i,str(j))for i,j in enumerate(v['names'])]


def finish(k):return DESK/(k+'.json')
def paths(t,k):return DESK/k/(t+'.json'),DATA/k/(t+'.npz')


def spec(k):
    files=[sha(SNAPSHOT),sha(PRICES),sha(mark(GUIDED)),sha(archive_score(FOUNDATION))]
    if k!=TURN:files.extend([sha(OUTCOME),sha(score(STUDY,LATER)),sha(archive_score(LATER))])
    return dict(phase=k,inputs=files,seed=SEED,seeds=list(SEEDS),roles=list(labels(k)),
      algorithm=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in (value_cluecredit,
      value_cluepast,value_cluetrial,value_dayanswer,value_wirecheck,value_signalresponse)])


def run(k):
    tic=monotonic();cfg=spec(k);g=finish(k)
    if not g.exists():
        total=[];files={}
        for t in TASKS:
            f,p=paths(t,k)
            if not f.exists():
                v=actions(t,k)
                write_file(p,v)
                publish(f,dict(cfg=cfg,rows=summarize(t,k,v),data=sha(p)))
            b=read(f);assert b['cfg']==cfg and b['data']==sha(p)
            total+=b['rows'];files[t]=sha(f)
            print(utc(),k,t,round(monotonic()-tic,2),flush=True)
        publish(g,dict(cfg=cfg,files=files,table=table(g.with_suffix('.csv'),total),
                     seconds=monotonic()-tic,utc=utc()))
    v=read(g);assert v['cfg']==cfg and v['table']==sha(g.with_suffix('.csv'))


@lru_cache(21)
def recorded(t,k):
    f,p=paths(t,k)
    assert sha(f)==read(finish(k))['files'][t]
    h=read(f);assert h['cfg']==spec(k)and h['data']==sha(p)
    with np.load(p,allow_pickle=False)as d:return dict(d)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('period',choices=PHASES)
    run(p.parse_args().period)
