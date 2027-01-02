"""Learn on the part after question revision. The calibration phase has no role here."""
from value_pairedask import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,SPEC,write_file,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,prepare)
from value_pairedask import (fixed,normalize,query,labels,load,calendar,state,MAX_AGE,DIM,
    STORE,FIRST_DIR,STORE_PAIRS,SEARCH,TOPICS,AUTO,CLASS,TASK,BASIC,HELP,DEFAULTS,
    prompt,settings,draft,saved,automatic,strings,params,embed,probes)
from value_publicationindex import (RECORD,LOCAL,STAGES,facts,layout,visible,note,path,cfg,
   prepare_stage,index,mapping,document_rank,shelves,addresses,retrieve,values)
import value_pairedask,value_publicationindex,value_meaningbank
from value_passagecredit import (MEMO,DYNAMIC,TYPICAL,ABSOLUTE,BLIND,TASK_FIRST,CUE_FIRST,STATIC,
     TREAT,REFERENCE,FAMILY,LAMBDA,design,requests,weight,fit,scale,features,steps,evidence,grade,UNIT)
import value_passagecredit
from value_passagerevise import (EDIT,TAG,BOOK,BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,
    FAKE_WORD,FACTOR,LEVELS,history,revise,edits,all_items)
import value_passagerevise
from value_publicationplan import (CHART,PLAN,HISTORY,LEARNED,DATA,DIRECT,FULL,MENU,PEER,TITLE,
    BASIC_TOPIC,EARLIER,EARLY_TERM,NO_FITTING,LOCKED,CONSTANT,HISTORIC,HISTORIC_TOPIC,SAME_DAY,
    PAIRS,alternatives,historic,fresh,configure,catalog,program)
import value_publicationplan
from value_purchases import value,weights
from value_replyorder import evaluate_actions
import value_replyorder,value_purchases

RESULT=CHART/'complete.json'
VIEWS=(DYNAMIC,ABSOLUTE,TYPICAL)
TREATMENTS=('gain','delta','changed','active')


def asset(t,s):return STORE_PAIRS/'issued'/s/(t+'.npz')
def notice(t,s):return STORE/'issued'/s/(t+'.json')


@lru_cache(1)
def vector():return fresh()


def issued(t,s,ix):
    tic=monotonic();f=notice(t,s);p=asset(t,s)
    spec=dict(policy=sha(PLAN),stage=s,task=t,episode=digest(ix.tolist()),archive=sha(note(s)),
              algorithm=sha(Path(__file__)),search=sha(Path(value_publicationindex.__file__)))
    if not f.exists():
        d=requests(t,s,ix,program(t),vector())
        p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        write_file(p,d)
        publish(f,dict(spec=spec,file=sha(p),seconds=monotonic()-tic,utc=utc()))
    a=read(f);assert a['spec']==spec and a['file']==sha(p)
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_equal(ix,d['ix'])
    m=catalog()[t]['match']
    for k in (TITLE,BASIC_TOPIC,LOCKED,HISTORIC,EARLIER):
        for j,r in m[k].items():
            if r>=0:np.testing.assert_array_equal(d['owner'][:,int(j)],d['owner'][:,r])
    return d


def joined(t,z):
    keys=[np.flatnonzero(z['phase']==i)for i in (0,1)]
    np.testing.assert_equal(np.concatenate(keys),np.arange(len(z['ids'])))
    return [issued(t,s,z['ix'][j])for s,j in zip((EARLY,TRAIN),keys)]


def join_values(records,view):
    return np.concatenate([features(s,m,view)for s,m in zip((EARLY,TRAIN),records,strict=True)])


def later(z,x,phase):
    w=weight(x);p=z['p'].mean(0)
    hold=[]
    for before,j in batches(z):
        if z['phase'][j[0]]!=phase:continue
        assert np.all(z['phase'][j]==phase)and z['end'][before].max()<z['times'][j[0]]
        beta=fit(x[before],w[before],p[before],z['y'][before])
        movement=scale(x[j],beta)
        movement[np.max(np.abs(movement),axis=-1)<=TOL]=0.
        h=pay(subset_(z,j),movement)
        hold.append(h|dict(index=j,ids=z['ids'][j],through=np.full(len(j),z['end'][before].max()),
                           shift=movement,hit=h['active']))
    d={k:np.concatenate([u[k]for u in hold])for k in hold[0]}
    assert np.all(d['through']<z['times'][d['index']])
    return d


def training(t):
    z=combine(t);records=joined(t,z)
    learned={};roll=[];n=len(z['ids']);summary={}
    for mode in VIEWS:
        x=join_values(records,mode)
        assert len(x)==n
        h=later(z,x,1)
        np.testing.assert_equal(h['ids'],prior(t,TRAIN)['ids'])
        u=subset_(z,h['index'])
        assert u['end'].max()<prior(t,CLOSE)['times'].min() and np.all(u['phase']==1)
        if not roll:
            learned.update(ids=h['ids'],through=h['through'],index=h['index'],end=u['end'],p=h['p'])
        else:np.testing.assert_equal(h['index'],learned['index'])
        a=amounts(h)
        d=accepted(u,h)
        # Full-step alternatives are saved for diagnosing the learned hold rule.
        raw=evaluate_actions(u,h,np.ones_like(a))
        learned[mode+'_scales']=a
        learned[mode+'_beta']=fit(x,weight(x),z['p'].mean(0),z['y'])
        for k in TREATMENTS:
            learned[mode+'_'+k]=d[k]
            if mode==DYNAMIC:learned['full_'+k]=raw[k]
        summary[mode]=d
        roll.append(int(d['active'].sum()))
        del x
    g=records[1]
    assert (g['clock']<u['times'][:,None]).all()
    assert np.all(g['ix']==u['ix'])
    r=summary[DYNAMIC];hits=g['chosen']>=0;changed=g['chosen']!=g['baseline']
    assert not np.any(r['active']&~changed)
    rows=[]
    for j,(subject,word)in enumerate(program(t)):
        rows.append(dict(task=t,code=j,topic=subject,query=word,assigned=len(u['ids']),
             replies=int(hits[:,j].sum()),nontrivial=int(changed[:,j].sum()),
             eligible=int(r['active'][:,j].sum()),changes=int(r['changed'][:,j].sum()),
             gain=float(r['gain'][:,j].sum()),net=float(r['delta'][:,j].sum()),
             before_hold=float(learned['full_gain'][:,j].sum()),
             **{v:float(summary[v]['gain'][:,j].sum())for v in (ABSOLUTE,TYPICAL)}))
    return learned,rows


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stages=[EARLY,TRAIN],
        documents=[sha(note(s))for s in (EARLY,TRAIN)],plan=sha(PLAN),penalty=LAMBDA,ridge=RIDGE,
        cap=MAXIMUM,batch=UNIT,minimum=ENOUGH,inputs=[sha(Path(m.__file__))for m in
           (value_passagecredit,value_publicationindex,value_publicationplan,value_purchases,value_replyorder)])


@lru_cache(1)
def learn():
    tic=monotonic();cfg_=config();f=RESULT
    if not f.exists():
        tables={};items={};logs=[]
        for t,p in catalog().items():
            v=CHART/(t+'.json');g=v.with_suffix('.npz')
            if not v.exists():
                learned,rows=training(t)
                write_file(g,learned)
                publish(v,dict(spec=cfg_,rows=rows,file=sha(g)))
            doc=read(v)
            assert doc['spec']==cfg_ and doc['file']==sha(g)
            for k in (BOTH,LEARNED,FIRST):
                bought=p['options'][k];vals=[doc['rows'][j]for j in bought]
                print(utc(),t,k,len(vals),sum(v['net']>=0 and v['gain']>0 for v in vals),
                      round(monotonic()-tic,1),flush=True)
            items[t]=sha(v);logs+=doc['rows']
            tables[t]=[sha(notice(t,s))for s in (EARLY,TRAIN)]
        publish(f,dict(spec=cfg_,files=items,receipts=tables,table=table(f.with_suffix('.csv'),logs),
             seconds=monotonic()-tic,utc=utc()))
    v=read(f);assert v['spec']==cfg_ and sha(f.with_suffix('.csv'))==v['table']
    return v


def earned(t):
    f=CHART/(t+'.json');p=f.with_suffix('.npz')
    assert learn()['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as v:return dict(v)


def outcome(d,k=DYNAMIC):
    return {v:d[k+'_'+v]for v in TREATMENTS}


if __name__=='__main__':
    ArgumentParser().parse_args();learn()
