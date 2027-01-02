"""Training only. Does support for the probability leader equal support for the operating decision?"""
from value_daytrade import (np,SEED,SEEDS,TASKS,sha,read,publish,table,Path,utc,monotonic,ArgumentParser,
     BASE,DEPOT,write_file,TURN,VALID,CHECK,PRESET,LATER,OPTIONS,STATIC,record,answered,prior,
     responses,take,offset,profile,paid,market,fraction,evaluate_actions,forecast,moved,TOL,
     DONE,ENOUGH)
import value_daytrade,value_dayanswer,value_countertest

ROOT=BASE/'orientation'
STORE=DEPOT/'orientation'
PROB='probability'
LEAD='declared'
MARGIN='utility'
RULES=(PROB,LEAD,MARGIN)
FINISH=ROOT/'calculation.json'


def adjusted(z,shift):
    p=z['p']
    new=moved(p[:,:,None,:],shift[None])
    assert new.shape==(len(p),len(shift),shift.shape[1],p.shape[-1])
    return z['off'][:,:,None,:]+z['slope'][:,:,None,:]*new


def scores(z):
    u=z['off']+z['slope']*z['p']
    np.testing.assert_equal(u.argmax(-1),z['pred'])
    return u


def margin(u,k):
    # Compare the locked class to its strongest alternative. The latter is allowed to change.
    yes=np.eye(u.shape[-1],dtype=bool)[k]
    selected=np.where(yes,u,0.).sum(-1)
    other=np.where(yes,-np.inf,u).max(-1)
    return selected-other


def orientation(z,shift):
    s=scores(z);u=adjusted(z,shift)
    front=margin(s,z['pred'])
    after=margin(u,z['pred'][:,:,None])
    gain=(after-front[:,:,None]).mean(0)
    k,_=forecast(z);j=np.arange(len(k))
    prob=z['p'].mean(0).argmax(1)
    assert (front>=0).all()
    return {PROB:np.sign(shift[j,:,prob]),LEAD:np.sign(shift[j,:,k]),
       MARGIN:np.where(abs(gain)>TOL,np.sign(gain),0.)},prob!=k


def assess(t):
    h=answered(t);u=market(t)
    history={k:[]for k in RULES}
    results=[];d={}
    for period in (TURN,VALID,CHECK):
        z=prior(t,period)
        r=responses(t,period,PRESET)if period==TURN else take(h,offset(t,period))
        q=paid(t,period,r,profile(t,period))
        modes,conflict=orientation(z,q['shift'])
        np.testing.assert_equal(q['sign'],modes[PROB])
        d[period+'_different']=conflict
        for rule,keys in modes.items():
            addr=period+'_'+rule+'_'
            d[addr+'direction']=keys
            v=q|dict(sign=keys)
            if period!=TURN:
                coef=fraction(history[rule],len(OPTIONS))
                panel=evaluate_actions(z,v,coef)
                if rule==PROB:
                    for k,a in panel.items():np.testing.assert_allclose(a,u[k][offset(t,period)],rtol=0.,atol=1.e-11)
                d[addr+'coef']=coef;d[addr+'gain']=panel['gain'];d[addr+'net']=panel['delta']
                for j,option in enumerate(OPTIONS):
                    used=panel['active'][:,j]
                    active=q['active'][:,j]
                    results.append(dict(task=t,period=period,action=option,rule=rule,n=len(used),
                        lead_diff=int(conflict.sum()),signal=int(active.sum()),
                        disagreement=int(((keys[:,j]!=q['sign'][:,j])&active).sum()),
                        active=int(used.sum()),changed=int(panel['changed'][:,j].sum()),
                        negative=float(coef[j,0]),positive=float(coef[j,1]),
                        gain=float(panel['gain'][:,j].sum()),net=float(panel['delta'][:,j].sum())))
            history[rule].append(record(r,v))
    return d,results


def paths(t):return ROOT/(t+'.json'),STORE/(t+'.npz')


def run():
    tic=monotonic()
    cfg=dict(program=sha(Path(__file__)),ledger=sha(DONE),rules=list(RULES),
        minimum=ENOUGH,eps=TOL,seed=SEED,seeds=list(SEEDS),
        software=[sha(Path(x.__file__))for x in (value_daytrade,value_dayanswer,value_countertest)])
    if not FINISH.exists():
        files={};tally=[]
        for t in TASKS:
            f,p=paths(t)
            if not f.exists():
                h,r=assess(t)
                write_file(p,h)
                publish(f,dict(cfg=cfg,rows=r,data=sha(p)))
            j=read(f);assert j['cfg']==cfg and j['data']==sha(p)
            files[t]=sha(f);tally+=j['rows']
            print(utc(),t,round(monotonic()-tic,1),flush=True)
        publish(FINISH,dict(cfg=cfg,files=files,table=table(FINISH.with_suffix('.csv'),tally),
           utc=utc(),seconds=monotonic()-tic))
    h=read(FINISH)
    assert h['cfg']==cfg and h['table']==sha(FINISH.with_suffix('.csv'))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['fit'])
    parser.parse_args()
    run()
