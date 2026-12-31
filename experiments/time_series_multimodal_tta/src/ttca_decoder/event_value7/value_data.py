"""Read only the original training prefix. Preserve past forecasts and their actual information times."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'event_replay7'))
import replay_data as old
from replay_data import (TASKS,SEEDS,SEED,SPEC,WINDOWS,ROOT,check,utc,read,sha,digest,publish,table,
    save_npz,Engine,np,stats,vote,permutation,Counter,defaultdict,monotonic,lru_cache,ArgumentParser)
from audit_fit import prefix
from study_config import HIST,RUN as POLICY
from registry import library,align
from cohort import Task,CONFIG
from density import Density
from decision_credit import coefficients
from scores import matrices
import paper_inputs
from contextlib import nullcontext
from unittest.mock import patch

CACHE=old.CACHE.parent/'value_v1'
OUT=ROOT/'timecap_event_value7_qwen35_9b_h64_r8_lr2e4_bs2_tok48_s2022-26'
FREE=ROOT/'timecap_event_free7_qwen35_9b_h64_b2_tok48_s2022-26'
STREAM=ROOT/'timecap_event_stream7_qwen35_9b_h64_b2_tok48_s2022-26'
BASE=OUT/'background'
SETUP=BASE/'complete.json'
PARTS=('fit','cal','review')
DAY=86400


def limits(t):
    n=int(read(WINDOWS/'preflight.json')['tasks'][t]['n_train'])
    return 3*n//5,4*n//5,n


def input_path(t):
    file=WINDOWS/'encoder'/(t+'.npz')
    assert sha(file)==read(WINDOWS/'preflight.json')['tasks'][t]['sha256']
    return file


def training(t):
    """An exclusive end: no outcome from the final fifth can enter fitting/calibration."""
    return prefix(input_path(t),'train_y',limits(t)[1]).ravel().astype(int)


def fixed(t):
    rec=POLICY/'cal/background'/(t+'.json')
    assert read(rec.parent/'complete.json')['files'][t]==sha(rec)
    return read(rec)['choice']['semantic']


def timelines(t):
    a,b,n=limits(t)
    src=input_path(t)
    window={k:prefix(src,k,n).ravel() for k in ('ids','dates','texts')}
    with np.load(src,allow_pickle=False) as z:
        shape=z['x'].shape[1:]
    hist=HIST/'vectors'/(t+'_history.npz')
    rec=read(hist.with_suffix('.json'))
    assert rec['output']==sha(hist) and rec['model']=='Qwen3-Embedding-0.6B'
    np.testing.assert_array_equal(window['ids'],prefix(hist,'ids',n).ravel())
    k=len(SPEC[t]['classes'])
    m=a-1
    window.update(x=prefix(src,'x',n).reshape(n,*shape),tr=np.arange(m),
                  train_y=prefix(src,'train_y',m).ravel().astype(int),logits=np.empty((0,k)))
    with patch.object(paper_inputs,'history',return_value=nullcontext(window)):
        d=paper_inputs.base(t,True)
    feeds,clocks,days=library(False)
    ts=clocks[t][:n].copy()
    dates=days[t][:n].copy()
    np.testing.assert_array_equal(dates,d.dates.astype('datetime64[D]').astype(int)*DAY)
    calendar=SPEC[t]['calendar']
    # Exact benchmark horizons. Trading-day labels mature at the close of the forecast session.
    if calendar=='C1':lo,hi=dates,dates+DAY
    elif calendar=='C3':lo,hi=dates,dates+7*DAY
    else:lo,hi=ts,clocks[t][1:n+1].copy()
    assert np.all(ts<=lo) and np.all(lo<hi)
    names=fixed(t)
    tools=[]; available=[]
    for s in names:
        vals,obs=align(next(f for f in feeds if f.name==s),ts,dates)
        assert np.all(obs<=ts)
        tools.append(vals); available.append(obs)
    obj=Task(SPEC[t]['question'],tuple(SPEC[t]['classes']),d.x,d.h,prefix(hist,'vector',n).astype(float),
          d.cuts,window['texts'],d.target,d.y,tuple(names),tuple(tools),ts)
    result=dict(ids=d.ids,dates=d.dates,summary=window['texts'],times=ts,start=lo,end=hi,fields=names,
                seeds=SEEDS,observed=np.stack(available,axis=1))
    return obj,result


def restored(t,bank,source):
    ids={str(u):j for j,u in enumerate(bank['ids'])}
    files={}
    def reuse(path,source_name,hash_,extra=False):
        assert sha(path)==hash_
        files[source_name]=hash_
        with np.load(path,allow_pickle=False) as z:
            ix=np.array([ids[str(i)] for i in z['ids']])
            assert np.all(np.diff(ix)>0)
            np.testing.assert_array_equal(z['dates'],bank['dates'][ix])
            np.testing.assert_array_equal(z['times'],bank['times'][ix])
            np.testing.assert_array_equal(z['fields'],bank['fields'])
            np.testing.assert_array_equal(z['summary'],bank['summary'][ix])
            valid=(z['pred']>=0).all(0)
            j=ix[valid]
            assert np.all(source[j]=='support')
            source[j]=source_name
            if extra:
                off,slope=coefficients(Engine(z['warm'],z['p']),z['p'])
            else:
                off,slope=z['off'],z['slope']
            for k,v in (('p',z['p']),('pred',z['pred']),('off',off),('slope',slope)):
                bank[k][:,j]=v[:,valid]
    for name,folder in [('stream',STREAM/'base'),('free',FREE/'baseline')]:
        path=folder/(t+'.npz')
        reuse(path,name,read(path.with_suffix('.json'))['data'])
    for tag in old.PARTS:
        path=old.data_file(t,tag)
        reuse(path,'replay_'+tag,old.check()['files'][tag+'/'+t],True)
    return files


def prepare(t):
    begin=monotonic()
    path=BASE/(t+'.npz')
    note=path.with_suffix('.json')
    if note.exists():
        assert read(note)['hash']==sha(path)
        return read(note)
    a,b,n=limits(t)
    d,z=timelines(t)
    k=len(SPEC[t]['classes'])
    source=np.full(n,'support',dtype='U24')
    stage=np.full(n,'fit',dtype='U8');stage[a:b]='cal';stage[b:]='review'
    z.update(stage=stage,source=source)
    for key in ('p','off','slope'):
        z[key]=np.full((len(SEEDS),n,k),np.nan)
    z['pred']=np.full((len(SEEDS),n),-1,dtype=int)
    files=restored(t,z,source)
    assert np.all(source[a:b]=='replay_replay') and np.all(source[b:]=='support')
    assert np.max(z['end'][:d.m])<min(z['times'][b:])
    # Only the previously absent fixed-regular final segment is computed.
    ix=np.arange(b,n)
    coverage=(z['observed'][ix]>0).all(1)
    plan=[(0,1) if ok else () for ok in coverage]
    p=np.stack([Density(d,d.m,s,CONFIG).issue(ix,plan,text=True) for s in SEEDS])
    warm=z['p'][:,b-64:b].mean(0) if b-a>=64 else z['p'][:,a:b].mean(0)
    engine=Engine(warm,p)
    off,slope=coefficients(engine,p)
    z['p'][:,ix],z['off'][:,ix],z['slope'][:,ix]=p,off,slope
    z['pred'][:,ix]=(off+slope*p).argmax(-1)
    source[b:]='fixed_review'
    mask=source!='support'
    assert np.all(z['times'][mask]>0)
    for k0 in ('p','off','slope'):
        assert np.isfinite(z[k0][:,mask]).all()
    np.testing.assert_array_equal((z['off'][:,mask]+z['slope'][:,mask]*z['p'][:,mask]).argmax(-1),z['pred'][:,mask])
    np.testing.assert_allclose(z['p'][:,mask].sum(-1),1.,rtol=0,atol=1.e-9)
    # The screening period is fully contained in the first 60 percent. No late outcomes.
    train=np.flatnonzero(mask & (stage=='fit') & (z['end']<int(z['times'][a])))
    y=training(t)[train]
    pred=z['pred'][:,train]
    majority=vote(pred,k)
    info=permutation(y,majority,k)
    f1,kappa,ba,_=matrices(y,majority[None],k,np.ones((1,len(y))))[0,0,:4]
    valid=bool(len(train)>30 and kappa>0 and info['role']=='informative')
    values=stats(y,pred,z['p'][:,train]).mean(0)
    screen=dict(task=t,n=len(train),kappa=float(kappa),balanced_accuracy=float(ba),macro_f1=float(values[0]),
            auroc=float(values[4]) if np.isfinite(values[4])else None, eligible=valid,**info)
    counts=dict(Counter(source.tolist()))
    result=dict(task=t,hash=save_npz(path,**z),parents=files,rows=n,fit=a,cal=b-a,review=n-b,counts=counts,
        review_missing=int((~coverage).sum()),seed=SEED,seeds=SEEDS,regular=fixed(t),screen=screen,fit_prefix=d.m,
        utc=utc(),seconds=monotonic()-begin,source=sha(Path(__file__)),input=sha(input_path(t)))
    publish(note,result)
    return result


@lru_cache(None)
def data(t):
    p=BASE/(t+'.npz')
    assert read(p.with_suffix('.json'))['hash']==sha(p)
    with np.load(p,allow_pickle=False) as z:return dict(z)


def positions(t,part):
    z=data(t)
    return np.flatnonzero((z['source']!='support')&(z['stage']==part))


def targets(part):
    for t in TASKS:
        for i in positions(t,part):yield t,int(i)


def main():
    if SETUP.exists():
        assert read(SETUP)['screen']==sha(BASE/'preflight.csv')
        return
    rows=[prepare(t) for t in TASKS]
    screen=table(BASE/'preflight.csv',[r['screen'] for r in rows])
    counts={k:sum(r[k]for r in rows) for k in ('rows','fit','cal','review')}
    counts['support']=sum(x['counts']['support'] for x in rows)
    assert [counts[k]for k in ('rows','fit','cal','review')]==[5339,3201,1067,1071]
    publish(SETUP,dict(inputs={t:sha(BASE/(t+'.json'))for t in TASKS},counts=counts,screen=screen,
             seeds=SEEDS,eligible=[r['task'] for r in rows if r['screen']['eligible']],utc=utc(),
             paper_access=False,review_labels_read=False,prior_exposure='repeated development, including older select study'))
    print(counts)
    print((BASE/'preflight.csv').read_text())


if __name__=='__main__':
    ArgumentParser().parse_args()
    main()
