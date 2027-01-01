"""Change only the selected article, holding forecast, gate, probe, normalizer and likelihood fixed."""
from value_foilpolicy import (SEED,SEEDS,TASKS,Path,read,sha,utc,digest,publish,table,ArgumentParser,
      monotonic,OUT,np,limit,history,SELECT,AUTO,stamp,load,training,posterior,vote,role,reach,
      STAGES,freeze,review_calibration,strict,absent,pick,mark,result,delivery,choose,choose_again,
      DEFAULT,MAIN,MODE,CONTROL,TRIAL as INITIAL)
from value_foilread import earlier,scan,corrections
from value_foilscan import frozen,DB,sqlite3,Vectors,closing,vectors,catalogue
from value_trials import FIELDS
import value_foilpolicy,value_foilscan,value_foilread

TRIAL='foilsub'
SWAPS=(*CONTROL,*AUTO,'plus','minus','either','extreme')
OTHER=('title','previous')


def lookup(d,j,u):
    k=SELECT.index(u)
    return d['idx'][:,j,k],d['values'][:,j,k]


def exchange(x,group,doc,original,swap):
    a=lookup(x,doc,DEFAULT)
    if swap in SELECT:return lookup(x,doc,swap)
    if swap=='title':return a[0],a[1][:,[2,3,2,3]]
    if swap=='previous':
        active=(a[0]>=0)&group
        idx=np.maximum.accumulate(np.where(active,np.arange(len(active)),-1))
        ix=np.r_[-1,idx[:-1]]
        valid=(ix>=0)&active
        assert (ix[valid]<np.flatnonzero(valid)).all()
        return a[0],np.where(valid[:,None],a[1][ix],np.nan)
    # A different proposal retrieves an article, which the ORIGINAL pair then reads.
    idx=lookup(x,swap,DEFAULT)[0]
    return idx,evidence(idx,original)


def evidence(ids,direction):
    diff=np.zeros((len(ids),2))
    valid=ids>=0
    diff[valid]=vectors()[ids[valid]]@direction.T
    return np.column_stack((diff,np.zeros_like(diff)))


def pass_through(z,gate,plan,focus,observed,change):
    mask=gate['request'][0]>=0
    used=np.zeros_like(z['p'][0]);used[:,focus]=change
    side=role(z,used)
    signs=plan['v']['body']
    take=mask&observed&np.where(side<0,signs[0],signs[1])&(side!=0)
    return delivery(z,gate['request'][0],gate['asked'][0],mask&observed,np.where(take[:,None],used,0.))


def delta(h,z,past,live,focus):
    i,tx=past;j,x=live
    good=np.r_[i>=0,j>=0][:,None,None]
    def diff(x):return (x[:,0]-x[:,1])[:,None,None]
    a,b,_=corrections(h,z,diff(tx),diff(x),np.array([focus]),good)
    return a.ravel()if b[0,0]>0 else np.zeros(len(j))


def suite(t,s):
    z,d=load(t,s);source=result(INITIAL,t,s);base=pick(source,'agent')
    out=dict(routine=absent(z),agent=base)
    for g in ('auto','bare','definition','dictionary'):out[g]=pick(source,g)
    for g in (*SWAPS,*OTHER):out['find_'+g]=absent(z)
    for g in CONTROL:out['read_'+g]=absent(z)
    assigned=base['request'][0]>=0
    plan=choose(t,s,'agent',(DEFAULT,),(MAIN,),MODE)
    if not assigned.any():
        for g in ('find_'+v for v in (*SWAPS,*OTHER)):out[g]=base
        for g in CONTROL:out['read_'+g]=base
        return out
    j=plan['j'];c=d['focus'][j]
    h,z,past,live=earlier(t,s,scan)
    tx=lookup(past,j,DEFAULT);rx=lookup(live,j,DEFAULT)
    self_check=delta(h,z,tx,rx,c)
    np.testing.assert_allclose(d['correction'][0,:,j,SELECT.index(DEFAULT)],self_check,atol=2.e-12)
    check=pass_through(z,base,plan,c,rx[0]>=0,self_check)
    for k in FIELDS:np.testing.assert_allclose(check[k],base[k],atol=2.e-12)
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        dirs=frozen(d['layout'],Vectors(db))[:,:,0]
    for g in (*SWAPS,*OTHER):
        swap=g
        if g in CONTROL:
            new=choose_again(d,plan,g)
            if new is None or not d['layout'][new['j']]['valid']:continue
            swap=new['j'];r=dirs[swap]
            # Same selected documents in the training set and at inference. Only the measuring pair changes.
            old=tx[0],evidence(tx[0],r)
            latest=rx[0],evidence(rx[0],r)
            out['read_'+g]=pass_through(z,base,plan,c,rx[0]>=0,delta(h,z,old,latest,c))
        a=exchange(live,assigned,j,dirs[j],swap)
        arr=delta(h,z,tx,a,c)
        # Request records which query was actually used, including missed retrieval.
        item=pass_through(z,base,plan,c,a[0]>=0,arr)
        if isinstance(swap,int):item['request']=np.where(item['request']>=0,swap,-1)
        strict(z,item);out['find_'+g]=item
    return out


def params(s):
    return dict(program=sha(Path(__file__)),helpers=[sha(Path(m.__file__))for m in
          (value_foilpolicy,value_foilscan,value_foilread)],seed=SEED,seeds=list(SEEDS),
          original=sha(mark(INITIAL,s)),cards=sha(stamp(s)),stage=s)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STAGES);s=p.parse_args().stage
    freeze(TRIAL,s,params(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
