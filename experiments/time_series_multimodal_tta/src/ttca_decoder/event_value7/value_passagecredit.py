"""A query-blind reader keyed by two actual passages. Split the predictive return into two interventions."""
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
from scipy.linalg import solve
from value_fragmentindex import text
from value_actionloss import UNIT
import value_actionloss,value_singletest

MEMO=FIRST_DIR/'feedback.json'
DYNAMIC='contrast'
TYPICAL='typical'
ABSOLUTE='raw'
BLIND='question_in_doc'
TASK_FIRST='topic_only'
CUE_FIRST='cue_only'
STATIC='official'
TREAT='proposal'
REFERENCE='reference'
FAMILY=(REFERENCE,TASK_FIRST,CUE_FIRST,TREAT)
LAMBDA=1.


def design(t,answers):
    pool={};lookup={};q=SPEC[t]['question']
    def key(a,b):
        if not a or not b:return -1
        return pool.setdefault((a,b),len(pool))
    defaults=[key(x,y)for _,x,y in automatic(t)]
    for r in answers:
        if r['t']!=t:continue
        a,b=r['topic'],r['phrase']
        lookup[r['slot'],r['arm']]=(defaults[0],key(a,q),key(q,b),key(a,b))
    return list(pool),lookup,defaults


def requests(t,s,ix,menu,vector):
    d=retrieve(t,s,ix,menu,vector)
    time=load(s)['time']
    clk=state(t,s);row=np.searchsorted(clk['ix'],ix)
    np.testing.assert_array_equal(clk['ix'][row],ix)
    seen=d['chosen']>=0
    clocks=np.where(seen,time[d['chosen']],0)
    assert np.all(clocks<clk['times'][row,None])
    assert np.all(~seen|((clk['times'][row,None]-clocks)<=MAX_AGE))
    # Each query has the same set of eligible articles. A missing result is shared.
    assert np.all(seen==seen[:,:1])
    return d|dict(clock=clocks)


def weight(x):
    out=np.zeros(x.shape[:2])
    for i,r in enumerate(x):
        _,ix=np.unique(r,axis=0,return_index=True)
        keep=ix[np.any(r[ix]!=0.,axis=1)]
        if len(keep):out[i,keep]=1./len(keep)
    return out


def fit(x,w,prob,y,penalty=LAMBDA):
    # One observation per date. A shared scalar Fisher approximation on the centered class subspace.
    n,m,h=x.shape;k=prob.shape[1]
    i,j=np.nonzero(w)
    if len(i)==0:return np.zeros((h,k))
    v=x[i,j].astype(float)
    z=np.eye(k)[y]-prob
    c=np.column_stack([np.ones(n),prob[:,:-1]])
    v-=c[i]@np.linalg.solve((c[i].T*w[i,j])@c[i]+np.diag([1.e-8]+[RIDGE]*(k-1)),
                      (c[i].T*w[i,j])@v)
    mass=(1.-np.square(prob).sum(1))/(k-1)
    prec=(v.T*(w[i,j]*mass[i]))@v
    rhs=(v.T*w[i,j])@z[i]
    beta=solve(prec+penalty*np.eye(h),rhs,assume_a='pos',check_finite=False)
    return beta-beta.mean(1,keepdims=True)


def scale(x,beta):
    step=x@beta
    return step/np.maximum(1.,np.abs(step).max(-1,keepdims=True)/MAXIMUM)


def features(s,d,view=DYNAMIC):
    x=values(s,d,style=view)
    return normalize(x)


def steps(z,x,phase):
    w=weight(x);p=z['p'].mean(0)
    hold=[]
    for before,j in batches(z):
        if z['phase'][j[0]]!=phase:continue
        assert np.all(z['phase'][j]==phase)and z['end'][before].max()<z['times'][j[0]]
        beta=fit(x[before],w[before],p[before],z['y'][before])
        movement=scale(x[j],beta)
        h=pay(subset_(z,j),movement)
        hold.append(h|dict(index=j,ids=z['ids'][j],through=np.full(len(j),z['end'][before].max()),
                           magnitude=np.max(np.abs(movement),axis=-1)))
    d={k:np.concatenate([u[k]for u in hold])for k in hold[0]}
    assert np.all(d['through']<z['times'][d['index']])
    return d


def evidence(h,key):
    n=len(h['brier']);scores=h['brier'];net=h['net']
    out={}
    for j,v in enumerate(FAMILY):
        a=key[j]
        out[v]=dict(active=int(h['active'][:,a].sum()),gain=float(scores[:,a].sum()),
                    net=float(net[:,a].sum()))if a>=0 else dict(active=0,gain=0.,net=0.)
    if min(key)>=0:
        a,b,c,d=key
        for field,values_ in (('gain',scores),('net',net)):
            topic=.5*(values_[:,b]-values_[:,a]+values_[:,d]-values_[:,c])
            words=.5*(values_[:,c]-values_[:,a]+values_[:,d]-values_[:,b])
            np.testing.assert_allclose(topic+words,values_[:,d]-values_[:,a],atol=1.e-10)
            for label,x in [('subject',topic),('phrase',words)]:
                out.setdefault(label,{})[field]=float(x.sum())
                if field=='gain':
                    out[label].update(benefit=int((x>TOL).sum()),loss=int((x< -TOL).sum()))
    return out


def message(archive,j):
    if j<0:return ''
    return ' '.join(text(int(archive['j'][j])).split())[:220]


def snippets(d,h,key):
    if min(key)<0:return {}
    a,b,c,r=key
    assert np.array_equal(d['owner'][:,r],d['owner'][:,b])
    result={};archive=load(EARLY)
    for label,left,right in ((TOPIC,r,c),(TEXT,r,b)):
        advantage=h['brier'][:,left]-h['brier'][:,right]
        showing=advantage[h['active'][:,left]|h['active'][:,right]]
        if not len(showing):continue
        pairs=[]
        for order in (1,-1):
            i=int(np.argmax(order*advantage))
            if order*advantage[i]<=TOL:continue
            j=h['index'][i]
            x,y=d['chosen'][j,[left,right]]
            pairs.append(dict(at=int(j),credit=float(advantage[i]),chosen=message(archive,x),peer=message(archive,y)))
        result[label]=pairs
    return result


def activity(t,vector,raw):
    z0=combine(t);z=subset_(z0,np.flatnonzero(z0['phase']==0))
    menu,keys,_=design(t,raw)
    d=requests(t,EARLY,z['ix'],menu,vector)
    x=features(EARLY,d)
    h=steps(z,x,0);i=h['index']
    assert z['end'].max()<min(prior(t,TRAIN)['times'])
    lessons={};rows=[]
    for r in raw:
        if r['t']!=t:continue
        j=r['slot'];key=keys[j,FIRST]
        q=evidence(h,key)
        same=0;change=0
        if min(key)>=0:
            a,b,c,f=key
            same=int((d['chosen'][i,f]!=d['chosen'][i,b]).sum())
            change=int((d['owner'][i,f]!=d['owner'][i,c]).sum())
        lessons[str(j)]=dict(question=r,n=len(i),matched=same,changed=change,values=q,
                       examples=snippets(d,h,key))
        rows.append(dict(task=t,slot=j,n=len(i),question=r['topic_status'],terms=r['word_status'],
               changed_doc=change,changed_segment=same,
               **{u+'_'+v:q.get(u,{}).get(v,'')for u in (*FAMILY,TOPIC,TEXT)for v in ('gain','net')}))
    print(utc(),t,len(i),len(menu),len(rows),flush=True)
    return lessons,rows


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),library=sha(note(EARLY)),
        vector=sha(META/(SEARCH+'.json')),prompts=sha(TOPICS),bound=MAXIMUM,ridge=RIDGE,penalty=LAMBDA,
        block=UNIT,stages=[EARLY],scripts=[sha(Path(m.__file__))for m in
         (value_actionloss,value_publicationindex,value_meaningbank,value_singletest)])


@lru_cache(1)
def grade():
    tic=monotonic();f=MEMO;spec=config()
    if not f.exists():
        raw=saved();vector=probes(SEARCH,raw);result_={};report=[]
        for t in TASKS:
            if t not in eligible():continue
            lesson,logs=activity(t,vector,raw)
            result_[t]=lesson;report.extend(logs)
        publish(f,dict(spec=spec,lessons=result_,key=digest(result_),seconds=monotonic()-tic,
              records=table(f.with_suffix('.csv'),report),utc=utc()))
    q=read(f);assert q['spec']==spec and q['key']==digest(q['lessons'])
    return q['lessons']


if __name__=='__main__':
    ArgumentParser().parse_args()
    grade()
