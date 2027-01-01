"""An archive of paired surprises for teaching a query writer. All hints precede reward measurement."""
from value_topicviews import (SEED,SEEDS,SPEC,TASKS,OUT,Path,sha,digest,read,publish,table,np,training,monotonic,
    utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,state,history,controls,posterior,normal,
    residual,informative,strict,freeze,result,pick,snapshot,review_calibration,absent,delivery,vote,stats,metrics,
    good,re,SPACE,FIND,ISSUE,book,DESK,CROWD,press,layout,connection,tokenized,lexical,open_terms,word_index,
    scope,match,SOCIAL,RELEASES,SETUP,write,w,REVISION,SYSTEM,LIMIT,request,decode,benchmark,USUAL,PLAIN,
    HEADER_ONLY,zeros,FIELDS,clean_terms,stemming,records,csr_matrix,sha256,STAMP)
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
import value_topicviews,value_actionloss,value_speechbank,value_streamtext
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from itertools import product,chain

AREA=SPACE/'opposites'
PROOF=AREA/'discovery.json'
FIELDSHOWN=18
COST=256
SAMPLES=6
DISAGREE=6
GROUPS=3
SERVICE='public/'
PANEL='community'
EARLY='early'
MAXIMUM_AGE=14*DAY


def selection(t):
    # Oldest resolved examples for hints; keep the later period for logging actual prediction gains.
    h,z=history(t,TRAIN);log=training_log(t)
    boundary=int(log['clock'].min())
    sel=np.flatnonzero(z['end']<boundary)
    assert set(sel).isdisjoint(log['example'])
    labels=training(t)[z['ix'][sel]]
    v=dict(p=np.vstack((h['p'],z['p'][:,sel].mean(0))),y=np.r_[h['y'],labels])
    v.update({k:np.r_[h[k],z[k][sel]]for k in ('ix','times','end')})
    assert len(set(v['ix']))==len(v['ix'])and v['end'].max()<boundary
    return v,boundary


def documents(t,ix,clock):
    d=press();tickets=layout(t)
    present=defaultdict(dict)
    for i,(j,cut)in enumerate(zip(ix,clock,strict=True)):
        ids=tickets[j]
        ts=d['time'][ids]
        assert (ts<cut).all()
        for r in ids[np.argsort(-ts,kind='stable')]:
            name=SERVICE+str(d['channel'][r])
            if cut-d['time'][r]<=MAXIMUM_AGE:present[name].setdefault(i,int(r))
    return present


def sampling(d,rows):
    # A reissued identical document cannot supply another pair by remaining in the rolling index.
    ids=[];seen=set()
    for i,x in rows.items():
        a=str(d['hashes'][x])
        if a not in seen:ids.append(i);seen.add(a)
    ids=np.asarray(ids,int)
    rid=np.asarray([rows[i]for i in ids],int)
    return ids,rid


@lru_cache(1)
def panel_words(times):
    stream=word_index()
    with connection()as con:
        for_t=[]
        for cut in times:
            a,b=scope(stream,cut,DAY)
            if a==b:for_t.append(None);continue
            ref=stream['seq'][max(a,b-COST):b]
            assert np.all(stream['at'][max(a,b-COST):b]<cut)
            ix=','.join('?'for _ in ref)
            hits=Counter();n=0
            for msg,at in con.execute('select body,available from comments where seq in ('+ix+')',ref.tolist()):
                assert cut-DAY<=at<cut
                n+=1;hits.update(set(lexical(tokenized(msg))))
            assert n==len(ref)
            for_t.append((hits,n))
        return for_t


def experiences(t,h):
    d=press()
    for site,rows in sorted(documents(t,h['ix'],h['times']).items()):
        ids,rid=sampling(d,rows)
        if len(ids)<2*SAMPLES:continue
        yield site,ids,d['tokens'],d['body'][rid],d['length'][rid]
    if CROWD in book().get(t,{}):
        panel=panel_words(tuple(h['times'].tolist()))
        ids=np.array([i for i,x in enumerate(panel)if x],int)
        if len(ids)<2*SAMPLES:return
        tokens=sorted(set(chain.from_iterable(panel[i][0]for i in ids)))
        vocab={w:j for j,w in enumerate(tokens)}
        ptr=[0];idx=[];counts=[]
        for i in ids:
            hits,n=panel[i]
            for w,num in hits.items():idx.append(vocab[w]);counts.append(num)
            ptr.append(len(idx))
        x=csr_matrix((counts,idx,ptr),shape=(len(ids),len(tokens)))
        yield PANEL,ids,np.asarray(tokens),x,np.array([panel[i][1]for i in ids])


def pairs(p,y,aim):
    a=np.flatnonzero(y==aim);b=np.flatnonzero(y!=aim)
    # Assignment without replacement among outcomes. Rewards can only use a distinct subsequent period.
    overlap=np.sqrt(p.clip(0.,1.)[a])@np.sqrt(p.clip(0.,1.)[b]).T
    i,j=linear_sum_assignment(1.-overlap)
    A=a[i];B=b[j]
    w=overlap[i,j]**8
    assert np.all(y[A]==aim)and np.all(y[B]!=aim)
    return A,B,w


def scored(m,x,length,p,y,side):
    freq=x.getnnz(axis=0);idx=np.flatnonzero(freq>=SAMPLES)
    idx=idx[[good(str(m[k]))for k in idx]]
    if not len(idx):return
    u=m[idx];vals=x[:,idx].toarray().astype(float)
    xb=np.log1p(vals/(1.+length[:,None]/1000.))
    a,b,w=pairs(p,y,side)
    if len(w)<DISAGREE:return
    # Paired scores and their displaced counterparts have the same observation marginal.
    gains=[]
    for shifted in [False,True]:
        v=np.roll(xb,len(xb)//2,axis=0)if shifted else xb
        shift=(v[a]-v[b])*w[:,None]
        strength=shift.sum(0)/np.sqrt((shift**2).sum(0)+1.)
        gains.append(strength)
    def top(vals):
        order=sorted(range(len(u)),key=lambda i:(-vals[i],u[i]))
        return [[str(u[i]),round(float(vals[i]),4)]for i in order if vals[i]>0.][:FIELDSHOWN]
    teach=dict(up=top(gains[0]),down=top(-gains[0]))
    dummy=dict(up=top(gains[1]),down=top(-gains[1]))
    if min(len(v)for v in [*teach.values(),*dummy.values()])<GROUPS:return
    return dict(teaching=teach,shifted=dummy,common=top(freq[idx]),pairs=len(a),
           effective=round(float(w.sum()),4),support=len(y))


def discovery(t):
    if t not in informative():return dict(rows=[],negative=True)
    h,until=selection(t)
    rows=[]
    for site,ids,terms,x,length in experiences(t,h):
        p,y=h['p'][ids],h['y'][ids]
        for side in range(1 if p.shape[1]==2 else p.shape[1]):
            r=scored(terms,x,length,p,y,side)
            if r:rows.append(dict(**r,service=site,side=side))
    return dict(rows=rows,negative=False,settled=int(h['end'].max()),start=until,
          ids=digest(h['ix'].tolist()),n=int(len(h['y'])))


def params():
    return dict(code=sha(Path(__file__)),rules=[FIELDSHOWN,SAMPLES,DISAGREE,GROUPS,COST,MAXIMUM_AGE],
        seed=SEED,seeds=list(SEEDS),checks=[sha(x)for x in (SETUP,SOCIAL,RELEASES,payoff(),STAMP,records(TRAIN))],
        modules=[sha(Path(m.__file__))for m in (value_topicviews,value_actionloss,value_speechbank,value_streamtext)])


def run():
    tic=monotonic();spec=params()
    if PROOF.is_file():
        assert read(PROOF)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    rep={}
    for t in TASKS:
        rep[t]=discovery(t)
        print(t,len(rep[t]['rows']),sorted(set(x['service']for x in rep[t]['rows'])),round(monotonic()-tic,1))
    publish(PROOF,dict(spec=spec,examples=rep,utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':ArgumentParser().parse_args();run()
