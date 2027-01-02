"""Training-only paired audit for the archive and horizon experiment. No method selection on these estimates."""
from value_meetingfit import (np,Path,SEED,SEEDS,TASKS,sha,utc,read,monotonic,ArgumentParser,
    DEST,PROOF,STAGES,OLD,EXPAND,LONG,BOTH,MODES,ARMS,ADAPT,MATCH,ACTUAL,FORCE_KEY,ONLY,
    TEXT_MATCH,AUTO_TEXT,ROUTINE,FIXED,tag,config,frozen,results)
from value_data import training,vote
from value_pairs import reference,save_summary,REPS,BLOCKS,evaluator,patch
from value_cluereplay import TOL
import value_data,value_meetingfit,value_factorials,value_pairs

FOLDER=DEST/'audit'
DONE=FOLDER/'complete.json'
CONTRASTS=((ACTUAL,FORCE_KEY),(ADAPT,MATCH),(ACTUAL,AUTO_TEXT),(ONLY,TEXT_MATCH))
ARCHIVE=(ACTUAL,ADAPT,FORCE_KEY)
PRIMARY=(*((tag(BOTH,l),tag(BOTH,r))for l,r in CONTRASTS),
     *((tag(BOTH,k),tag(OLD,k))for k in ARCHIVE),
     (tag(BOTH,ADAPT),ROUTINE),(tag(BOTH,ADAPT),FIXED))
SECONDARY=(*((tag(m,l),tag(m,r))for l,r in CONTRASTS for m in MODES[:-1]),
     *((tag(m,k),tag(OLD,k))for k in ARMS for m in MODES[1:]if not (m==BOTH and k in ARCHIVE)),
     *((tag(BOTH,k),tag(m,k))for m in (EXPAND,LONG)for k in ARCHIVE),
     *((tag(BOTH,k),b)for k in (ACTUAL,FORCE_KEY,MATCH,ONLY)for b in (ROUTINE,FIXED)))
EFFECTS={'library':(-.5,.5,-.5,.5),'horizon':(-.5,-.5,.5,.5),'interaction':(1.,-1.,-1.,1.)}
NORMAL=('articles','quantities','replaced','new','miss','informative','active','changed')


def versions():
    return dict(seed=SEED,seeds=list(SEEDS),reps=REPS,blocks=list(BLOCKS),table=sha(PROOF),
         program=sha(Path(__file__)),primary=list(map(list,PRIMARY)),other=list(map(list,SECONDARY)),
         interactions={k:list(v)for k,v in EFFECTS.items()},archives=list(ARCHIVE),modes=list(MODES),
         modules=[sha(Path(m.__file__))for m in (value_data,value_meetingfit,value_factorials,value_pairs,evaluator)],
         scope='Earlier repeated training dates, fixed receipts, isolated passage swaps, exploratory only.')


def verify(t,d):
    h=frozen(t)
    for key in ('ids','times','stages','ix','dates'):np.testing.assert_equal(h[key],d[key])
    assert len(set(d['arms']))==len(d['arms'])==len(ARMS)*len(MODES)+2
    index=list(d['arms']).index
    for k in (*ARMS,FIXED,ROUTINE):
        j=list(h['arms']).index(k)
        i=index(k if k in (FIXED,ROUTINE)else tag(OLD,k))
        for q in ('p','pred','articles','quantities'):np.testing.assert_equal(h[q][j],d[q][i])
        if k in ARMS:
            for m in MODES:
                b=index(tag(m,k))
                for q in ('articles','quantities'):np.testing.assert_equal(d[q][b],d[q][i])
                carry=d['key'][i]==d['key'][b]
                for q in ('p','pred'):np.testing.assert_equal(d[q][i][:,carry],d[q][b][:,carry])
    for a,b in CONTRASTS:
        for m in MODES:
            for q in ('articles','quantities'):
                np.testing.assert_equal(d[q][index(tag(m,a))],d[q][index(tag(m,b))])


def movement(t,d,y):
    idx=list(d['arms']).index
    output=[];request=[]
    assert len(set((*PRIMARY,*SECONDARY)))==len(PRIMARY)+len(SECONDARY)
    for k in STAGES:
        select=d['stages']==k
        size=lambda v:int((select&v).sum())
        for j,a in enumerate(d['arms']):
            request.append(dict(task=t,stage=k,method=a,n=int(select.sum()),
               **{v:size(d[v][j])for v in NORMAL},unapplied=size(d['articles'][j]&~d['active'][j])))
        for a,b in (*PRIMARY,*SECONDARY):
            j,h=idx(a),idx(b)
            flip=(d['pred'][j]!=d['pred'][h]).any(axis=0)
            moved=(abs(d['p'][j]-d['p'][h])>TOL).any(axis=(0,2))
            paid=d['articles'][j]&d['articles'][h]
            changed=d['key'][j]!=d['key'][h]
            left=vote(d['pred'][j],d['p'].shape[-1]);right=vote(d['pred'][h],d['p'].shape[-1])
            output.append(dict(task=t,stage=k,left=a,right=b,n=int(select.sum()),paired=size(paid),
              changed_text=size(paid&changed),filled=size(paid&d['miss'][h]&~d['miss'][j]),
              displaced=size(paid&changed&~d['miss'][h]&~d['miss'][j]),probability=size(moved),
              flips=size(flip),text_flips=size(paid&changed&flip),majority=size(left!=right),
              fixes=size((left==y)&(right!=y)),harms=size((right==y)&(left!=y))))
    return output,request


def bootstrap(samples,y,reps=REPS,blocks=BLOCKS):
    default=evaluator.record
    crossed=[]
    def note(out,t,block,observations,by_seed,correct):
        default(out,t,block,observations,by_seed,correct)
        for k in ARCHIVE:
            cells=tuple(tag(m,k)for m in MODES)
            with patch.multiple(value_factorials,ARMS=cells,DIRECTIONS=EFFECTS):
                contrasts=value_factorials.cross(observations,tuple(evaluator.ARMS),len(ARCHIVE)*len(EFFECTS))
            crossed.extend(dict(task=t,block=block,setting=k,**a)for a in contrasts)
    with patch.object(evaluator,'record',note):
        out=reference(samples,y,PRIMARY,SECONDARY,reps=reps,blocks=blocks)
    return out|dict(cross=crossed)


def audit():
    start=monotonic();spec=versions()
    if not DONE.exists():
        assert read(PROOF)['cfg']==config()
        data={};target={};movement_rows=[];counts=[]
        for t in TASKS:
            d=results(t)
            verify(t,d)
            data[t]=d;target[t]=training(t)[d['ix']]
            a,b=movement(t,d,target[t]);movement_rows.extend(a);counts.extend(b)
        out=bootstrap(data,target)
        for r in out['paired']:
            if r['primary']:
                print(r['left'],r['right'],*[None if r[k]is None else round(r[k]*100,5) for k in
                     ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')],
                     r['fixes'],r['harms'],r['mcnemar_p'],flush=True)
        save_summary(FOLDER,out|dict(movement=movement_rows,orders=counts),spec,start)
    g=read(DONE)
    assert g['spec']==spec and all(sha(FOLDER/(k+'.csv'))==v for k,v in g['files'].items())


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit'])
    p.parse_args()
    audit()
