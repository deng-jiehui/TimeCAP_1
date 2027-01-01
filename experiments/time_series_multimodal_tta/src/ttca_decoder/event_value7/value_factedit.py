"""Hold the claim, recipient, cut, prior, question and update rule constant when exchanging evidence."""
from value_data import (SEED,SEEDS,TASKS,np,sha,Path,read,publish,table,monotonic,utc,ArgumentParser)
from value_trials import freeze,mark,pick,result,review_calibration,strict
from value_facttrade import (TRIAL as PREVIOUS,PROPOSITION,OBSERVER,BODY,COVER,VISIBLE,ROUTES,
    PERSON,ROBOT,PEER,FIX,TRAIN,CLOSE,PHASES,TREAT,RAW,MECHANICAL,AUTHORED,MISTAKE,
    PRIOR,PRIMARY,CLOUD,hypotheses,values,paid,prior,base,accept,apply,responses,take,columns,
    testimony,substitute)
import value_facttrade,value_factfinder,value_conditionedvoice,value_factscope

NAME='factedit'
METHOD=PROPOSITION
SOURCE=PREVIOUS[METHOD]
REPORT=OBSERVER/'edit'
PAIRS=(PERSON,ROBOT,PEER,FIX)
VERSIONS=(AUTHORED,RAW,MECHANICAL)
FULL='offered'
DELETED='removed'
SEPARATED='necessary'


def essential(x,w):
    # A changed confidence in the same sign does not establish necessity for a categorical reading.
    return np.isfinite(x)&(~np.isfinite(w)|(np.sign(x)!=np.sign(w)))


def arms(i,rows,lookups):
    # Compare alternative queries about the SAME assertion. No change of wording can create a claim.
    for j in np.unique(i[i>=0]):
        assert rows[j]['form']==AUTHORED and rows[j]['arm']==MISTAKE
    yield AUTHORED,i
    for tag in (RAW,MECHANICAL):
        cand=substitute(rows,lookups[tag],i)
        for a,b in set(zip(i,cand)):
            if b<0:continue
            assert a>=0 and rows[a]['topic']==rows[b]['topic'] and rows[b]['arm']==MISTAKE
            assert rows[a]['fact']==rows[b]['fact'] and rows[b]['form']==tag
        yield tag,cand


def switch(v,q,recipient,donor):
    # Missing alternatives are paid failed requests instead of exclusions. Do not change recipient IDs.
    assert len(recipient)==len(donor)==len(q) and np.array_equal(q.shape,v.shape)
    assert not np.any((recipient<0)&(donor>=0))
    x=np.full_like(v,np.nan);observed=np.zeros_like(q)
    valid=np.flatnonzero((recipient>=0)&(donor>=0))
    j=recipient[valid];k=donor[valid]
    x[valid,j]=v[valid,k];observed[valid,j]=q[valid,k]
    assert not np.any(np.isfinite(x)&~observed)
    return x,observed


def protect(step,seen):
    assert step.shape[:2]==seen.shape
    return np.where(seen[:,:,None],step,0.)


def describe(t,tag,assignment,donor,got,x,m,d,z,item):
    req=assignment>=0
    yes=take(got,assignment)
    heard=take(np.isfinite(x),assignment)
    without=take(np.isfinite(m),assignment)
    changes=take(essential(x,m),assignment)
    moved=(item['step']>0).any(0)
    flip=(item['pred']!=z['pred']).any(0)
    assert np.all(req>=yes)and np.all(yes>=heard)and np.all(yes>=without)
    assert np.all(heard>=changes)and np.all(yes>=moved)and np.all(moved>=flip)
    doc=take(d['segment'],donor)
    assert np.all(doc[yes]>=0)
    return dict(task=t,arm=tag,n=len(req),requests=int(req.sum()),unavailable=int((req&(donor<0)).sum()),
          misses=int((req&~yes).sum()),hits=int(yes.sum()),segments=len(set(doc[yes])),
          stated=int(heard.sum()),after=int(without.sum()),essential=int(changes.sum()),used=int(moved.sum()),
          retained=int((yes&~moved).sum()),changes=int(flip.sum()))


def forecast(t,s):
    reference=result(SOURCE,t,s)
    plans,d=hypotheses(METHOD,t,s)
    heads=columns(METHOD,plans)
    memory=paid(METHOD,t,VISIBLE)
    x,ok=values(METHOD,t,s,VISIBLE,BODY)
    m,same=values(METHOD,t,s,VISIBLE,COVER)
    np.testing.assert_array_equal(ok,same)
    identified=value_factscope.eligibility(t,s)
    assert not (identified&(d['segment']<0)).any()
    step,_=responses(METHOD,t,s,VISIBLE,BODY)
    deleted,_=responses(METHOD,t,s,VISIBLE,COVER)
    a,_=values(METHOD,t,TRAIN,VISIBLE)
    z0,ix,y=prior(t)
    p=z0['p'][:,ix].mean(0)
    q=base(t,s,PRIOR)['p'].mean(0)
    outputs={};rows=[]
    for k in ROUTES:
        z=base(t,s,k)
        np.testing.assert_array_equal(reference['ids'],z['ids'])
        outputs[k]=pick(reference,k)
        for branch in PAIRS:
            name=k+'_'+branch
            old=pick(reference,name)
            i=old['request'][0]
            for title,beta in [(FULL,step),(DELETED,deleted),(SEPARATED,protect(step,essential(x,m))),
                               ('pinned',protect(step,identified))]:
                output=accept(z,i,ok,beta,memory)
                strict(z,output)
                label=name+'_'+title
                if title==FULL:
                    for col in old:np.testing.assert_array_equal(output[col],old[col])
                outputs[label]=output
                rows.append(describe(t,label,i,i,ok,x,m,d,z,output))
            if branch not in (PERSON,FIX):continue
            # Wording-only intervention at matched delivery. Keep both old forecast models and paid
            # dates. On a one-sided miss neither reader receives a document, but both keep the fee.
            controls=list(arms(i,plans,heads))
            packages=[(tag,c,*switch(x,ok,i,c),switch(m,ok,i,c)[0])for tag,c in controls]
            together=np.logical_and.reduce([h for _,_,_,h,_ in packages])
            for tag,c,g,h,rm in packages:
                r=apply(p,y[ix],a[ix],q,g)
                if tag==AUTHORED:
                    np.testing.assert_allclose(take(r,i),take(step,i),atol=1.e-12)
                for equal in (False,True):
                    allowed=together if equal else h
                    output=accept(z,i,allowed,protect(r,allowed),memory)
                    strict(z,output)
                    label=name+'_'+('even_'if equal else 'raw_')+tag
                    if tag==AUTHORED and not equal:
                        for col in old:np.testing.assert_array_equal(output[col],old[col])
                    outputs[label]=output
                    rows.append(describe(t,label,i,c,allowed,np.where(allowed,g,np.nan),
                                  np.where(allowed,rm,np.nan),d,z,output)|
                                  dict(withheld=int(take(h&~allowed,i).sum())))
    for row in rows:row.setdefault('withheld',0)
    path=REPORT/s/(t+'.json')
    if path.exists():assert read(path)==rows
    else:publish(path,rows)
    return outputs


def config(s):
    return dict(stage=s,seed=SEED,seeds=list(SEEDS),source=sha(mark(SOURCE,s)),
          algorithm=sha(Path(__file__)),reading=VISIBLE,controls=list(VERSIONS),fixed=[sha(Path(mod.__file__))
          for mod in (value_facttrade,value_conditionedvoice,value_factfinder,value_factscope)],
          inputs=[sha(testimony(s,g,v))for g in TREAT for v in (BODY,COVER)])


def run(s):
    tic=monotonic();p=REPORT/s/'complete.json';spec=config(s)
    freeze(NAME,s,spec,forecast,False)
    if not p.exists():
        rows=[r for t in TASKS for r in read(p.parent/(t+'.json'))]
        publish(p,dict(spec=spec,trial=sha(mark(NAME,s)),ledger=table(p.with_suffix('.csv'),rows),
                  utc=utc(),seconds=monotonic()-tic))
    assert read(p)['spec']==spec and read(p)['ledger']==sha(p.with_suffix('.csv'))
    if s==CLOSE:review_calibration(NAME)


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('phase',choices=PHASES)
    run(parser.parse_args().phase)
