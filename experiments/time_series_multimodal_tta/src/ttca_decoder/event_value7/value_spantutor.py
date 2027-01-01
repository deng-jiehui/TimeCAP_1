"""Direct the next question using returns from the previous, temporally isolated questions."""
from value_data import (OUT,CACHE,TASKS,SPEC,SETUP,SEED,SEEDS,DAY,Path,read,sha,digest,publish,
    np,training,save_npz,monotonic,utc,ArgumentParser,table,defaultdict,Counter,lru_cache)
from value_validity import prior,informative,STAMP,CLOSE,PHASES,state,origin,PRIMARY,PRIOR
from value_regional import period,before,PHASE1,PHASE2,EFFECTS,CHUNK
from value_speechbank import articles,signature,source,layout,BLOCK,SIGN
from itertools import chain,product
from hashlib import sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import gzip,re,os,json
import value_speechbank,value_validity,value_regional
from value_concordance import HERE,DOCS,CATALOGUE,WORDS,MAX_WORDS,normalize,parse,corpus,reduce_group,windows
from value_validity import controls
from value_purchases import ENOUGH
from scipy.sparse import csr_matrix
import value_concordance
from value_cuebook import (LEADS,POS,NEG,SIGNS,ACTOR,SHAM,OPEN,AUTO,STYLES,PERIOD,TOPICS,TOTAL,
                           key,panel,alphabet,dates,incidence,stable)
from value_editor import context
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
import value_cuebook,value_editor,value_seek,value_recipe
from value_phraseplan import (PLAN,RETURNS,SUBJECT,LANGUAGE,FORMS,ROUND1,ROUND2,NO,ASK,ERROR,
    OPTIONS,MANNER,slots,file,actions,arrange)
import value_phraseplan
from value_spanindex import (BODY,HEADER,AGE,DELAY,SHIFT,GAP,path as postings,lookup,
        series,retrieve)
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_validity import MAXIMUM,posterior
from value_actionloss import evaluate
from value_releaseunit import share
from value_backcast import delivery,absent
import value_spanindex,value_actionloss,value_trials,value_releaseunit

REG=8.
LOWER=12
DEPTH=2
ALPHABET=10
EXPOSURE=2.
PRIMARY_GROUPS=(SUBJECT,LANGUAGE)


def episodes(t):
    v=prior(t)
    a,b,c=period(t)
    settled=np.intersect1d(b,before(t,ROUND2))
    early=before(t,ROUND1)
    assert np.all(v['end'][early]<v['times'][settled[0]])
    assert np.all(v['end'][settled]<v['times'][c[0]])
    return early,settled,c


def estimate(x,keys,truth,p,direction=0):
    seen=keys>=0
    if not seen.any():return 0.,1.,0
    n=len(np.unique(keys[seen]));wt=share(keys.astype(str),seen[:,None])[:,0]
    assert np.isclose(wt.sum(),n)
    scale=n/max(wt@x,GAP)
    f=(x*scale).clip(0.,EXPOSURE)
    coef=((truth-p)*wt)@f/(REG+(p*(1.-p)*wt)@(f*f))
    if n<LOWER or direction*coef<0.:coef=0.
    return float(coef),float(scale),n


def exposure(x,coef,scale):
    return np.clip(coef*np.clip(x*scale,0.,EXPOSURE),-MAXIMUM,MAXIMUM)


def transcript(t,style,c,side,hit):
    z=prior(t)
    early,learn,later=episodes(t)
    y=training(t)[z['ix']].copy()
    if style==SHAM:
        for segment in (early,learn):y[segment]=np.roll(y[segment],len(segment)//2)
    p=z['p'].mean(axis=0)
    x=hit['rate'];ids=hit['receipt']
    beta,scale,n=estimate(x[early],ids[early],y[early]==c,p[early,c],SIGNS[side])
    m=ids[learn]>=0
    shift=np.zeros((len(learn),1,p.shape[1]))
    shift[:,0,c]=exposure(x[learn],beta,scale)
    assert not np.any(shift[~m])
    gain,net=evaluate(z,learn,shift,y)
    return dict(early=n,independent=len(np.unique(ids[learn][m])),responses=int(m.sum()),
            n=len(learn),actions=int((shift!=0.).sum()),gain=float(gain.sum()),net=float(net.sum()),
            mean_excess=float((y[learn][m]==c).sum()-p[learn,c][m].sum()),signed=float(beta))


def record(t,v,look):
    items={};reports={};summary=[]
    for c,s in slots(t):
        k=key(c,s)
        reports[k]={}
        for style in STYLES:
            trials=arrange(t,ROUND1,style,c,s);notes=[]
            for form,phrases in zip(FORMS,trials,strict=True):
                if phrases not in items:items[phrases]=retrieve(v,look,phrases)
                row=transcript(t,style,c,s,items[phrases])
                label=' | '.join(phrases)or 'no valid proposal'
                message=(form+' '+label+f": {row['independent']} different publications, "
                           f"{row['responses']} hits over {row['n']} later attempts")
                if style!=OPEN:
                    message+=(f", actual minus expected event count {row['mean_excess']:+.1f}, "
                         f"{row['actions']} changes, Brier improvement {row['gain']:+.2f}, net correct {row['net']:+.1f}")
                notes.append(message+'.')
                summary.append(dict(task=t,condition=style,topic=k,form=form,terms=label,**row))
            ex=panel(t)[style][k]
            header=', '.join(f"{e['word']} ({e['appearances']})"for e in ex[:ALPHABET])
            collision=[key(a,b)for a,b in slots(t)if (a,b)!=(c,s)and
                       trials[0] and arrange(t,ROUND1,style,a,b)[0]==trials[0]]
            reports[k][style]='\n'.join(['Review of your earlier searches:',*notes,
                f'The same original wording was proposed for {len(collision)} other questions. '
                'Avoid repeating generic or conflicting requests.',
                'Earlier indexed examples with number of days found: '+header+'.',
                f'An effect cannot be estimated below {LOWER} distinct releases. Avoid very long or speculative '
                'phrases. If evidence was rare or harmful try ONE frequent, specific archive word for a better '
                'mechanism. You may abandon it. No need to keep the previous topic.'])
    return reports,summary


def setup():
    return dict(code=sha(Path(__file__)),input=sha(postings(ROUND1)),seed=SEED,seeds=list(SEEDS),support=LOWER,
           training=sha(STAMP),weight=REG,exposure=EXPOSURE,
           source=[sha(Path(m.__file__))for m in (value_spanindex,value_releaseunit,value_actionloss)])


def run():
    start=monotonic();cfg=setup()
    if RETURNS.exists():assert read(RETURNS)['spec']==cfg;return
    messages={};rows=[]
    for t in TASKS:
        if not slots(t):continue
        v=prior(t);look=series(t,v,ROUND1)
        messages[t],summary=record(t,v,look)
        rows.extend(summary)
        print(utc(),t,len(rows),round(monotonic()-start,2),flush=True)
    publish(RETURNS,dict(spec=cfg,feedback=messages,trace=table(RETURNS.with_suffix('.csv'),rows),
         utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    ArgumentParser().parse_args();run()
