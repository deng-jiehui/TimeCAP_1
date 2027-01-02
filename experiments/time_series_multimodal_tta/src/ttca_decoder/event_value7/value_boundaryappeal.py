"""Before searching, return a rejection receipt. Only historical evidence can be used to ask again."""
from value_boundaryfeedback import (SEED,SEEDS,TASKS,SPEC,SETUP,OUT,np,sha,read,Path,publish,table,utc,DAY,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,data,save_npz,informative,ROOT,state,
    MAXLEN,OBSERVER,REFERENCE,CLOCKS,PHASES,EARLY,TRAIN,CLOSE,FITSTAGES,PRIOR,PRIMARY,CLOUD,ROUTES,base,
    MAXIMUM,TOL,EPSILON,ENOUGH,UNIT,REGULARIZATION,cutoff,start,result,note,INDEPENDENT,COMBINED,UNIQUE,
    TITLE,training,stats,vote,moved,posterior,coefficient,passage,score,correct,bids,possible,FIX,PURCHASE,
    weights,value,signature,normalize,query,storage,vi,META,CONTRACT,frequency,fixed,AREA,INDEX,registry,
    marker,vectors,matrix,locations,assignments,book,history,slice_,disclosed,VERSIONS,write,
    SYSTEM,REVISION,LIMIT,request,clean,verify,READY,IDLE,embed,embeddings,receipt,FIRST,WORDS,STEPS,
    FRONT,DISPLAY,EXTRACT,REFORM,FACTUAL,HIDDEN,BACKWARD,decode,current,opportunity,history_costs,spread,
    samples,evidence,context,series,folder,file,examples,rephrase,initial,merge,text,label,lexicon,
    POINTS,VERTICAL,issued,bound,SECOND,OUTCOMES,FRESH,TERMS,REPLAY,SHARDS,dest,learn,handle,certificate2,decisions,find,load)
from value_boundaryorders import MAIN,ACCEPT,TWO,assemble,amounts
from value_boundaryask import metadata
from contextlib import contextmanager
from unittest.mock import patch
import value_boundaryfeedback as fb
import value_boundaryorders,value_boundaryunits
import re

THIRD=AREA/'reconsider'
LIMITED=6
RETRY=('Decide whether to try once more before the single real lookup. You have not bought anything yet. '
 'The service checks actual instrument, statistic, interval and site, then checks a historical budget. '
 'It funds observations that reduced error without net harm both overall and in comparable past forecasts. '
 'Candidate names come from earlier research. These observations have NOT been read today. '
 'Some indirect indicators can be more useful than an obvious but redundant one. Consider the weak spot '
 'in the current summary and competing outcomes. You may stay with or replace a previous proposal, '
 'search for another relevant fact beyond the examples, or keep the prediction for free. '
 'Return STOP if no incremental evidence is worth buying. Otherwise output only a verifiable search topic, '
 '4 to 18 English words. Keep the instrument, threshold, site, statistic and time aggregation precise. '
 'Complete measurement names are acceptable. Do not include a value or explanation.')


def identity(s):
    # Never lose signs or decimal places, and do not admit partial titles.
    return ' '.join(s.casefold().split())


def audit(info,catalogue):
    out=dict(info,exact=False)
    if info['status']!=READY:return out
    q=identity(info['query'])
    matches=[j for j,r in enumerate(catalogue)if identity(r['topic'])==q]
    if not matches:return out
    assert len(matches)==1
    j=matches[0]
    return out|dict(term=j,topic=catalogue[j]['topic'],yes=True,reason='',exact=True)


def preserve(parent,words):
    # Do not drop an explicit numerical strike or aggregation constraint during rewriting.
    def conditions(x):
        return set(re.findall(r'[+-]?(?:\d+\.)?\d+%?|\b(?:peak|last|median|average|lower|upper)\b',x.casefold()))
    if not parent['exact']:return words
    if words['yes']and words['term']==parent['term']:return words
    lost=not conditions(parent['query']).issubset(conditions(words['query']))
    reason='lost_constraint'if lost else 'lost_reference'
    return parent|dict(action=reason,arm=words['arm'])


def verified(proposal,catalogue):
    out={k:audit(v,catalogue)for k,v in proposal.items()}
    for k in list(out):
        if k.endswith(WORDS):
            out[k]=preserve(out[k[:-len(WORDS)]],out[k])
    return out


def review(proposal,prices):
    if proposal['status']==IDLE:return 'You declined to search.'
    if proposal['status']!=READY:return 'No valid query.'
    if not proposal['yes']:return 'No suitable measurement ('+proposal['reason']+').'
    label='Candidate '+proposal['topic']+'. '
    return label+('Eligible.'if prices[proposal['term']]>0 else 'No funding, insufficient historical return.')


def shortlist(t,h,v):
    # Show eligible examples by statistical support, but not the ranking or the live field values.
    fields=registry()[t]
    selected=np.flatnonzero(v['score']>0)
    keep=sorted(selected,key=lambda i:-v['score'][i])[:LIMITED]
    return [dict(fact=fields[i]['topic'],term=int(i),n=int(h['seen'][:,i].sum()),
             a=float(v['a'][i]),b=float(v['b'][i]),net=float(v['net'][i]))
             for i in sorted(keep,key=lambda i:fields[i]['topic'])]


def encode(x,mode):
    previous=x['previous'];call='Last proposal "'+previous['query']+'". '+x['rejection']
    return '\n'.join([*x['intro'],call,'Eligible examples for the current forecast, alphabetical order.',
                       *evidence(x['alternatives'],mode),RETRY])


def new_cases(s,t):
    past=learn(s)[t];earlier=decisions(s)[t]
    if not past:return {}
    z=current(t,s);h=disclosed(t,s)
    q=np.array([int(i)for i in past])
    np.testing.assert_array_equal(np.sort(q),np.flatnonzero(opportunity(t,s)))
    scores=history_costs(h,z['p'][:,q].mean(0));out={}
    for i,(k,x)in enumerate(past.items()):
        before=verified(earlier[k],registry()[t])
        # The same rejected attempt is supplied to all three second-pass conditions.
        item=before[MAIN]
        status=review(item,scores['score'][i])
        candidates=shortlist(t,h,{a:b[i]for a,b in scores.items()})
        assert x['last']==int(max(h['end']))<x['cut']
        out[k]=dict(id=x['id'],cut=x['cut'],last=x['last'],intro=x['intro'],previous=item,rejection=status,
                     alternatives=candidates)
    return out


def path(s,k):return THIRD/s/(k+'.json')


def input_spec(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),phase=s,earlier=sha(certificate2(s)),
       plans=sha(dest(s,REPLAY)),context=metadata(s),budget=LIMITED,components=[sha(Path(m.__file__))
       for m in (fb,value_boundaryorders,value_boundaryunits)])


def plan(s):
    f=path(s,REPLAY);cfg=input_spec(s);tic=monotonic()
    if f.exists():cases(s);return
    entries={t:new_cases(s,t)for t in TASKS}
    publish(f,dict(spec=cfg,entries=entries,hash=digest(entries),utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,{t:dict(Counter(len(x['alternatives'])for x in records.values()))for t,records in entries.items()})


@lru_cache(2)
def cases(s):
    a=read(path(s,REPLAY))
    assert a['spec']==input_spec(s)and a['hash']==digest(a['entries'])
    return a['entries']


def encoding(s):return 'daily_questions_'+s+'_appeal'


@contextmanager
def stream():
    # Share generation/verification code and the same prompt caches, keep stages disjoint.
    def clear():
        for method in (fb.allocation,fb.proposed,fb.final):method.cache_clear()
    clear()
    try:
        with patch.multiple(fb,learn=cases,encode=encode,dest=path,handle=encoding):yield
    finally:clear()


def receipt3(s):return path(s,'quantity')


@lru_cache(2)
def third(s):return load(path(s,'accepted'),encoding(s),receipt3(s))


def execute(s,k,physical):
    if k=='plan':plan(s);return
    with stream():
        if k in ('0','1',TERMS):fb.respond(s,k if k==TERMS else int(k),physical)
        elif k=='seal':fb.seal(s)
        elif k=='embed':embed(encoding(s),path(s,'accepted'),fb.final(s),physical)
        else:
            f=path(s,'accepted');rows=fb.final(s)
            find(f,encoding(s),rows,embeddings(encoding(s),f,rows),receipt3(s),physical)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    p.add_argument('step',choices=('plan','seal','embed','resolve',TERMS,'0','1'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    execute(a.phase,a.step,a.physical)
