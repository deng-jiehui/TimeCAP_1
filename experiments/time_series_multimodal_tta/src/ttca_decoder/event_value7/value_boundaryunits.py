"""A quantity with a restricted subtype is not a measurement of the whole class."""
from value_boundaryfields import (SEED,SEEDS,TASKS,SPEC,SETUP,OUT,np,sha,read,Path,publish,table,utc,DAY,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,data,save_npz,informative,ROOT,state,
    MAXLEN,OBSERVER,REFERENCE,CLOCKS,PHASES,EARLY,TRAIN,CLOSE,FITSTAGES,PRIOR,PRIMARY,CLOUD,ROUTES,base,
    MAXIMUM,TOL,EPSILON,ENOUGH,UNIT,REGULARIZATION,cutoff,start,result,note,INDEPENDENT,COMBINED,UNIQUE,
    TITLE,training,stats,vote,moved,posterior,coefficient,passage,score,correct,bids,possible,FIX,PURCHASE,
    weights,value,signature,normalize,query,storage,vi,META,CONTRACT,frequency,fixed,AREA,INDEX,registry,
    marker,vectors,matrix,locations,assignments,book,history,slice_,disclosed,VERSIONS,write,
    SYSTEM,REVISION,LIMIT,request,clean,verify,READY,IDLE,embed,embeddings,receipt,FIRST,WORDS,STEPS,
    FRONT,DISPLAY,EXTRACT,REFORM,FACTUAL,HIDDEN,BACKWARD,decode,current,opportunity,history_costs,spread,
    samples,evidence,context,series,folder,file,examples,rephrase,initial,merge,text,label,lexicon,Model,rotation,decision,inference,validate_values,tokens,
    DENSE,WORD,FUSE,JOBS,original,resolve,approved,judge,certificate,ledger,POINTS,VERTICAL,
    REGIONS,PRECISION,DEPENDS,alias,conflict,lexical,lookup,process,spec,saved,link,record,resolved)
from value_boundarycards import SKY
from unittest.mock import patch
import value_boundaryfields,value_boundaryresolve


def compatible(phrase,item):
    # Subset codes require an explicit mention of the subtype. They cannot report all precipitation.
    if item['field'] in SKY:
        terms=tokens(item['field'])-{'or','precipitation'}
        return bool(terms&tokens(phrase))
    return True


def choose(t,phrase,vector):
    rules=registry()[t]
    allow=np.array([compatible(phrase,r)for r in rules])
    assert allow.any()
    chosen=lookup(t,phrase,vector);old=chosen[FUSE]
    if not allow[old]:
        fields=lexical(rules,phrase)
        j=np.lexsort((np.arange(len(rules)),-(matrix(t)@vector),-fields,~allow))
        chosen[FUSE]=int(j[0])
    return chosen


def detail(f,embedding):
    return spec(f,embedding)|dict(binding=sha(Path(__file__)))


def find(f,embedding,rows,vectors_,output,physical):
    with patch.object(value_boundaryfields,'lookup',choose),patch.object(value_boundaryfields,'spec',detail):
        link(f,embedding,rows,vectors_,output,physical)


def load(f,embedding,output):
    with patch.object(value_boundaryfields,'spec',detail):return saved(f,embedding,output)


def issued(s):return file(s,'verified')


def rebind(s):
    # Two early receipts had no adapter digest (spec is a reserved keyword in patch.multiple).
    # Retain them, verify every key against the corrected code, then issue a separate certificate.
    tic=monotonic();output=issued(s);source=file(s,'quantity')
    if output.exists():bound(s);return
    if not source.exists():raise FileNotFoundError(source)
    cfg=detail(file(s,'accepted'),label(s))
    a=read(source)
    value_boundaryfields.saved(file(s,'accepted'),label(s),source)
    with patch.object(value_boundaryresolve,'scores',choose):reports,work=resolve(text(s),lexicon(s))
    assert a['inputs']==digest(reports)and a['keys']==digest(list(work))
    answers=a['answers'];validate_values(work,answers)
    groups,rows=process(reports,answers)
    assert a['hash']==digest([groups,answers])and groups==a['groups']
    r=output.with_suffix('.csv')
    if not r.exists():table(r,rows)
    assert sha(r)==a['table']
    publish(output,a|dict(spec=cfg,verified=utc(),original=sha(source),verification_seconds=monotonic()-tic))
    print(utc(),s,len(work),'checked on CPU, no new model call')


@lru_cache(3)
def bound(s):return load(file(s,'accepted'),label(s),issued(s))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=VERSIONS)
    p.add_argument('--physical',type=int,choices=(0,1),required=True);a=p.parse_args();s=a.phase
    if file(s,'quantity').exists():rebind(s)
    else:find(file(s,'accepted'),label(s),text(s),lexicon(s),issued(s),a.physical)
