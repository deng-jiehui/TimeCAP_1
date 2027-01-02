"""Resolve to a literal field, not the entire collection's description. No feedback or outcomes here."""
from value_boundaryresolve import (SEED,SEEDS,TASKS,SPEC,SETUP,OUT,np,sha,read,Path,publish,table,utc,DAY,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,data,save_npz,informative,ROOT,state,
    MAXLEN,OBSERVER,REFERENCE,CLOCKS,PHASES,EARLY,TRAIN,CLOSE,FITSTAGES,PRIOR,PRIMARY,CLOUD,ROUTES,base,
    MAXIMUM,TOL,EPSILON,ENOUGH,UNIT,REGULARIZATION,cutoff,start,result,note,INDEPENDENT,COMBINED,UNIQUE,
    TITLE,training,stats,vote,moved,posterior,coefficient,passage,score,correct,bids,possible,FIX,PURCHASE,
    weights,value,signature,normalize,query,storage,vi,META,CONTRACT,frequency,fixed,AREA,INDEX,registry,
    marker,vectors,matrix,locations,assignments,book,history,slice_,disclosed,VERSIONS,write,
    SYSTEM,REVISION,LIMIT,request,clean,verify,READY,IDLE,embed,embeddings,receipt,FIRST,WORDS,STEPS,
    FRONT,DISPLAY,EXTRACT,REFORM,FACTUAL,HIDDEN,BACKWARD,decode,current,opportunity,history_costs,spread,
    samples,evidence,context,series,folder,file,examples,rephrase,initial,merge,text,label,lexicon,Model,rotation,decision,inference,validate_values,tokens,DENSE,WORD,
    FUSE,JOBS,scores as original,resolve,approved,judge,certificate,ledger)
from value_boundarycards import POINTS,VERTICAL
from value_mosaic import REGIONS
from unittest.mock import patch
import value_boundaryresolve,re

# Provider field constraints; apply before retrieval, without a single task-specific override.
PRECISION={'hourly','1h','1hr','1hour'}
DEPENDS={'probability','percent','humidity','temperature','amount','ratio','volatility','volume',
        'put','call','drizzle','thunderstorms','peak','average','median','last','lower','upper'}


def alias(phrase,entry):
    s=re.sub(r'\b(\d+)\s*hour(?:s)?\b',r'\1h',phrase.casefold())
    if entry['region']:
        city=REGIONS[entry['region']].casefold()
        names=city.split()
        if len(names)>2:
            s=re.sub(r'\b'+''.join(x[0]for x in names)+r'\b',city,s)
    return tokens(s)


def conflict(q,t):
    terms=tokens(t['topic'])
    if q&PRECISION and not terms&PRECISION:return 'resolution'
    if not q.intersection(DEPENDS).issubset(terms):return 'measure'
    if t['kind']==VERTICAL and not q.intersection(('options','option','spread','spreads','ratio','ratios')):
        return 'instrument'
    return ''


def lexical(rules,phrase):
    # Serving only. The generic preamble lists every field and contaminates lexical overlap.
    q=alias(phrase,rules[0])
    rows=[tokens(r['topic'])for r in rules]
    df=Counter(x for terms in rows for x in terms)
    idf={term:np.log1p(len(rows)/n)for term,n in df.items()}
    weights=np.array([sum(idf[x]for x in sorted(q&terms))for terms in rows])
    return weights


def lookup(t,phrase,vector):
    rules=registry()[t];fields=lexical(rules,phrase)
    old=original(t,phrase,vector);sem=matrix(t)@vector
    # Highest lexical mass using field + operator + instrument. Dense vector only breaks ties.
    pos=int(np.lexsort((np.arange(len(sem)),-sem,-fields))[0])
    return old|{FUSE:pos}


def process(groups,answers):
    a,_=approved(groups,answers)
    rows=[]
    for t,batch in a.items():
        for i,variants in batch.items():
            for arm,g in variants.items():
                g['verdict']=g['yes']
                why=''
                if g['term']>=0:
                    j=registry()[t][g['term']]
                    why=conflict(alias(g['query'],j),j)
                    if not why and not g['yes']:why='proxy'
                else:why=g['status']
                g.update(reason=why,yes=not why,hard=g['hard']and not why)
                rows.append(dict(task=t,position=int(i),**g))
    return a,rows


def spec(f,embedding):
    return value_boundaryresolve.spec(f,embedding)|dict(adapter=sha(Path(__file__)))


def saved(f,embedding,output):
    a=read(output)
    assert a['spec']==spec(f,embedding)and a['table']==sha(output.with_suffix('.csv'))
    assert digest([a['groups'],a['answers']])==a['hash']
    return a['groups']


def link(f,embedding,rows,vectors_,output,physical):
    tic=monotonic();cfg=spec(f,embedding)
    if output.exists():saved(f,embedding,output);return
    assert physical in (0,1)and not (OUT/'frozen.json').exists()
    with patch.object(value_boundaryresolve,'scores',lookup):reports,work=resolve(rows,vectors_)
    # Physical 0 or 1 maps to CUDA 2 or 3. Inference checks the RTX 3090 before loading weights.
    answers,device,new=inference(work,physical,'catalog_match')
    validate_values(work,answers)
    groups,table_=process(reports,answers)
    publish(output,dict(spec=cfg,inputs=digest(reports),keys=digest(list(work)),new=new,count=len(work),
            answers=answers,groups=groups,hash=digest([groups,answers]),device=device,utc=utc(),
            seconds=monotonic()-tic,table=table(output.with_suffix('.csv'),table_)))
    print(utc(),output.name,len(work),'new',new,'assignments',len(table_),'matches',sum(q['yes']for q in table_))


def record(s):return file(s,'fields')


@lru_cache(3)
def resolved(s):return saved(file(s,'accepted'),label(s),record(s))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=VERSIONS)
    p.add_argument('--physical',type=int,choices=(0,1),required=True);a=p.parse_args();s=a.phase
    link(file(s,'accepted'),label(s),text(s),lexicon(s),record(s),a.physical)
