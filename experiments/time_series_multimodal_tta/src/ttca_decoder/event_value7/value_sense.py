"""Search for direct evidence and for superficially similar counterexamples in the same issuer vocabulary."""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

from value_facets import (ROOM,NOTE,POINT,AERO,TAPE,PAPER,DATES,POINTS,NAMES,SPAN,HALF,LENS,EXTRA,TRACE,SAMPLE,
        LIMITED,MONEY,AGE,collection)
import value_facets
from value_antecedent import prepare
from value_assembly import fit as joint

AREA=ROOM/'query'
QUERIES=AREA/'written.json'
RECIPE=AREA/'terms.json'
TRIALS=('plain','taught','wrong')
SLOTS=('support','confound')
EXAMPLES=32
MIN_EVENTS=3
MAX_TERMS=8
FIRST='fit'


def term(word):
    x=re.findall(r'\(([^)(]+)\)$',word)
    return x[-1]if x else word


def norm(s):
    return clean(s).strip('.*_ "'+chr(96)).casefold()


def choices(t):
    out=defaultdict(list)
    for j,row in enumerate(collection(t)):out[row['kind']].append(j)
    return dict(out)


@lru_cache(8)
def statistics_(t):
    h,_=history(t,FIRST);ix=h['ix']
    raw={}
    for category,slots in choices(t).items():
        columns=defaultdict(list)
        for j in slots:
            r=collection(t)[j]
            for i,w in enumerate(r['vocab']):columns[w].append(r['current_peak'][ix,i])
        words=sorted(columns)
        data_=[]
        for w in words:
            y=np.stack(columns[w],axis=1)
            x=np.max(np.where(np.isfinite(y),y,-np.inf),axis=1)
            data_.append(np.where(np.isfinite(x),x,np.nan))
        x=np.column_stack(data_)
        _,score=prepare(x,h['context'],h['p'],h['y'])
        n=(x>0.).sum(0)
        actual=(x>0.).T@np.eye(h['p'].shape[-1])[h['y']]
        forecast=(x>0.).T@h['p']
        raw[category]=(words,score,n,actual,forecast)
    return raw


def prompt(t,category,c,role,version):
    objective=SPEC[t]['classes'][c]
    words,g,n,a,p=statistics_(t)[category]
    idx=np.arange(len(words))
    if len(idx)>EXAMPLES*2:idx=np.sort(np.argsort(-abs(g[:,c]),kind='stable')[:EXAMPLES])
    feedback=np.roll(idx,len(idx)//2)if version=='wrong'else idx
    parts=['You are an archive researcher for this decision. '+SPEC[t]['question'],
           CONTRACT[frequency(t)],'Available routine context: '+', '.join(fixed(t))+'.',
           'Search domain: '+category+'. Your claim is "'+objective+'".']
    if role=='support':
        parts.append('Find manifestations or close indicators of the claim in a single source. '
               'Avoid merely correlated boilerplate or broad descriptions of something different.')
    else:
        parts.append('Search for hard negatives: a different event often confused with support for the claim, '
                'or a condition that would invalidate it. It must plausibly exclude the claim if present alone. '
                'A missing reference is not a negative. Avoid unrelated vocabulary.')
    if version!='plain':
        parts.append('Each printed triplet means: earlier cases containing this item, actual cases of the claim, '
                     'signed surprise after routine prediction (+ favors the claim). Avoid overfitting tiny counts.')
    options=[]
    for j,k in zip(idx,feedback,strict=True):
        hint=words[j]
        if version!='plain':hint+=f' [{int(n[k])} {int(a[k,c])} {g[k,c]:+.1f}]'
        options.append(hint)
    parts.append('Indexed terms: '+';'.join(options))
    parts.append('Write a single line search expression of up to eight terms, separated by semicolons. '
       'Use the index wording, or just the exact code including its intensity sign if shown in parentheses. '
       'No brackets, scores, reasons or labels. You may answer STOP if no term is suitable.')
    return '\n'.join(parts)


def identifier(q,c,r):return q+' / '+str(c)+' / '+r


def tasks(t):
    if t not in informative():return ()
    return tuple((q,c,role)for q in choices(t)for c in range(len(SPEC[t]['classes']))for role in SLOTS)


@lru_cache(1)
def jobs():
    return {t:{identifier(*group):{v:prompt(t,*group,v)for v in TRIALS}for group in tasks(t)}for t in TASKS}


def config():
    return dict(alg=sha(Path(__file__)),schema=sha(NOTE),stamp=sha(STAMP),origin=sha(quotes('fit')),
          filters=sha(Path(value_facets.__file__)),seed=SEED,seeds=list(SEEDS),variants=list(TRIALS),
          system=digest(SYSTEM),temperature=0.,top_p=1.,tokens=LIMIT,model=REVISION)


@lru_cache(1)
def written():return verify(QUERIES,jobs(),config())


def parse(text,vocab):
    if norm(text)=='stop':return 'stop',[],[]
    if not text.strip()or len(text.strip().splitlines())>1:return 'invalid',[],[]
    parts=list(dict.fromkeys(norm(k)for k in re.split('[;；]',text)if norm(k)))
    if not 1<=len(parts)<=MAX_TERMS:return 'invalid',[],[]
    valid=[];missing=[]
    lookup=defaultdict(set)
    for name in vocab:
        for s in (name,term(name)):lookup[norm(s)].add(name)
    for q in parts:
        if len(lookup[q])!=1:missing.append(q)
        else:valid.extend(sorted(lookup[q]))
    return ('matched'if valid else'unresolved'),list(dict.fromkeys(valid)),missing


def assemble():
    src=sha(QUERIES)
    if RECIPE.exists():
        m=read(RECIPE);assert m['source']==src;return
    records=[];terms={}
    for t in TASKS:
        by={}
        for category,c,role in tasks(t):
            group=identifier(category,c,role);by[group]={}
            for v in TRIALS:
                q=written()[t][group][v]
                verdict,accepted,missing=parse(q,statistics_(t)[category][0])
                by[group][v]=accepted
                records.append(dict(task=t,group=category,claim=c,role=role,method=v,status=verdict,
                              raw=clean(q),accepted=';'.join(accepted),unknown=';'.join(missing)))
        terms[t]=by
    publish(RECIPE,dict(source=src,items=terms,log=table(RECIPE.with_suffix('.csv'),records),utc=utc()))
    print(len(records),Counter(r['status']for r in records))


@lru_cache(1)
def selected():
    m=read(RECIPE);assert m['source']==sha(QUERIES)and m['log']==sha(RECIPE.with_suffix('.csv'))
    return m['items']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('plan','write','verify'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.mode=='plan':
        work=request(jobs())[0];print(utc(),len(work),max(len(text)for text,_ in work.values()))
    elif a.mode=='write':
        # The existing launcher verifies physical RTX 3090 0/1 mapped to CUDA 2/3 before loading.
        write(QUERIES,config(),jobs(),a.physical);assemble()
    else:assemble()
