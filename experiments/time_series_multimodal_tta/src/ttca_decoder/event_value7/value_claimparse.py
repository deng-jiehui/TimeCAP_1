"""Recover only unambiguous pairs, symmetrically shortening both arms, with no further model call."""
from value_claimdraft import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean,index,window,REGISTRY,FILES,HOME,LABEL,MASKS,ALL,PARTS,postings,
    OFFSETS,csr_matrix,csc_matrix,TOKEN,CLIPS,MAX_TERMS,SUPPORT,FREQUENT,STOP,measure,
    standard,strength,summary,candidates,shortlist,expand,PUBLISHED,readback,side,REGISTER,
    initial_rows,SIGN,source,items,BILL,SUBJECT,ranges,SPACE,STORAGE,INTAKE,FILE,REPORTS,WIRE,RESERVED,
    STRENGTH,RULES,INITIAL,library,local,global_,services,menu,re,key,readings,rooms,retrieve,convert,cold,
     MEMORY,START,EMBEDDINGS,DRAFT,LEDGER,LANGUAGE,FORMAT,screen,instructions,drafts,study,history,expansion)
import value_claimdesk
from value_clippingstudy import (vectors,storage,vi,META,signature,query,DRAFT_ARM,BASIC,
    AUTO,TRIAL as CARRIED,WIDTH,accept_topic,resolve,setup,cues,title_query,read_signal,sliced,
    DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,unique_orders)
from value_clippingask import ANGLES,header as ask,run,options
from value_clippingtrade import (DEFAULT,SAME,SAME_STAT,SAME_SEM,SAME_TOP,FORCE,BROAD,
    CONTROLS,COUNCIL,FRAMES,MARGINAL,EQUAL,FULL,price_data,agenda,appoint)
from value_clippingedit import POLICIES,SINGLE,STAGES_,present,DIRECTION
from value_inquiry import fetch
from value_incrementask import request
import value_clippingstudy,value_clippingtrade,value_clippingedit,value_inquiry,value_incrementask
import value_claimread
import value_claimdraft

from value_clippingtrade import WRITERS
from unittest.mock import patch

AUGMENTED=SPACE/'balanced_pairs.json'
FLEX=('Write ONE to THREE English keywords for the alternative, then a single | separator, then '
      'the SAME number for the original forecast. Choose specific, document-observable terms. All '
      'keywords must be different. Output words only, separated by spaces. No punctuation except '
      'the separator. Return only STOP to decline if the reports would be uninformative.')
DROP={'or','and','none','stop','keywords','no','null','not','na'}


def parse_pair(raw):
    s=raw.strip().lower().strip('"`. ')
    if s=='stop':return 'stop',[]
    parts=s.split('|')
    if len(parts)!=2:return 'malformed',[]
    q=[]
    for v in parts:
        a=re.split('[, ]+',v.strip())
        if not 1<=len(a)<=RESERVED or any(not re.fullmatch('[a-z]{2,32}',w)or w in DROP for w in a):
            return 'invalid',[]
        q.append(a)
    if len(set(q[0]+q[1]))!=len(q[0]+q[1]):return 'overlap',[]
    n=min(map(len,q))
    u=short(q,n)
    if any(all(w in STOP for w in v)for v in u):return 'empty',[]
    return ('balanced'if len(q[0])==len(q[1])else 'trimmed'),u


def short(q,n):return [x[:n]for x in q]if n and q else []
def size(q):return len(q[0])if q else 0


def identity(u):
    if not u:return ()
    a,b=u
    assert len(a)==len(b)and 0<len(a)<=RESERVED and len(set(a+b))==len(a+b)
    return tuple(sorted(a)),tuple(sorted(b))


def retrieve_(z,requests,buy=None,modes=RULES):
    with patch.object(value_claimread,'key',identity):return retrieve(z,requests,buy,modes)


def existing(t):
    rows=[r for r in history()if r['t']==t]
    cache={identity(d['pair']):d for r in rows for d in r['past'].values()}
    need=[];out=[]
    for r in rows:
        state,q=parse_pair(r['proposed'])
        k=identity(q)
        if k not in cache and k not in need:need.append(k)
        out.append(r|dict(cold=q,entrance=state,strict_status=r['entrance']))
    if need:
        with patch.object(value_claimread,'key',identity):
            cache.update(zip(need,cold(t,train(t),need),strict=True))
    for r in out:
        r['requests']=r['requests']|{COLD:r['cold']}
        r['past']=r['past']|{COLD:cache[identity(r['cold'])]}
    return out,len(need)


def spec():
    return dict(source=sha(Path(__file__)),first=sha(LEDGER),raw=sha(START),seed=SEED,seeds=list(SEEDS),
            code=[sha(Path(v.__file__))for v in (value_claimdraft,value_claimread)])


@lru_cache(1)
def recovered():
    tic=monotonic();cfg=spec()
    if not AUGMENTED.exists():
        rows=[];n=0
        for t in TASKS:
            r,m=existing(t);rows+=r;n+=m
        publish(AUGMENTED,dict(cfg=cfg,extra=n,rows=rows,digest=digest(rows),seconds=monotonic()-tic,utc=utc()))
    v=read(AUGMENTED);assert v['cfg']==cfg and v['digest']==digest(v['rows'])
    return v['rows']


if __name__=='__main__':
    a=recovered()
    print(len(a),Counter(v['entrance']for v in a),read(AUGMENTED)['extra'])
