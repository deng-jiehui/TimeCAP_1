"""Search new publications with open strings. Credit a topic by the history of its actual content."""
from value_appendices import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,DAY,Counter,defaultdict,READY,ready,document,latest,BUCKET,ALT,
    AREA,RELEASE,hashkey,datetime,date,timezone)
from value_appendices import split,terms,records,INVENTORY
from value_appendices import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,added,boundaries,provenance,text,
       storage,vi,signature,clean,META,LEDGER)
from value_appendices import (normalize,query,labels,load,calendar,state,DIM,matching,heading)
from value_appendices import (write_file,eligible,combine,prior,SPEC,fixed,plan,jobs_path,done_path,
        prepare,write,request,REVISION,SYSTEM,LIMIT,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE)
import value_minutespages,value_passagebank,value_fragmentindex,value_meaningbank,value_pairedask
from value_appendices import (ROOT,BANK,TRACK,ASSET,TYPE,DESCRIPTOR,FIRST_ID,sections,passage,spans,ref,
    title,end,visible,index)
import value_appendices
from value_pairedask import TOPICS as OLD,saved
from value_crossproposal import TOPICS as FIRST_TOPIC,interpreted
import value_crossproposal
from value_issuequery import (LOG,BOARD,BEFORE,ADDED,DELAYED,VERSION,split_by_issue,view,
    head_scores,choose,open_sections,take,issue_lookup)
from value_data import data,SETUP
import value_issuequery
from value_issuefiles import (FRESH,OLD_NEWS,WAIT,MODES,words,match,tag,loc,INBOX,PRIVATE,re)
import value_issuefiles
from value_issuenext import eligible_days,inbox,assemble
from value_topiccredit import split_times,evidence,MIN
from value_actionloss import control,infer
from value_singletest import (batches,subset_,possible,pay,amounts,accepted,MAXIMUM,
     RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,
     metadata,review_calibration,evaluate,reserve,result,pick)
from value_passagerevise import (BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS)
from value_crossproposal import display
import value_issuenext,value_topiccredit,value_actionloss,value_assimilate,value_singletest

from scipy.sparse import csr_matrix
from itertools import chain
HISTORY=ROOT/'older'
TRACES=HISTORY/'headings.json'
HEADS=32
CUES=64
HINTS=3
STAR='*'
SIMPLE=re.compile(r'^[a-zA-Z0-9_ -]+$')
REFUSE=re.compile(r'^(?:no defensible|stop\b|i cannot|i can.t|here is|no suitable)',re.I)
WORD_LIMIT=6


def clause(text,allow_star=False):
    s=' '.join(text.lower().strip(' .\n"\t\x60').split())
    if s==STAR and allow_star:return STAR
    if not s or REFUSE.search(s)or not SIMPLE.fullmatch(s)or len(s.split())>WORD_LIMIT:return ''
    result=match(s)
    if not result:return ''
    return ' '.join(sorted(result))


def keys(text):
    if text==STAR:return set(),set()
    head,bar,avoid=text.partition('|')
    return set(head.split()),set(avoid.split())


def parse(raw,head=True):
    s=' '.join(raw.strip(' .\n"\t\x60').lower().split())
    if s=='stop':return 'stop',''
    xs=s.split('|')
    if len(xs)==1 and head:xs+=['-']
    if len(xs)!=2:return 'invalid',''
    u,v=xs
    a=clause(u,head)
    b=''if v.strip()=='-'else clause(v)
    if (not a or (not b and v.strip()!='-')or set(a.split())&set(b.split())or
            (a==STAR and b)):return 'invalid',''
    return 'ok',a+(' | '+b if b else '')


def positions(heads,date,times,ids,n,query_):
    # All specified title anchors must match. A missing anchor cannot be repaired by semantic proximity.
    positions_=np.full(n,-1,int)
    if not query_:return positions_
    must,exclude=keys(query_)
    valid=np.fromiter((must.issubset(v)and not exclude.intersection(v)for v in heads),bool,len(heads))
    rows=np.flatnonzero(valid)
    rank=rows[np.lexsort((ids[rows],-times[rows],date[rows]))]
    if len(rank):
        _,i=np.unique(date[rank],return_index=True)
        positions_[date[rank[i]]]=rank[i]
    return positions_


@lru_cache(16)
def headlines(t,s,mode=FRESH):
    return [set(match(title(int(i))))for i in inbox(t,s,mode)['ids']]


@lru_cache(4000)
def retrieve(t,s,name,mode=FRESH):
    a=inbox(t,s,mode)
    return positions(headlines(t,s,mode),a['date'],a['times'],a['ids'],len(a['ix']),name)


def sparse(d):
    mapping={};counts=[];indices=[];ptr=[0]
    for a,b in zip(d['ptr'][:-1],d['ptr'][1:]):
        score=Counter(chain.from_iterable(match(spans(int(j)))for j in d['j'][a:b]))
        for w,n in sorted(score.items()):
            indices.append(mapping.setdefault(w,len(mapping)))
            counts.append(n)
        ptr.append(len(indices))
    vals=csr_matrix((counts,indices,ptr),shape=(len(d['ids']),len(mapping)),dtype=np.int32)
    return vals,mapping


@lru_cache(8)
def corpus(t,s,mode=FRESH):
    d=inbox(t,s,mode);a,b=sparse(d)
    assert np.all(a.max(axis=1).toarray().ravel()<=np.diff(d['ptr']))
    return a,b


@lru_cache(7)
def periods(t):
    z=combine(t)
    a,b=split_times(z)
    h=inbox(t,EARLY)
    assert z['end'][a].max()<z['times'][b].min()
    assert z['end'][b].max()<prior(t,TRAIN)['times'].min()
    order=np.flatnonzero(a|b);y=subset_(z,order)
    pointer=h['ix'].searchsorted(y['ix'])
    np.testing.assert_equal(h['target'][pointer],y['ids'])
    return y,pointer,[v[order]for v in (a,b)]


def stable(v):
    u,w=v
    return np.where(u*w>0.,np.minimum(np.abs(u),np.abs(w)),0.)


def vocabulary(matrix,terms_,rows,limit):
    used=matrix[rows]
    # Neither the display order nor the list of terms depends on the correctness of a forecast.
    frequency=np.asarray((used!=0).sum(axis=0)).ravel()
    names=np.asarray(list(terms_))
    a=np.flatnonzero((frequency>0)&(frequency<len(rows)))
    return a[np.lexsort((names[a],-frequency[a]))[:limit]]


@lru_cache(1600)
def inspect(t,name):
    d=inbox(t,EARLY)
    z,offset,halves=periods(t)
    idx=retrieve(t,EARLY,name)[offset]
    chosen=idx>=0;docs=idx[chosen];count=len(docs)
    summary=dict(days=count,halves=[int((chosen&v).sum())for v in halves],
        sample=title(int(d['ids'][docs[0]]))if count else '',words=[],observations=[],credit=[])
    if not count:return summary
    x,terms_=corpus(t,EARLY)
    cols=vocabulary(x,terms_,docs,CUES)
    if not len(cols):return summary
    values=x[docs][:,cols].toarray()
    rates=values/np.diff(d['ptr'])[docs,None]
    scores=[]
    for part in halves:
        use=part[chosen];rows=part&chosen
        if rows.sum()<MIN:
            scores.append(np.zeros((len(cols),z['p'].shape[-1])))
            continue
        a,b=evidence(rates[use],z['p'][:,rows].mean(0),z['y'][rows])
        scores.append(a)
    return summary|dict(words=np.asarray(list(terms_))[cols].tolist(),observations=(values>0).sum(0).tolist(),
                         credit=np.stack(scores).tolist())


def detail(info,a,b):
    if not info['words']:return np.zeros((2,0))
    x=np.asarray(info['credit'])
    return x[:,:,b]-x[:,:,a]


def grade(info,a,b):
    d=detail(info,a,b)
    if d.shape[1]==0:return 0.
    top=np.sort(stable(d))[-HINTS:]
    return float(top.sum()/HINTS)


def inventory(t):
    h=headlines(t,EARLY);days=inbox(t,EARLY)['date']
    by=defaultdict(set)
    for i,v in enumerate(h):
        for name in sorted(v):by[name].add(days[i])
    high=sorted(by,key=lambda u:(-len(by[u]),u))[:HEADS]
    unique=set();out={}
    for token in [STAR]+high:
        v=retrieve(t,EARLY,token)
        if v.tobytes()in unique:continue
        out[token]=inspect(t,token)
        unique.add(v.tobytes())
    return dict(groups=out,through=int(periods(t)[0]['end'].max()),history=sha(loc(t,EARLY)))


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),issues=sha(tag(EARLY)),
      cap=WORD_LIMIT,heads=HEADS,terms=CUES,hints=HINTS,minimum=MIN,
      parents=[sha(Path(m.__file__))for m in (value_issuefiles,value_issuenext,value_topiccredit,
          value_actionloss,value_assimilate)])


@lru_cache(1)
def learn():
    tic=monotonic();cfg=spec()
    if not TRACES.exists():
        assert not (OUT/'frozen.json').exists()
        info={}
        for t in TASKS:
            if t not in eligible():continue
            d=inventory(t);info[t]=d
            print(utc(),t,len(d['groups']),sum(bool(r['credit'])for r in d['groups'].values()),flush=True)
        publish(TRACES,dict(cfg=cfg,tasks=info,checksum=digest(info),utc=utc(),seconds=monotonic()-tic))
    x=read(TRACES)
    assert x['cfg']==cfg and x['checksum']==digest(x['tasks'])
    return x['tasks']


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),len(learn()))
