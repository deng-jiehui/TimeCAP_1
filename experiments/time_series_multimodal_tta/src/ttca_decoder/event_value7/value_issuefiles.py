"""One issue per arrival. Index the passages that were visible when an article first qualified."""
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

INBOX=ROOT/'new'
PRIVATE=BANK/'new'
FRESH='issued'
OLD_NEWS='ordinary'
WAIT='buffer'
MODES=(FRESH,OLD_NEWS,WAIT)
from value_passagebank import tokens,terms as before_terms,BLOCK
from itertools import chain
import re

# Keep short measurements and ticker names. Dates and stop words cannot serve as topical anchors.
WORDS=re.compile(r"[a-z][a-z0-9_]{1,29}",re.ASCII)
def words(s):return tuple(x for x in WORDS.findall(s.lower())if x not in BLOCK)


def match(s):
    # A shared surface form is required. Permit only the simple plural inflection.
    return tuple(dict.fromkeys(w[:-1]if len(w)>4 and w.endswith('s')and not w.endswith(('ss','us'))else w
                               for w in words(s)))


def eligible_days(t,s):
    d=data(t)
    z=state(t,s);ix=z['ix']
    assert (ix>0).all()
    np.testing.assert_equal(d['times'][ix],z['times'])
    before=d['times'][ix-1]
    assert np.all(z['times']>before)
    return before,z


def dates(t,s,mode):
    left,z=eligible_days(t,s)
    d=load(s);m=index();p,h=calendar(t,s)
    assert len(p)==1+len(left)and mode in MODES
    for i,at in enumerate(z['times']):
        rows=h[p[i]:p[i+1]]
        delay=ALT if mode==WAIT else 0
        v=view(d,rows,m,int(at),delay,extra=mode!=OLD_NEWS,start=left[i])
        assert np.all(v['times']>=left[i])and np.all(v['times']<at)
        yield v


def books(t,s,mode):
    left,z=eligible_days(t,s)
    series=list(dates(t,s,mode))
    sizes=np.array([len(v['ids'])for v in series])
    a={k:np.concatenate([v[k]for v in series])for k in ('ids','times','titles','j','keys')}
    nums=np.concatenate([np.diff(v['ptr'])for v in series])
    assert np.all(nums>0)and len(nums)==len(a['ids'])==len(set(a['ids']))
    assert (a['j']>=0).all()and len(a['j'])==nums.sum()
    # Each row can only be used in its own original interval.
    assert len(a['j'])==len(set(a['j']))
    return a|dict(date=np.repeat(np.arange(len(left)),sizes),left=left,cut=z['times'],
        starts=np.r_[0,sizes.cumsum()],ptr=np.r_[0,nums.cumsum()],ix=z['ix'],target=z['ids'])


def tag(s,mode=FRESH):return INBOX/mode/(s+'.json')
def loc(t,s,mode=FRESH):return PRIVATE/mode/s/(t+'.npz')


def config(s,mode):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),clock=sha(SETUP),stage=s,mode=mode,
        ordinary=sha(labels(s)),appendix=sha(TRACK),source=[sha(Path(m.__file__))for m in
          (value_issuequery,value_appendices,value_meaningbank,value_passagebank)])


@lru_cache(12)
def assemble(s,mode=FRESH):
    tic=monotonic();f=tag(s,mode);cfg=config(s,mode)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        details=[];names={}
        for t in TASKS:
            if t not in eligible():continue
            path=loc(t,s,mode);path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            d=books(t,s,mode);write_file(path,d);names[t]=sha(path)
            info=dict(task=t,n=len(d['ix']),with_text=int(np.count_nonzero(np.diff(d['starts']))),
                      articles=len(d['ids']),minutes=int(np.sum(d['ids']>=FIRST_ID)),sections=len(d['j']))
            details.append(info)
            print(utc(),info,flush=True)
        publish(f,dict(config=cfg,files=names,table=table(f.with_suffix('.csv'),details),utc=utc(),
                    elapsed=monotonic()-tic))
    a=read(f)
    assert a['config']==cfg and a['table']==sha(f.with_suffix('.csv'))
    return a


@lru_cache(12)
def inbox(t,s,mode=FRESH):
    path=loc(t,s,mode)
    assert sha(path)==assemble(s,mode)['files'][t]
    with np.load(path,allow_pickle=False)as d:m=dict(d)
    u=state(t,s)
    for k,v in (('ix','ix'),('target','ids'),('cut','times')):np.testing.assert_equal(m[k],u[v])
    return m


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(EARLY,TRAIN,CLOSE,'review'),nargs='+')
    p.add_argument('--mode',choices=MODES,default=FRESH)
    a=p.parse_args()
    for s in a.stage:print(utc(),s,assemble(s,a.mode)['elapsed'],flush=True)
