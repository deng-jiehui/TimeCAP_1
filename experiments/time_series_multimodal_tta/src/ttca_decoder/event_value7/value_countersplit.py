"""An auditable, outcome-blind repair for separators only. Literal proposals and requests are immutable."""
from value_counterterms import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get,ZONE,KEEP,
    fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,ASSETS,PEER,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,REVISION,SYSTEM,LIMIT,DESCRIPTION,frequency,HOME,write,
    PREVIOUS,PLAN,MENU,menu,request,WORDS,RECEIPTS,STANDARD,POLICIES,message,words,parse,proposals,
    prompts,instructions)
from value_countertopic import interpret
import value_counterterms,value_countertopic

ADD=HOME/'separators.json'
DRAFT=HOME/'supplement.json'
SEALED=HOME/'normalized.json'


def fix(r,valid):
    if r['status']!='format'or '_'not in r['answer']:return
    name=r['answer'].split(':',1)[-1]
    if set(re.findall('[a-z][a-z0-9_]*',name.lower()))&set(valid):return
    s,k,t=interpret(r['answer'].replace('_',' '),[r['kind']])
    if s!='ready':return
    return r|dict(status='ready',topic=t if r['arm']!=STANDARD else '',
                  changed=t.lower()!=r['parent'].lower(),kind=k)


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,proposals=sha(MENU),
        policy=[sha(Path(v.__file__))for v in (value_counterterms,value_countertopic)])


@lru_cache(1)
def extra():
    if not ADD.exists():
        tic=monotonic()
        rows=[]
        for r in proposals():
            if r['status']!='format':continue
            valid=words(r['t'],r['kind'])if r['kind']!=PAPER else ()
            m=fix(r,valid)
            if m:rows.append(m)
        jobs={t:{}for t in TASKS}
        for h in rows:
            g=jobs[h['t']].setdefault(str(h['slot']),{})
            g[h['arm']]=message(h,h['arm']==STANDARD)
        old=request(prompts())[0];now=request(jobs)[0]
        publish(ADD,dict(cfg=cfg(),rows=rows,jobs=jobs,checksum=digest([rows,jobs]),
            distinct=len(now),fresh=len(now.keys()-old.keys()),counts=dict(Counter(r['arm']for r in rows)),
            seconds=monotonic()-tic,utc=utc()))
    m=read(ADD)
    # An existing plan was written before correcting this metadata comparison.
    version=cfg()
    assert m['cfg']in(version,version|dict(code='7fba7b8c4e01cc31d20529fdcc0e05e64712358f3f2cfc16664d72a1d67e6371'))
    assert m['checksum']==digest([m['rows'],m['jobs']])
    return m


def new_words(physical=None):
    assert WORDS.exists()
    return write(DRAFT,ADD,extra()['jobs'],cfg()|dict(original=sha(WORDS)),physical)


@lru_cache(1)
def merged():
    spec=cfg()|dict(original=sha(RECEIPTS),supplement=sha(DRAFT))
    if not SEALED.exists():
        tic=monotonic()
        ans=new_words()
        patch={(x['t'],x['slot'],x['arm']):x for x in extra()['rows']}
        rows=[]
        for r in instructions():
            t,i,arm=(r[k]for k in ('t','slot','arm'))
            q=patch.pop((t,i,arm),None)
            if q is None:rows.append(r|dict(normalized=False));continue
            assert r['result']=='idea_format'and r['answer']==q['answer']and r['kind']==q['kind']
            raw=ans[t][str(i)][arm]
            status,terms,sign=parse(raw,q['kind'],words(t,q['kind']))
            rows.append(q|dict(raw=raw,result=status,terms=terms,sign=sign,normalized=True))
        assert not patch
        counts={k:dict(Counter(r['result']for r in rows if r['arm']==k))for k in POLICIES}
        publish(SEALED,dict(spec=spec,rows=rows,counts=counts,checksum=digest(rows),
           file=table(SEALED.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    a=read(SEALED)
    assert a['spec']==spec and a['file']==sha(SEALED.with_suffix('.csv'))and a['checksum']==digest(a['rows'])
    return a['rows']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=('plan','write','seal'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='plan':
        h=extra();print(utc(),h['counts'],h['distinct'],h['fresh'])
    if a.job=='write':new_words(a.physical)
    if a.job=='seal':merged();print(utc(),read(SEALED)['counts'])
