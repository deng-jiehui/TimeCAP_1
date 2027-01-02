"""Issue a separate signed query. The writer never sees the reward, condition name, or prior columns."""
from value_topiccredit import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,re,SPEC,TRAIN,EARLY,ROOT,POINT,WX,GROUP,CONTRACT,PAPER,
    COLUMNS,TYPES,LOCK,REVISION,SYSTEM,LIMIT,prior,combine,eligible,plan,output,fixed,FIELDS,
    TRUE,ABSENT,SHIFT,ARMS,MIN,TOL,ENOUGH,INITIAL,services,earlier,lookup,note,evidence,statements,
    uncorrelated,mechanical,AREA,PLAN_,DRAFT,OPEN,ALL,NONCONTENT,PLAIN,proposals,preliminary,
    DESCRIPTION,frequency,service_text,interpret)
from value_speechbank import TOKEN,BLOCK
import value_topiccredit,value_speechbank

WORDS=AREA/'terms.json'
SEAL=AREA/'ledger.json'
COUNT=4
NONE=frozenset(('none','na','nil','-','empty',''))
SEP=re.compile(r'[\s,;]+')
DISPLAY=('Choose 1 to 4 terms IN TOTAL. List terms with higher readings if the target holds first, '
         'a vertical bar, then terms with lower readings if the target holds. Separate terms with spaces. '
         'Use NONE for an empty side. No punctuation except the bar, no comments. '
         'Example format: alpha beta | gamma. For no useful measurable terms output STOP.')


def columns(k):return [v for v in COLUMNS[k]if v not in NONCONTENT]


def prompt(r):
    k,t=r['kind'],r['t']
    a,b=(SPEC[t]['classes'][r[v]]for v in ('a','b'))
    mode=('Write concrete single English words from a plausible public announcement or article. '
         'The reading is how frequently the exact word occurs in the available documents. '
         'Choose any relevant words, no phrases.') if k==PAPER else (
         'Use ONLY these exact column names: '+' '.join(columns(k))+
         '. The reading is the typical observed value across available rows. No operators or thresholds.')
    return '\n'.join([SPEC[t]['question'],DESCRIPTION[frequency(t)],
        f'Target is "{b}" as opposed to "{a}".',service_text(k),'Topic to investigate: '+r['topic'],
        mode,DISPLAY])


def jobs():
    g={t:{}for t in TASKS}
    for r in preliminary():
        i=str(r['slot'])
        box=g[r['t']].setdefault(i,{})
        if r['status']=='ready':box[r['arm']]=prompt(r)
    return g


def cfg():
    return dict(code=sha(Path(__file__)),topics=sha(DRAFT),plan=sha(PLAN_),seed=SEED,seeds=list(SEEDS),
         count=COUNT,model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,
         parents=[sha(Path(m.__file__))for m in (value_topiccredit,value_speechbank)])


def written(write=False,physical=None):
    return output(WORDS,jobs(),cfg(),write,physical,True)


def part(s):
    x=s.strip().lower()
    if x in NONE:return []
    return list(dict.fromkeys(SEP.split(x)))


def parse(k,raw):
    s=raw.strip().strip('\x60"').strip().rstrip('.')
    if s.upper()=='STOP':return 'declined',[],[]
    if s.count('|')!=1 or '\n'in s:return 'layout',[],[]
    pos,neg=map(part,s.split('|'))
    if not pos and not neg:return 'declined',[],[]
    if len(pos)+len(neg)>COUNT:return 'length',[],[]
    if set(pos)&set(neg):return 'conflict',[],[]
    if k==PAPER:
        if any(not TOKEN.fullmatch(w)for w in pos+neg):return 'term',[],[]
        if any(w in BLOCK for w in pos+neg):return 'stopword',[],[]
    elif not set(pos+neg)<=set(columns(k)):return 'field',[],[]
    return 'valid',pos,neg


def compile_(r,word):
    status=r['status']
    if status=='ready':status,pos,neg=parse(r['kind'],word)
    else:
        assert not word
        pos=[];neg=[]
    return r|dict(generated=word,result=status,positive=pos,negative=neg)


def rows():
    data=written()
    return [compile_(r,data[r['t']][str(r['slot'])].get(r['arm'],''))for r in preliminary()]


@lru_cache(1)
def ledger():
    spec=cfg()|dict(queries=sha(WORDS))
    if not SEAL.exists():
        tic=monotonic();r=rows()
        counts={k:dict(Counter(v['result']for v in r if v['arm']==k))for k in ALL}
        publish(SEAL,dict(spec=spec,rows=r,figures=counts,hash=digest(r),
             table=table(SEAL.with_suffix('.csv'),r),seconds=monotonic()-tic,utc=utc()))
    d=read(SEAL)
    assert d['spec']==spec and d['hash']==digest(d['rows'])and d['table']==sha(SEAL.with_suffix('.csv'))
    return d['rows']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=('write','seal'));p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='write':written(True,a.physical)
    else:
        ledger()
        print(utc(),read(SEAL)['figures'])
