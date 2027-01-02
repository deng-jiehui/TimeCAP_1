"""Translate a proposed hypothesis into a literal, auditable search expression."""
from value_asksets import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,ROOM,REPO,re,NAMES,FUTURES,ASSETS,LAG,HORIZON,HOUR,
    MINUTE,SETUP,data,digest,save_npz,OUT,BASE,CLOCKS,POINT,WX,GROUP,CONTRACT,MARKET,SCHEMAS,
    PAPER,TYPES,COLUMNS,LAST,ROLL,LOCK,MAX_LAG,get,news,BLOCK,tokens,write_file,TRAIN,CLOSE,EARLY,
    PHASES,prior,combine,eligible,FIRST_PASS,STAMP,SPEC,batches,subset_,START,TRAIN_WIDTH,MIN,
    request,submit,settings,verify,REVISION,SYSTEM,LIMIT,fixed,ROOT,PLAN,DRAFT,FIELDS,MODES,FOCUS,
    IDEA,FIRST,REWRITE,VERSION,LENGTH,WORDS,eligible_rows,hints,context,plan,output,valid,topics)
from value_setquery import parse,Query,AGG,execute
import value_asksets,value_setquery

WORDS_FILE=ROOT/'written.json'
BASELINE=ROOT/'initial.json'
RULES=('Write ONLY one query line. Allowed forms: RATE condition (fraction of rows satisfying it), '
       'or MEAN field, MAX field, MIN field, RANGE field, STD field, optionally followed by IF condition. '
       'RANGE is maximum minus minimum. A condition uses a field, one of > >= < <= = !=, then a number '
       'or another field. Combine at most three tests using AND or OR. No other functions, subtraction, '
       'percent signs, parentheses, quotes or SQL. Use only the stated fields exactly. '
       'If no valid interpretation fits, output STOP.')
TEXT=('A word field is @ followed by an English word. Its value is the literal number of occurrences of '
      'that word in that document. Use any word you want. Example format: RATE @travel>0 AND @holiday>0')
CASE='Example format using dummy variables: MAX variable IF feature>0 AND other<20'


def prompt(k,topic):
    return '\n'.join([RULES,TEXT if k==PAPER else CASE,FIELDS[k],
         'Available fields: '+' '.join(COLUMNS[k]),'Search question: '+topic])


def translations(h,ideas):
    return {t:{i:{REWRITE:prompt(h[t][i]['kind'],q[IDEA])}
        for i,q in d.items()if valid(q[IDEA])=='valid'}for t,d in ideas.items()}


def config():
    return dict(source=sha(Path(__file__)),scope=sha(PLAN),topics=sha(DRAFT),seed=SEED,seeds=list(SEEDS),
            code=[sha(Path(m.__file__))for m in (value_setquery,value_asksets)])


def written(ready=False,physical=None):
    jobs=translations(plan(),topics())
    return output(WORDS_FILE,jobs,config(),ready,physical,True)


def label(k,topic,line):
    if valid(topic)!='valid':return valid(topic),''
    if line.strip().strip('.').upper()=='STOP':return 'declined',''
    q=parse(k,line)
    if q is None:return 'bad_query',''
    assert parse(k,q.text())==q
    return 'formed',q.text()


def record(d,ideas,lines):
    for t,h in d.items():
        for i,v in h.items():
            topic=ideas[t][i][IDEA]
            q=lines[t].get(i,{}).get(REWRITE,'')
            status,tool=label(v['kind'],topic,q)
            yield dict(t=t,slot=int(i),kind=v['kind'],a=v['main'],b=v['other'],focus=v['focus'],
                  topic=topic,generated=q,status=status,tool=tool)


def collect():
    cfg=dict(config=config(),words=sha(WORDS_FILE))
    tic=monotonic();f=BASELINE
    if f.exists():
        r=read(f)
        assert r['spec']==cfg and r['table']==sha(f.with_suffix('.csv'))and digest(r['rows'])==r['hash']
        return r['rows']
    rows=list(record(plan(),topics(),written()))
    totals=dict(Counter(v['status']for v in rows))
    publish(f,dict(spec=cfg,rows=rows,hash=digest(rows),table=table(f.with_suffix('.csv'),rows),
       successes=totals,utc=utc(),seconds=monotonic()-tic))
    print(utc(),totals,flush=True)
    return rows


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('write','seal'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='write':written(True,a.physical)
    else:collect()
