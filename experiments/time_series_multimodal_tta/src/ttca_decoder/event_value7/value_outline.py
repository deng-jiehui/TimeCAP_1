"""Ask the 9B agent to identify a measurable question before opening reports.

The model proposes a subject and how to look for a fact. Its STOP is preserved.
Search examples are earlier observations, never the set of executable actions.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,BULLETIN,CONTRACT,CALENDAR,
   AXES,SMOOTH,EPS,CAP,MEAN,MARGINAL,MINIMUM,matrix,partitions,proportions,move,
   load,mark as indexed,signal,fit)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_data import fixed
from value_casebook import CONTRACT as RULES,frequency
from value_assimilate import limit
import re,value_partition,value_seek,value_casebook

HOME=FOLDER/'brief'
STAGE='fit'
PROMPTS=HOME/'proposal.json'
TABLE=HOME/'first.json'
THEMES=('open','cards','lesson','wrong')
BRIEFS=14
PRIOR=.2
PAPERS=(DESCRIPTOR,'publisher words')
CONTEXT=24
SUBJECTS=('mechanism','alternative')
ADVICE='lesson'


def keys(t):
    if t not in informative():return ()
    return tuple(partitions(len(SPEC[t]['classes'])))


def title(t,a):
    def group(g):return ' or '.join(SPEC[t]['classes'][j]for j in g)
    return [group(g)for g in keys(t)[a]]


def combined(row):
    units=row['axis'].replace(' minutes before cutoff',' min').replace('forecast hours ','').replace(
          ' after decision',' h').replace('first 24 h from decision','24h')
    issuer=row['issuer']
    if issuer.lower()==units.lower():units=''
    if row['kind']==DESCRIPTOR:units='word share'
    return w.clean(' '.join([issuer,units,row['term']]))


def describe(t,a):
    A,B=title(t,a)
    return '\n'.join(['You can open published reports to help answer: '+SPEC[t]['question'],
      'Outcomes are defined as follows. '+RULES[frequency(t)],
      'The baseline already sees the historical series, summary and these routine feeds: '+', '.join(fixed(t))+'.',
      'A = '+A+'. B = '+B+'. Restrict the question to distinguishing A from B. '
      'Other outcomes should receive no information. It is useful to check a common cause affecting several classes.'])


def advice(t,a,seen):
    h,z=history(t,seen);l,r=keys(t)[a]
    left=np.isin(h['y'],l);right=np.isin(h['y'],r)
    p=h['p'];q,_=proportions(p)
    call=q[:,a]>.5
    return ('On settled history the prior favored A incorrectly '+str(int((call&right).sum()))+
          ' times and favored B incorrectly '+str(int((~call&left).sum()))+
          ' times. Observed counts were '+str(int(left.sum()))+' vs '+str(int(right.sum()))+'.')


def shortlist(t,a,s=STAGE):
    rows,d=load(t,s)
    x=d[MEAN+'_score'][:,a]
    rank=np.abs(x)+PRIOR*abs(d[MARGINAL+'_score'][:,a])
    n=d[MEAN+'_n'].ravel()
    chosen=[];issuers=set()
    for i in np.argsort(-rank,kind='stable'):
        row=rows[i]
        if n[i]<CONTEXT or rank[i]<=EPS or row['issuer']in issuers:continue
        chosen.append(int(i));issuers.add(row['issuer'])
        if len(chosen)==BRIEFS:break
    return chosen


def samples(t,a,v):
    rows,d=load(t,STAGE)
    chosen=shortlist(t,a)
    order=np.random.default_rng(SEED+a).permutation(chosen)
    refs=np.roll(order,1)if v=='wrong'else order
    summary=[]
    for j,k in zip(order,refs,strict=True):
        z=d[MEAN+'_score'][k,a]
        raw=d[MARGINAL+'_score'][k,a]
        text=combined(rows[j])
        if v in ('lesson','wrong'):text+=f' ({z:+.1f}, {raw:+.1f})'
        summary.append(text)
    return '\n'.join(summary)


FORMAT=('Reply on one line with two short free English search phrases separated by one semicolon. '
        'Before the semicolon name one source or subject. After it give the specific field, event words or '
        'interval to search inside that subject. No scores, dates or explanations. '
        'If no credible incremental fact can be found in time, answer only STOP.')


def ask(t,a,case,v):
    text=[describe(t,a)]
    question=('Pick a leading indicator that can change this comparison.'if case=='mechanism'else
            'Find a different possible cause that would defeat an extrapolation of the current conditions.')
    text.append(question+' No current evidence has been opened. You may search any public event, outlook, '
                'nearby observation, contemporary news, official release or market movement.')
    if v!='open':
        text.append('Examples of searchable measurements. You may name an unlisted fact or topic.')
        if v in ('lesson','wrong'):
            text.append(advice(t,a,STAGE))
            text.append('Numbers indicate historical association with A (positive) or B (negative) for high values '
                 'of each fact, after accounting for the baseline then overall. Beware coincidental patterns.')
        text.append(samples(t,a,v))
    text.append(FORMAT)
    return '\n'.join(text)


def tag(a,case):return str(a)+'-'+case


@lru_cache(1)
def jobs():
    return {t:{tag(a,k):{v:ask(t,a,k,v)for v in THEMES}for a in range(len(keys(t)))for k in SUBJECTS}for t in TASKS}


def parse(text):
    status,query=w.decode(text)
    if status!='search':return status,'',''
    tokens=[x.strip('. "[]')for x in query.split(';')]
    if len(tokens)!=2 or any(not re.search('[a-zA-Z]',v)for v in tokens):return 'invalid','',''
    return status,*tokens


def params():
    return dict(code=sha(Path(__file__)),inputs=sha(indexed(STAGE)),preflight=sha(STAMP),stage=STAGE,
        entry=sha(Path(value_partition.__file__)),themes=list(THEMES),roles=list(SUBJECTS),
        system=digest(SYSTEM),temperature=0.,top_p=1.,max_tokens=LIMIT,model=REVISION,seed=SEED,
        seeds=list(SEEDS),limits={t:int(limit(t,STAGE))for t in TASKS},samples=BRIEFS)


@lru_cache(1)
def direct():return verify(PROMPTS,jobs(),params())


def summarize():
    m=sha(PROMPTS)
    if TABLE.exists():
        d=read(TABLE)
        assert d['prompts']==m and d['parsed']==sha(TABLE.with_suffix('.csv'))
        return
    examples=[]
    for t,clauses in direct().items():
        for label,row in clauses.items():
            for v,answer in row.items():
                k,g,a=parse(answer)
                examples.append(dict(task=t,clause=label,prompt=v,status=k,topic=g,detail=a,raw=w.clean(answer)))
    counts=dict(Counter(r['status']for r in examples))
    publish(TABLE,dict(prompts=m,parsed=table(TABLE.with_suffix('.csv'),examples),counts=counts,utc=utc()))
    print(utc(),counts)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('preflight','write','parse'))
    p.add_argument('--physical',choices=(0,1),type=int);a=p.parse_args()
    if a.stage=='preflight':
        prompts,_=request(jobs())
        print(utc(),len(prompts),max(len(x[0])for x in prompts.values()),digest(params()))
    else:
        if a.stage=='write':
            # On ustc 3090 physical 0,1 map to logical 2,3. write verifies before loading.
            assert a.physical is not None
            write(PROMPTS,params(),jobs(),a.physical)
        summarize()
