"""Let the writer see what its first proposed search can actually resolve to and ask for a disqualifier."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_turnstile import (FOLDER,PROPOSALS,AUTO,LEVELS,N,VARIETY,HINTS,pair,pairs,describe,rank,
        evidence,heading,brief,jobs,path as written,config as author,questions,re)
from value_turnquery import (span,qualifier,file as matchfile,links,MODES)
from value_subevent import (mark as rights,verify,evidence as restricted,MODES as SUB,PRIOR,KEYS,outcomes,channel,transfer)
from value_turntrade import (TRIAL as parent,directory,apply,rank_options,plan,DEFAULT,RULE,READ,SOURCE)
from value_seek import request,write,LIMIT,REVISION,SYSTEM
from value_recipe import verify as replies
from value_turnstile import parse as phrase
import value_turnstile,value_turntrade,value_seek,value_recipe

STUDY=ROOT/'amendment'
METHODS=('blank','correct','reward','permuted','alternative','critique')
LINES=8
RULES='aligned'


def prompts(t,s,a,b):
    j=plan(t,s,DEFAULT,BASIC,RULE,SOURCE,'weighted',True)[pair(a,b)]
    return j,questions(t,s)[pair(a,b)][DEFAULT]


def options(t,s):
    x,mask,book=prices(t,s)
    score=worth(t,s,rule=RULES)
    rows=[];received=set();diverse=set()
    for cap in (1,2):
        for j in np.argsort(-score,kind='stable'):
            if not score[j]:break
            r=book[j];key=r['group'],r['code']
            if r['receipt']in received:continue
            if key in diverse and cap==1:continue
            received.add(r['receipt']);diverse.add(key)
            rows.append(dict(j=int(j),line=describe(r),fixed=int(x['fix'][j]),harm=int(x['harm'][j]),
                         g=float(x['g'][j]),lag=float(x['paired'][j]),n=int(x['responses'][j])))
            if len(rows)==LINES:break
        if len(rows)==LINES:break
    return rows


@lru_cache(16)
def glossary(t,s):
    rows=catalogue(t);groups=defaultdict(list)
    for row in rows:
        if row['related']or row['origin'].startswith('body:'):continue
        groups[row['group'],tuple(row['fields'])].append(row)
    output=[]
    for (topic,cols),entry in groups.items():
        names=', '.join(dict.fromkeys(r['code']for r in entry))
        axes=', '.join(dict.fromkeys(r['axis'].replace('forecast hours ','').replace(' after decision','h')
                             for r in entry))
        output.append(f'{topic} [{names}]. Intervals or directions: {axes}. Fields: '+', '.join(cols)+'.')
    return output


def recap(t,s,a,b):
    j,(status,q)=prompts(t,s,a,b)
    row=report(t,s)[1]
    if j<0:result='The service found no positive past value for this search.'
    elif j>=len(row):result='No such identifier or time span is indexed. Use a real alternative from the metadata.'
    else:result='The search resolved to: '+describe(row[j])+'.'
    return 'Your last proposal: '+(q or status)+'. '+result


def seek(t,s,a,b,mode):
    text=[heading(t,a,b),
          'You design one new archive request. Retrieve a discriminating measurement before forecasting.']
    if mode!='blank':text.append(recap(t,s,a,b))
    text+=['Index metadata, visible before any current lookup. Each result is ONE dated report.',*glossary(t,s)]
    if mode not in ('blank','correct'):
        examples=options(t,s)
        if examples:
            text.append('Example historical queries. G=forecast reward over no search. T=reward over a stale issue. '
                'Corrections and harms are also shown. Some associations can be spurious.')
            order=np.random.default_rng(SEED).permutation(len(examples))
            alt=np.random.default_rng(SEED+1).permutation(len(examples))if mode=='permuted'else order
            for u,j in zip(order,alt,strict=True):
                row=examples[j]
                text.append(examples[u]['line']+' G %+.2f T %+.2f fixed %d hurt %d'%(
                         row['g'],row['lag'],row['fixed'],row['harm']))
    if mode=='alternative':text.append('Prefer a different explanation from the first search. Seek a genuine alternative.')
    if mode=='critique':
        text.append('Audit a possible mismatch of the proxy, definition, sign or time interval. '
                    'What concrete measurement distinguishes an apparent event from a qualifying event?')
    text.append('Write TWO short literal search phrases on ONE line separated by a vertical bar. '
       'First, a search for the specific signal. Copy a real identifier, interval and field if possible. '
       'Second, name a different field in the SAME report that could invalidate that interpretation. '
       'You may propose new phrases. Do not put scores, numbers other than durations, explanations or '
       'predicted values in the search. Format: instrument time field | other field. '
       'Use NONE after the bar for no second field. Respond STOP if no search is worthwhile.')
    return '\n'.join(text)


@lru_cache(2)
def schedule(s):
    return {t:{pair(a,b):{v:seek(t,s,a,b,v)for v in METHODS}for a,b in pairs(t)}for t in TASKS}


def file(s):return STUDY/s/'new.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),stage=s,inventory=sha(DONE),cost=sha(ledger(s)),previous=sha(matchfile(s)),
             methods=list(METHODS),lines=LINES,filter=RULES,seed=SEED,seeds=list(SEEDS),model=REVISION,
             tokens=LIMIT,system=digest(SYSTEM),temperature=0.,top_p=1.,helpers=[sha(Path(m.__file__))
                for m in (value_turnstile,value_turntrade,value_recipe,value_seek)])


@lru_cache(2)
def drafted(s):return replies(file(s),schedule(s),cfg(s))


def parse(raw):
    line=clean(raw).strip(' .'+chr(96))
    if line.lower()=='stop':return 'stop','',''
    if line.count('|')!=1:return 'invalid','',''
    a,b=line.split('|')
    status,q=phrase(a)
    b=b.strip(' .'+chr(96))
    if status!='search'or not 1<=len(b.split())<=20 or re.search(r'http|[<>\[\]{}]',b):
        return 'invalid','',''
    return status,q,(''if b.lower()in ('none','na','n/a','stop')else b)


def terms(t,s):
    for key,draft in drafted(s)[t].items():
        for how in METHODS:
            raw=draft[how]
            flag,q,b=parse(raw)
            yield dict(pair=key,method=how,status=flag,primary=q,check=b,raw=raw)


def record(s):
    p=file(s);f=p.with_name('text.json')
    if f.is_file():
        assert read(f)['input']==sha(p)and read(f)['table']==sha(f.with_suffix('.csv'))
        return
    rows=[dict(task=t,**r)for t in TASKS for r in terms(t,s)]
    status=dict(Counter(r['status']for r in rows))
    publish(f,dict(input=sha(p),counts=status,table=table(f.with_suffix('.csv'),rows),utc=utc()))
    print(utc(),s,status)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);p.add_argument('op',choices=('prepare','write','parse'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();s=a.stage
    if a.op=='prepare':
        work=request(schedule(s))[0]
        print(utc(),len(work),'distinct prompts; longest characters',max(len(v[0])for v in work.values()))
    elif a.op=='write':
        # Shared model verifies the selected physical RTX 3090 0/1, remapped to CUDA 2/3.
        write(file(s),cfg(s),schedule(s),a.physical);record(s)
    else:record(s)
