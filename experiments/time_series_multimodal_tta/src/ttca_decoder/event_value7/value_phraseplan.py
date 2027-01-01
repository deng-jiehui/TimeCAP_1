"""The planner may invent any topical span, learn from real search failures or refrain."""
from value_data import (OUT,CACHE,TASKS,SPEC,SETUP,SEED,SEEDS,DAY,Path,read,sha,digest,publish,
    np,training,save_npz,monotonic,utc,ArgumentParser,table,defaultdict,Counter,lru_cache)
from value_validity import prior,informative,STAMP,CLOSE,PHASES,state,origin,PRIMARY,PRIOR
from value_regional import period,before,PHASE1,PHASE2,EFFECTS,CHUNK
from value_speechbank import articles,signature,source,layout,BLOCK,SIGN
from itertools import chain,product
from hashlib import sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import gzip,re,os,json
import value_speechbank,value_validity,value_regional
from value_concordance import HERE,DOCS,CATALOGUE,WORDS,MAX_WORDS,normalize,parse,corpus,reduce_group,windows
from value_validity import controls
from value_purchases import ENOUGH
from scipy.sparse import csr_matrix
import value_concordance
from value_cuebook import (LEADS,POS,NEG,SIGNS,ACTOR,SHAM,OPEN,AUTO,STYLES,PERIOD,TOPICS,TOTAL,
                           key,panel,alphabet,dates,incidence,stable)
from value_editor import context
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
import value_cuebook,value_editor,value_seek,value_recipe

PLAN=HERE/'queries'
RETURNS=HERE/'coaching.json'
SUBJECT='topic'
LANGUAGE='wording'
FORMS=(SUBJECT,LANGUAGE)
ROUND1,ROUND2=EFFECTS
NO='stop'
ASK='search'
ERROR='invalid'
OPTIONS=3
MANNER=(*STYLES,AUTO)


def slots(t):
    if t not in informative():return ()
    return tuple(product(range(len(SPEC[t]['classes'])),SIGNS))


def file(stage,form):
    return PLAN/stage/(form+'.json')


def unpack(raw,form):
    text=raw.strip().strip(chr(96)+'"\'').strip().rstrip('.').strip()
    if text.lower()=='stop':return NO,()
    parts=[x.strip().strip('"\'')for x in text.split('|')]
    if not 1<=len(parts)<=(1 if form==SUBJECT else OPTIONS):return ERROR,()
    if any(not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9 -]*',x)for x in parts):return ERROR,()
    terms=tuple(dict.fromkeys(parse(x)for x in parts))
    if not all(terms)or 'stop'in terms:return ERROR,()
    return ASK,terms


def coaching(t,c,side,style):
    return read(RETURNS)['feedback'][t][key(c,side)][style]


def ask(t,c,side,style,stage):
    brief=panel(t)[style][key(c,side)]
    lead=', '.join(e['word']for e in brief)
    purpose='increase'if side==POS else 'decrease'
    note=('Earlier corpus, phrases common in this source (no outcome information): ' if style==OPEN else
          'Early leads pointing in this direction in two periods after accounting for the forecast. Some are chance correlations: ')
    return '\n'.join(s for s in (
        context(t,c),
        'Find one observable development that could '+purpose+' the chance of the stated event, beyond the existing forecast.',
        note+lead+'. These are suggestions only. Invent another phrase if better.',
        coaching(t,c,side,style)if stage==ROUND2 else '',
        'Give a single short verbatim phrase a news report or official bulletin might actually use for that '
        'development. Favor specific mechanisms over boilerplate, place names or vague wording. '
        'The index will match consecutive words in the body. Use ordinary English without quotation marks. '
        'Return the phrase alone in 1 to 4 words or STOP if no useful subject is plausible.')if s)


def expand(t,c,text):
    return '\n'.join((context(t,c),'Chosen topic phrase: '+text,
        'Write a new literal search for this same phenomenon. Produce up to three alternative phrasings '
        'which would occur verbatim in a report, including abbreviations where appropriate. Each must refer '
        'to this same subject and polarity. Omit the exact original. No explanation, dates or punctuation. '
        'Give alternatives separated by |, each containing 1 to 4 consecutive English words, or STOP.'))


@lru_cache(4)
def prompts(stage,form):
    work={}
    for t in TASKS:
        todo={}
        for c,side in slots(t):
            k=key(c,side);group={}
            for style in STYLES:
                if form==SUBJECT:q=ask(t,c,side,style,stage)
                else:
                    status,terms=actions(stage,SUBJECT)[t][k][style]
                    if status!=ASK:continue
                    q=expand(t,c,terms[0])
                group[style]=q
            todo[k]=group
        work[t]=todo
    return work


def cfg(stage,form):
    return dict(code=sha(Path(__file__)),stage=stage,form=form,source=sha(LEADS),model=REVISION,
        feedback=sha(RETURNS)if stage==ROUND2 else None,seed=SEED,seeds=list(SEEDS),
        earlier=sha(file(stage,SUBJECT))if form==LANGUAGE else None,limit=MAX_WORDS,variants=OPTIONS,
        dependencies=[sha(Path(m.__file__))for m in (value_editor,value_cuebook,value_seek,value_recipe)],
        temperature=0.,top_p=1.,tokens=LIMIT,system=digest(SYSTEM))


@lru_cache(4)
def actions(stage,form):
    d=file(stage,form);work=prompts(stage,form)
    raw=verify(d,work,cfg(stage,form))
    return {t:{k:{style:unpack(x,form)for style,x in group.items()}
        for k,group in todo.items()}for t,todo in raw.items()}


def arrange(t,stage,style,c,side):
    k=key(c,side)
    if style==AUTO:
        ranked=panel(t)[ACTOR][k]
        return (tuple(x['word']for x in ranked[:1]),tuple(x['word']for x in ranked[:OPTIONS+1]))
    status,query=actions(stage,SUBJECT)[t][k][style]
    if status!=ASK:return (),()
    more=actions(stage,LANGUAGE)[t][k][style][1]
    return query,tuple(dict.fromkeys(query+more))


def run(stage,form,physical):
    f=file(stage,form);work=prompts(stage,form)
    print(utc(),stage,form,len(request(work)[0]),'distinct requests',flush=True)
    if physical is None:return
    write(f,cfg(stage,form),work,physical)
    x=actions(stage,form)
    print(utc(),stage,form,dict(Counter(status for t,v in x.items()for g in v.values()
            for status,terms in g.values())),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=EFFECTS);p.add_argument('form',choices=FORMS)
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    run(a.stage,a.form,a.physical)
