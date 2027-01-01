"""Cross independently mined and model-proposed topics with the same query generator."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_actionloss import apply as current,returns,measure
from value_topicviews import (CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY,FIND,ISSUE,ALL,
     mark as searched,load as topics,press,open_terms,USUAL)
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,weights,paired,post_value,
    plans as priced,act,schedule as policy,historical_age,AUTO,DYNAMIC,RAW,WRITTEN,COLD,FREE)
from value_releaseunit import share
from value_firmness import origin,PRIMARY,PRIOR
from value_offerdesk import best,match
from value_invoice import TRIAL as BILL
import value_actionloss,value_purchases,value_topicviews,value_releaseunit,value_invoice
from value_gatesample import TRIAL as COMPRESSED
from value_reachability import read_ as bound,seal as limits
from value_paidgate import AGENT as ISSUED,ENDOGENOUS,prospective,mask
from value_purchases import BETTER,POST,SEPARATE
import value_gatesample,value_paidgate,value_reachability
from value_specimens import experiences,PANEL,pairs as matched_pairs
from value_briefing import good,language,rewrite,ticket
from value_beats import book,reword
from value_topicviews import (clean_terms,send,zeros,FIELDS,LEN,issued,participants,observed)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import token_score
from value_streamtext import MARK as STREAM
from value_speechbank import SIGN as ARCHIVE
from value_editor import context as description
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from datetime import datetime,timezone
import value_specimens,value_briefing,value_beats,value_seek,value_recipe
import json,re,os
from value_linguist import (ZONE,INVENTORY,T0,T1,T2,WRITERS,WORDS,CONCEPT,BASE,PRF,LLM,
                     METHODS,SOURCES,ingredients,archive_counts,offers,neighbors)
import value_linguist

FIRST=ZONE/'changes.json'
SECOND=ZONE/'queries.json'
DRAFTS=ZONE/'requests.json'
ASK='search'
OPERATIONS=(CONCEPT,WORDS)


def suggestion(t,q):
    side='overpredicted'if q['direction']<0. else 'missed'
    return '\n'.join((description(t,q['side']),'Searchable archive: '+book()[t][q['service']],
        'In settled cases with similar prior forecasts this event was often '+side+
        ' when this vocabulary occurred: '+', '.join([q['seed']]+q['nearby'])+'.',
        'The association is noisy. Turn it into a distinct, specific event or news topic that could explain '
        'the prediction error BEFORE the outcome. If these words are irrelevant, propose a better topic. '
        'Do not invent a measurement or a date. Return only one 2 to 7 word searchable subject, or STOP.'))


def prompts(form):
    work={}
    if form==WORDS:learned=outputs(CONCEPT)
    for t in TASKS:
        requests_={}
        for q in offers(t):
            if q['service']not in SOURCES:continue
            key=str(q['entry'])
            if form==CONCEPT:group={T2:suggestion(t,q)}
            else:
                factory=rewrite if q['style']=='workshop'else reword
                group={T0:factory(t,q['service'],' '.join(q['unassisted']))}
                status,text=learned[t][key][T2]
                if status==ASK and clean_terms(text):group[T2]=factory(t,q['service'],text)
            requests_[key]=group
        work[t]=requests_
    return work


def filename(form):return FIRST if form==CONCEPT else SECOND


def settings(form):
    return dict(code=sha(Path(__file__)),stage=form,source=sha(INVENTORY),model=REVISION,system=digest(SYSTEM),
        parent=sha(FIRST)if form==WORDS else None,tokens=LIMIT,temperature=0.,top_p=1.,seed=SEED,seeds=list(SEEDS),
        program=[sha(Path(x.__file__))for x in (value_beats,value_briefing,value_linguist,value_seek,value_recipe)])


@lru_cache(2)
def outputs(form):
    a=verify(filename(form),prompts(form),settings(form))
    return {t:{k:{g:w.decode(raw)for g,raw in item.items()}for k,item in rows.items()}for t,rows in a.items()}


def draft(t,v,word,service):
    if service==DIGITS:raise ValueError('Shared controls already priced')
    if v!=ASK:return dict(status=v,text=word,terms=[])
    terms=clean_terms(word)
    return dict(status=v if terms else 'empty',text=word,terms=list(terms))


def entries(t):
    early=outputs(CONCEPT);phrases=outputs(WORDS)
    groups=[];data_={}
    for q in offers(t):
        channel=q['service']
        k=str(q['entry'])
        if channel==DIGITS:
            groups.append(dict(fixed=True,**q));continue
        term={T0:(ASK,' '.join(q['unassisted'])),T1:(ASK,q['anchor']),T2:early[t][k][T2]}
        alt={T0:phrases[t][k][T0],T1:(ASK,q['proposal']),T2:phrases[t][k].get(T2,('unavailable',''))}
        if channel not in data_:
            h,x=ingredients(t)
            vocab,tf,_=archive_counts(h,x[channel])
            unit=tf/np.maximum(np.sqrt((tf**2).sum(0)),1.e-9)
            data_[channel]=vocab,unit
        vocab,unit=data_[channel]
        candidates={}
        for author in WRITERS:
            literal=draft(t,*term[author],channel)
            generated=draft(t,*alt[author],channel)
            x=neighbors(literal['terms'],vocab,unit,q['m'])if literal['status']==ASK else ()
            if author!=T2:
                assert list(x)==q['alternative'if author==T0 else 'associated']
            expansion=draft(t,ASK if x else 'unavailable',' '.join(x),channel)
            candidates[author]={BASE:literal,PRF:expansion,LLM:generated}
        groups.append(dict(fixed=False,**q,candidates=candidates))
    return groups


def manifest():
    return dict(control=sha(INVENTORY),models=[sha(filename(f))for f in OPERATIONS],
       code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),token_limit=LIMIT)


def finish():
    tic=monotonic();cfg=manifest()
    if DRAFTS.exists():assert read(DRAFTS)['spec']==cfg;return
    tasks={};rows=[]
    for t in TASKS:
        groups=entries(t);tasks[t]=groups
        for author,method in product(WRITERS,METHODS):
            cells=[q['candidates'][author][method]for q in groups if not q['fixed']]
            valid=[tuple(c['terms'])for c in cells if c['status']==ASK]
            rows.append(dict(task=t,author=author,action=method,n=len(cells),numeric=len(groups)-len(cells),
                    with_terms=len(valid),unique=len(set(valid)),words=sum(map(len,valid)),
                    stopped=sum(c['status']=='stop'for c in cells),
                    invalid=sum(c['status']in ('invalid','empty')for c in cells)))
        print(utc(),t,len(groups),round(monotonic()-tic,1),flush=True)
    publish(DRAFTS,dict(spec=cfg,table=table(DRAFTS.with_suffix('.csv'),rows),tasks=tasks,
            utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def load(t):
    m=read(DRAFTS);assert m['spec']==manifest()
    return m['tasks'][t]


def run(form,physical):
    if form=='assemble':finish();return
    work=prompts(form)
    print(utc(),form,len(request(work)[0]),'distinct prompts',flush=True)
    if physical is None:return
    write(filename(form),settings(form),work,physical)
    ledger=outputs(form)
    print(utc(),form,dict(Counter(x[0]for v in ledger.values()for row in v.values()for x in row.values())))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('task',choices=(*OPERATIONS,'assemble'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();run(a.task,a.physical)
