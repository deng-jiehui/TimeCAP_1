"""Differential tests of the learned comparison with identical historical targets and forecasts."""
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
from value_outline import (HOME,STAGE,PROMPTS,TABLE,THEMES,BRIEFS,PRIOR,PAPERS,CONTEXT,SUBJECTS,ADVICE,
            keys,title,combined,describe,advice,shortlist,samples,FORMAT,ask,tag,jobs,parse,direct)
from value_precursor import vi,query as vectorize,storage,signature,META,DB,Vectors,sqlite3,closing
from value_voices import heading as oldheading,words as oldwords
from value_witnesses import entries as oldentries
from value_speechbank import TOKEN,BLOCK
import value_outline,value_precursor,value_voices
from value_earmarks import (EXTRA,MODES,RESOLUTION,labels,issued,tokens,joined,Search,
        docs,texts,publish_,match_literal,overlap,receipt)
import value_earmarks
from value_inspection import (INFO,FORECAST,HISTORY,TRAIN,BATCH,POS,FIRST,NARROW,BROADER,
    ALPHA,ARTIFICIAL,VARIATIONS,paid,rewards)
import value_inspection
from value_recontact import (PAPER,WRITTEN,FINAL,OPTIONS,NAMES,REFERENCE,LIMITED,POLICY,
        OUTSIDE,TERMS,responses,proposals)
from value_swap import base, CALENDAR as STRONG
from value_stipulate import TRIAL as AUTOMATIC
import value_recontact,value_swap,value_stipulate
from value_conditions import (BACKGROUND,RECIPE,WINDOW,GROUP,SCHEDULE,SHIFT,SURFACE,AGENCY,BASELINES,MATCHES,
     SEARCH,RATE,ALTERNATE,ACTIONS,TAX,WEIGHT,PRICE,responses_,availability,classification,lookup,words_,
     grade,select,sign_credit,price,value,opportunities,quote,compile_,decision,anchor,apply)
import value_conditions

TRIAL='portions'
MAIN='agent'
REFERENCE_ARMS=('routine','calendar','complete','global')
SHARED=('learned','simple','stable','trend','utility','class')


def cases():
    yield MAIN,dict(agent=REFERENCE)
    for v in MATCHES:
        if v!=REFERENCE:yield v,dict(agent=v)
    for v in SHARED:
        for g in ('publisher','price'):
            yield g+'_'+v,dict(matched=g,agent=v)
    for a in ALTERNATE:
        yield a,dict(agent=REFERENCE,choice=a)
    for arm,r in [('ignore_keep',dict(filter_='all')),('past',dict(response='past')),
        ('reverse',dict(response='reverse')),('hidden',dict(response='hidden')),
        ('reduced',dict(scale=.5))]:
        yield arm,dict(paired=MAIN,**r)
    for v in (REFERENCE,'learned'):
        yield v+'_fields',dict(agent=v,price_control='fields')
        yield v+'_all_dates',dict(agent=v,opportunity='always')
        yield v+'_raw',dict(agent=v,space=MARGINAL)
        yield v+'_soft',dict(agent=v,opportunity='soft')
        yield v+'_forced',dict(agent=v,require='forced',filter_='all',opportunity='always')
        yield v+'_only_benefit',dict(agent=v,require='improves')
        yield v+'_only_safe',dict(agent=v,require='corrected')
        yield v+'_add',dict(agent=v,prior='calendar')
        yield v+'_add_only_safe',dict(agent=v,prior='calendar',require='corrected')


def suite(t,s):
    background=result(AUTOMATIC,t,s)
    out={a:pick(background,a)for a in REFERENCE_ARMS}
    if t not in informative():return out|{a:out['routine']for a,_ in cases()}
    v=state(t,s);requests={}
    for a,kw in cases():
        method=kw.pop('agent',REFERENCE);match=kw.pop('matched',None);lock=kw.pop('paired',None)
        prior=kw.pop('prior',BACKGROUND);space=kw.pop('space',MEAN)
        body={f:kw.pop(f)for f in ('response','filter_','scale')if f in kw}
        if match:order=anchor(t,s,requests[MAIN],method,space,prior,match)
        elif lock:order=requests[lock]
        else:order=decision(t,s,method,space=space,prior=prior,**kw)
        requests[a]=order
        assert a not in out
        out[a]=apply(t,s,order,prior,space,**body)
    for k in ['p','pred']:np.testing.assert_equal(out['hidden'][k],v[k])
    for k in ['observed','request','asked']:np.testing.assert_equal(out['hidden'][k],out[MAIN][k])
    return out


def spec(s):
    return dict(script=sha(Path(__file__)),forecaster=sha(Path(value_conditions.__file__)),
        measurements=sha(indexed(s)),writer=sha(FINAL),history=sha(INFO),preflight=sha(STAMP),
        stage=s,target=MAIN,arms=[[name,q]for name,q in cases()],earlier=sha(snapshot(AUTOMATIC,s)),
        routine=BACKGROUND,source=sha(Path(value_swap.__file__)),seed=SEED,seeds=list(SEEDS))


def audit(s):
    f=ACTIONS/s/'audit.json';source_=sha(snapshot(TRIAL,s))
    if f.exists():
        d=read(f)
        assert d['source']==source_ and d['rows']==sha(f.with_suffix('.csv'))
        return
    import value_speechbank
    tic=monotonic();items=[]
    for t in TASKS:
        if t not in informative():continue
        z=state(t,s);out=result(TRIAL,t,s)
        rows,d=load(t,s)
        m,b=value_partition.inventory(t)
        assert rows==labels(t)
        k=len(keys(t))
        for arm,settings in cases():
            rec=pick(out,arm)
            for i in np.flatnonzero(rec['asked'][0]):
                j,a=divmod(rec['request'][0,i],k)
                x=rows[j];src=x['source']
                at=d['prev'][i]if arm=='past'else z['ix'][i]
                ts=b['at'][at,src];receipt=b['receipt'][at,src]
                seen=bool(rec['observed'][0,i])
                if seen:assert 0<ts<z['times'][i]and receipt
                cost=x['expense'];entries=0;chars=0
                if x['kind']==DESCRIPTOR:
                    doc=value_speechbank.transfer(t,x['issuer'])
                    entries=doc['count'][at];chars=doc['chars'][at]
                items.append(dict(task=t,arm=arm,id=z['ids'][i],i=i,a=a,j=j,column=combined(x),issuer=x['issuer'],
                      prior=settings.get('prior',BACKGROUND),kind=x['kind'],cost=cost,documents=entries,
                      chars=chars,at=ts,cut=z['times'][i],origin=x['origin'],key=receipt,seen=int(seen),
                      changed=int(np.any(rec['step'][:,i]>0.))))
    publish(f,dict(source=source_,rows=table(f.with_suffix('.csv'),items),count=len(items),utc=utc(),
        seconds=monotonic()-tic))


if __name__=='__main__':
    q=ArgumentParser();q.add_argument('stage',choices=('cal','review'))
    s=q.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,False)
    audit(s)
    if s=='cal':review_calibration(TRIAL)
