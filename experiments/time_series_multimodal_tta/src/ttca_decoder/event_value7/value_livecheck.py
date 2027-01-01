"""Evidence-only gates on the paired current and previous retrievals. No adaptive cutoffs."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN,subset,
       zeros,issued)
from value_lexfetch import retrieve as inventory,phase as acquired,address,STAGES,check_result
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate,TRAIN,CLOSE,PHASES
from value_assimilate import state,posterior
from value_firmness import origin,PRIOR,PRIMARY
from value_purchases import plans as priced,DYNAMIC,act
from value_backcast import delivery,absent
from value_reachability import band,possible
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from unittest.mock import patch
import value_topicviews,value_lexprice,value_lexfetch,value_actionloss
from value_liveissue import (ROOT,SERIAL,COLUMNS,combine,load,path,ledger)
from value_lexbid import (TRIAL as TOPIC,MAIN,BRIDGE,schedule,decide,T0,T1,T2,LLM,
    LEXICAL,COMMON,volume,truncate,billed,matched,restricted,service_count)
from value_amendbid import TRIAL as EDITED,CROSS
from value_invoice import TRIAL as INVOICE,ROOTPAY
import value_liveissue,value_lexbid,value_amendbid,value_invoice
from value_livebid import (TRIAL as ISSUE,DETAIL as CATALOG,RESEARCH,SEEDLING,BASE,OPEN,CURRENT,
    COVERED,GRANDFATHER,MODES,fixed)
from value_exposure import identify,connection
from value_bearing import (quote,sanitize,social,ORDERS,OPTIONS,WIDTH,Model,prompt,answers as earlier,
    load as original,SYMBOLS,REVISION,LIMIT,SYSTEM,MODEL_CACHE,hardware,ExitStack,flock,LOCK_EX,LOCK_NB)
from value_bearingcheck import changed,support
from value_concordance import corpus,CATALOGUE
from value_lexbid import TRIAL as LEXICAL_STUDY
import value_livebid,value_bearing,value_bearingcheck
from value_data import CACHE
from value_livepair import (PLACE,MEASURE,CANDIDATES,FREE,EVEN,EARLIER,exposure,load_ as pack,
        mark as gathered,votes,sign)
import value_livepair

TRIAL='livecheck'
AUDIT=PLACE/'support'
WIDE='topic'
STRICT='direct'
GUARDS=(WIDE,STRICT)


def settings(s):
    return dict(stage=s,algorithm=sha(Path(__file__)),author=sha(Path(value_livepair.__file__)),
             inputs=sha(gathered(s)),checks=sha(sign(s)),seeds=list(SEEDS),seed=SEED)


def assess(t,s):
    d,methods,fees=exposure(t,s)
    h=pack(s);log=votes(s);a=h['orders'][t]
    output=methods.copy();z=origin(t,s,PRIMARY)
    rows=[];receipts=[]
    for method in MEASURE:
        base=methods[method]
        yes=base['observed'][0]
        names=a[method]
        tags=[support(log.get(k))for k in names]
        masks={STRICT:np.asarray([v[0]for v in tags]),WIDE:np.asarray([v[1]for v in tags])}
        assert not (masks[STRICT]&~masks[WIDE]).any()
        for i in np.flatnonzero(base['asked'][0]):
            item=h['record'].get(names[i],{})
            receipts.append(dict(task=t,id=str(d['ids'][i]),day=str(d['dates'][i]),method=method,
                 index=int(i),returned=bool(yes[i]),key=names[i],units=int(fees[method][i]),
                 proof=item.get('receipt',''),service=item.get('service',''),
                 decision=tags[i][-1]if yes[i]else 'empty',changes=bool(base['step'][:,i].max()),
                 switched=bool(np.any(base['pred'][:,i]!=z['pred'][:,i]))))
        for key,m in masks.items():
            assert not np.any(m&~yes)
            name=method+'_'+key
            out=changed(base,methods[PRIMARY],m)
            strict(z,out)
            output[name]=out
            active=np.any(out['step']>0.,axis=0)
            rows.append(dict(task=t,n=len(m),method=name,returned=int(yes.sum()),
                 allowed=int(m.sum()),kept=int((yes&~active).sum()),changed=int(active.sum()),
                 decided=int((out['pred']!=z['pred']).any(0).sum())))
    f=AUDIT/s/(t+'.json')
    data=dict(config=settings(s),assignments=receipts,rows=rows)
    if f.exists():assert read(f)==data
    else:publish(f,data)
    return output


def run(s):
    freeze(TRIAL,s,settings(s),assess,False)
    f=AUDIT/s/'complete.json'
    if not f.exists():
        rows=[read(f.parent/(t+'.json'))for t in TASKS]
        tables={k:table(f.parent/(k+'.csv'),[r for a in rows for r in a[k]])for k in ('assignments','rows')}
        publish(f,dict(spec=settings(s),data=tables,source=sha(snapshot(TRIAL,s))))
    else:assert read(f)['spec']==settings(s)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
