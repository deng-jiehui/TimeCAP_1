"""Audit only prior predictions and archived issue identities. No task outcomes, no recomputation."""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_wireclock import PLAN,scope
from value_validity import BASE,TRAIN,CLOSE,PHASES,prior,informative,state,STAMP
from value_validity import (history,controls,posterior,normal,residual,freeze,snapshot,pick,result,strict,
        review_calibration,absent,delivery,moved,UNIT,MAXIMUM,EPSILON,infer,evaluate,PRIMARY,INCUMBENT,
        PRIOR,origin,STUDY,AUTOMATIC,softmax,logit,expit,product,chain)
from value_purchases import weights,value,ENOUGH
from value_skills import logits
from value_data import training,fixed
import value_wireclock,value_validity,value_trials,value_assimilate,value_actionloss,value_purchases
from value_euroclose import (WHERE,VAULT,SIGN,LIST,SOURCE,H,DELAY,LATER,HISTORY,raw,positions)
from value_facets import collection,NOTE,POINT,AERO,PAPER
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import words,token_score
from value_antecedent import project
import value_facets,value_euroclose,value_seek,value_recipe,value_voices
from value_regional import (HOME,RULES,CURRENT,CAUTION,EURO,DAYS,MIN,COLUMNS,EFFECTS,PHASE1,
    PHASE2,ASSIGN,CHUNK,period,before,desk,cards,mark as archives)
import value_regional
from scipy.special import ndtri
from value_regionalfit import (load as history_,mark as mature,training_data,forward,future,
        MATERIAL,NUMBERS,ERASE,EPS,readout)
from value_leadjudge import (Model,hardware,ExitStack,MODEL_CACHE)
import value_regionalfit,value_leadjudge
from value_jurors import verdict,shortlist,LABELS,heading,MARK as COVERAGE
from value_index import storage,vi,query as vectorize,signature,META
import value_jurors,value_index
from value_editor import (BRAIN,THEME,PHRASE,INK,SELF,BLIND,NOISE,STYLES,SUPPORT,RIVAL,SLOTS,
    BANK,questions,ref,importance,menu,cite,dest as manuscripts,answers)
import value_editor
from value_regionindex import routes,located,report,plain
import value_regionindex
from value_offerdesk import (PLACE,AGENT,FAST,AUTO,SOURCE_MATCH,CALENDAR,PERMITTED,POLICIES,
       QUESTION,PRIORITY,SOFT,WITHOUT,PREVIOUS,RAW,REWRITTEN,NO_GATE,FORCE,FORCED,REPLAY,STALE,HIDE,
       STAMP_ONLY,permitted,soft,score,candidates,lookup,best,match,all_plans,execute)
import value_offerdesk

TEST='offerdesk'
DEST=PLACE/'traces'


def intent(t,s):
    f=PLACE/s/(t+'_orders.json')
    assert sha(f)==read(PLACE/s/'complete.json')['files'][t]
    return read(f)


def compare(t,s,a,b,packet):
    u=pick(packet,a);v=pick(packet,b)
    n=len(u['request'][0]);k=u['p'].shape[-1];x=desk(t)[0];ix=packet['ix']
    positions=u['request'][0];others=v['request'][0]
    row=np.arange(n);use=u['observed'][0];they=v['observed'][0]
    hit=use&they
    j=x['offer'][positions//k];l=x['offer'][others//k]
    ref=x['receipt'][ix,j];alt=x['receipt'][ix,l]
    same_event=hit&(ref==alt)
    same_field=hit&(positions//k==others//k)
    same_action=hit&(positions==others)
    assert (ref[use]!='').all()and (alt[they]!='').all()and not np.any(same_field&~same_event)
    changed=(u['pred']!=v['pred']).any(0)
    newer=(u['p']!=v['p']).any((0,2))
    assert not np.any(same_action&newer)
    assert not np.any(changed&~newer)
    return dict(task=t,left=a,right=b,n=n,eligible=int((positions>=0).sum()),
        fixed=int((others>=0).sum()),matched=int(hit.sum()),same_record=int(same_event.sum()),
        same_field=int(same_field.sum()),same_action=int(same_action.sum()),different_probs=int(newer.sum()),
        different_classes=int(changed.sum()),new_realizations=int((changed&hit&~same_event).sum()))


def usage(t,s,packet):
    q=pick(packet,AGENT);base=pick(packet,PRIMARY);z=desk(t)[0]
    ix=packet['ix'];j=q['request'][0];k=q['p'].shape[-1]
    h=history_(t);split=period(t);cls=cards(t)
    asked=j>=0;hit=q['observed'][0]
    moved_=(q['step']>0).any(0)
    changed=(q['pred']!=base['pred']).any(0)
    assert np.all(~moved_|hit)and np.all(~hit|asked)
    row=dict(task=t,n=len(ix),no_ask=int((~asked).sum()),asked=int(asked.sum()),miss=int((asked&~hit).sum()),
          rejected=int((hit&~moved_).sum()),moved=int(moved_.sum()),changed=int(changed.sum()))
    actions=[]
    for v in np.unique(j[asked]):
        field,c=divmod(int(v),k)
        first=split[1];last=split[2]
        which=j==v;source=cls[field]['offer']
        id_=z['receipt'][ix,source]
        releases=len(set(id_[hit&which]))
        g=h['brier'][:,field,c];f=h['net'][:,field,c]
        actions.append(dict(task=t,record=cite(t,field),event=c,n=int(which.sum()),hits=int(sum(hit&which)),
                issues=releases,uses=int(sum(moved_&which)),changed=int(sum(changed&which)),
                earlier_gain=float(g[first].sum()),later_gain=float(g[last].sum()),
                earlier_net=float(f[first].sum()),later_net=float(f[last].sum())))
    return row,actions


def run(s):
    cfg=dict(code=sha(Path(__file__)),observed=sha(snapshot(TEST,s)),plans=sha(PLACE/s/'complete.json'),stage=s)
    f=DEST/s/'complete.json'
    if f.exists():
        assert read(f)['spec']==cfg
        return
    tic=monotonic();rows=[];counts=[];log=[]
    for t in TASKS:
        d=result(TEST,t,s)
        a=pick(d,AGENT)
        np.testing.assert_array_equal(a['request'][0],intent(t,s)['plans'][AGENT])
        row,actions=usage(t,s,d);counts.append(row);log.extend(actions)
        for name in (CALENDAR,SOURCE_MATCH,PREVIOUS,'adapt_learn_topic','adapt_learn_phrase'):
            rows.append(compare(t,s,AGENT,name,d))
        for p in EFFECTS:rows.append(compare(t,s,p+'_learn_topic',p+'_learn_phrase',d))
    sig={n:table(f.parent/(n+'.csv'),dataset)for n,dataset in
           (('identities',rows),('traffic',counts),('actions',log))}
    publish(f,dict(spec=cfg,files=sig,seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);run(p.parse_args().stage)
