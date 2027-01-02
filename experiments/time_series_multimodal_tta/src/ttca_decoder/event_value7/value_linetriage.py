"""Swap two delivered passages between two frozen readers. Keep all other attributes paired."""
from value_linevalue import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda,INTAKE,FILE,SIGN,SUBJECT,library,source,items,
    WIRE,TOKEN,records,INVENTORY,signature,split,paragraphs,edition,materials,storage,vi,canonical,META,DB,
    datetime,timezone,re,json,gzip,sqlite3,TITLE,RELEASE,FILES,PROOF,LOCATION,TIMES,MAXAGE,
    slots,index,support,text,relevant,meta,vectors)
from value_clippingask import (ANGLES,plan,options,SYSTEM,REVISION,LIMIT,prepare,write,jobs_path,
    done_path,PAID,HIDDEN,MOVED)
from value_claimparse import (recovered,AUGMENTED,COLD,EXPAND,STATISTICAL,SEMANTIC)
from value_claimedit import panel as receipt
from value_clippingseed import accept_topic
from value_casebook import CONTRACT,frequency
from value_incrementask import request
from value_index import query
from value_inquiry import fetch
import value_linebook,value_claimparse,value_claimedit,value_casebook,value_countertopic
from value_linememo import PAIR,CARRIED,FOLDS,material,WIDTH,LIMITATION
import value_linememo
from value_lineask import (PEN,AGENDA,RECORD,STAGES,SEARCH_TERMS,IDEA,NONE,ALT,KEEP,ROLES,EXPRESSIONS,
    queries,selected,frame)
from value_signalresponse import (pay,amounts,evaluate_actions,forecast_panel,agenda,control,fisher,
      weights,price,deliver,strict,posterior,new_prior,seen,collect,decode,empty,freeze,review_calibration,
      BASE,pairs,evaluate,align,save_summary,REPS,BLOCKS,evaluator,training,absent,patch,probe,vote,RIDGE,TOL,ENOUGH)
import value_lineask,value_signalresponse,value_pairs,value_trials,value_factorials as factorial
from value_linerequest import (AUTOMATIC,QUOTE,AUTHOR,PEN_ONLY,AUTO,CHOICES,CELLS,LIST,CATALOG,request_matrix,
       chapter,signatures,CLOSED,stored,catalog)
import value_linerequest,value_localmenu,value_countertest,value_clippingtrade
from value_linevalue import (TRIAL,ROOT,STORE,DONE,OBJECTIVE,TARGET,COUNTER,SKIP,READERS,PEER,MATCH,
    MATCH_FORCE,MUST,IMPOSE,SPEND,OVERRIDE,SCHEDULE,MARGINAL,FEATURES,BUDGET,TECHNIQUE,contrast,
    pricing,market,mark_,reserve,reserved)
from value_clippingreceipt import ordered_values
import value_linevalue,value_family

RECOVER='automatic_finds'
RELAY='author_finds'
PAST=ROOT/'trace'
EXTRA=(REDACT,ALWAYS,SPEND,OVERRIDE,*READERS[1:],RECOVER,RELAY)
ARMS=BUDGET+EXTRA
REFERENCE=(PRIMARY,PRIOR,MEAN)
DESIGN=FEATURES|dict(search_reader=(PEER,RECOVER,RELAY,FULL))
DIRECT=(FULL,PEER,REDACT,ALWAYS,RECOVER,RELAY,*MATCH.values(),*READERS[1:])
SOURCE='open_ledger'


def paired(h,k,v,x):
    # k determines which two passages were bought. v determines which questions interpret their content.
    n,m=h['distinct'].shape
    assert np.array_equal(k>=0,v>=0)
    raw=contrast(h,OBJECTIVE)
    i=np.flatnonzero(k>=0)
    if not len(i):return raw
    bought=h['chosen'][i,k[i]];original=h['chosen'][i,v[i]]
    same=np.all(np.sort(bought)==np.sort(original),axis=1)
    idx=i[~same]
    assert not np.any(h['distinct'][idx,k[idx]]==0)
    if len(idx):
        g,q=x
        a=h['chosen'][idx,k[idx]]
        b=q[v[idx]]
        hit=g(a)
        score=np.einsum('nkd,nrd->nkr',hit,b).max(1)
        raw[idx,v[idx]]=score[:,0].astype(float)-score[:,1].astype(float)
    return raw


def cross(t,s,h,q,order,idx):
    k=q[order];v=q[PEER if order==FULL else FULL]
    load=None
    if np.any(k>=0):
        d=index();ref,table=vectors(s)
        def get(j):
            i=ref[d['key'][j]]
            assert (i>=0).all()
            return table[i]
        load=get,request_matrix(t,idx)
    response=paired(h,k,v,load)
    g={name:y.copy()for name,y in h.items()}
    i=np.flatnonzero(k>=0)
    for key in ('chosen','scans','stamp','distinct'):g[key][i,v[i]]=h[key][i,k[i]]
    return response,g


def view(t,z,idx,now,raw,mode):
    if not idx:return np.empty((0,2)),empty(z)
    before=rows(t,TRAIN)
    x=contrast(stored(t),mode)[:,idx]
    got=forecast_panel(before,z,x,raw)
    d=dict(x=got['shift'],seen=now['scans']>0,known=now['distinct'],ready=got['ready'],
           bill=now['scans'],latest=now['stamp'])
    assert not np.any(d['x'][~d['seen']])
    return market(t)[mode]['coeff'][idx],d


def delivers(t,z,s):
    original=reserved(t,s,z)
    idx,want,pick_=collect(original,len(z['ids']))
    now=chapter(t,s,idx,want)
    assert np.array_equal(now['scans']>0,(now['scans'].max(axis=1,initial=0)>0)[:,None]&want)
    notes=[];items={};reports={}
    standard=view(t,z,idx,now,contrast(now,OBJECTIVE),OBJECTIVE)
    for k in ARMS:
        guide=via={REDACT:FULL,ALWAYS:FULL,SPEND:MUST,OVERRIDE:IMPOSE}.get(k,k)
        rule=REDACT if k==REDACT else ALWAYS if k in (SPEND,OVERRIDE,ALWAYS)else FULL
        data_=now
        if k in (RECOVER,RELAY):
            via=PEER if k==RECOVER else FULL
            guide=FULL if k==RECOVER else PEER
            x,data_=cross(t,s,now,pick_,via,idx)
            a,g=view(t,z,idx,data_,x,OBJECTIVE)
        elif k in READERS[1:]:
            guide=via=FULL
            a,g=view(t,z,idx,now,contrast(now,k),k)
        else:a,g=standard
        q=pick_[guide]
        item,row,receipt=probe(z,q,g,a,TOP,rule)
        item['request']=np.broadcast_to(original[via],z['pred'].shape).copy()
        strict(z,item);items[k]=item
        ix=q>=0
        d=ordered_values(q,data_,'chosen')
        d[~ix]=-1
        wh=ordered_values(q,data_,'distinct')
        np.testing.assert_equal(wh>0,receipt['seen'])
        receipt.update(q=original[via],guide=original[guide],chosen=d,duplicate=wh==1,
                 slots=ix.astype(int)*2,amended=(item['pred']!=z['pred']).sum(0))
        assert np.all(receipt['latest']<z['times'])
        del row['words']
        row.update(requests=int(ix.sum()*2),same=int((wh==1).sum()),filled=int((wh>0).sum()*2),
                  adopted=int(receipt['modified'].sum()),unchanged=int((receipt['seen']&~receipt['modified']).sum()))
        notes.append(dict(task=t,arm=k,**row));reports[k]=receipt
    def equal(group):
        for k in group[1:]:
            for w in ('slots','cost','untaken','failed'):np.testing.assert_equal(reports[k][w],reports[group[0]][w])
    for seq in (DIRECT,(MUST,MATCH_FORCE,SPEND),(IMPOSE,OVERRIDE),*MARGINAL.values()):equal(seq)
    for candidate,base in ((RECOVER,PEER),(RELAY,FULL)):
        np.testing.assert_equal(reports[candidate]['chosen'],reports[base]['chosen'])
    for key in ('p','pred'):np.testing.assert_equal(items[REDACT][key],z[key])
    both=reports[FULL]['chosen'];auto=reports[PEER]['chosen']
    agree=np.all(np.sort(both)==np.sort(auto),1)
    for base,intervene in ((FULL,RECOVER),(PEER,RELAY)):
        np.testing.assert_equal(items[base]['p'][:,agree],items[intervene]['p'][:,agree])
    return items,notes,reports


def left():
    others=[PRIMARY,PRIOR,MEAN,PEER,SCHEDULE,BROAD,*MATCH.values(),MUST,IMPOSE,REDACT,ALWAYS,SPEND,
       OVERRIDE,RECOVER,RELAY,*READERS[1:],*(k for k in CHOICES if k!=FULL)]
    terms=[','.join([FULL,*others]),MUST+','+MATCH_FORCE,PEER+','+MEAN,BROAD+','+MEAN,RELAY+','+PEER,RECOVER+','+PEER]
    for v in MARGINAL.values():terms.append(','.join([v[3],*v[:3],MEAN]))
    return terms


def cfg(s):
    return dict(program=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,design=list(ARMS),
       cases=sha(RECORD),read=sha(DONE),new=signatures(s),previous=sha(mark('rival_evidence',s)),
       orders=sha(mark_(s)),pairs=left(),groups={k:list(v)for k,v in DESIGN.items()},
       code=[sha(Path(v.__file__))for v in (value_linevalue,value_pairs,value_trials,value_countertest,factorial)])


def suite(t,s):
    z=rows(t,s);d=result('rival_evidence',t,s)
    for f in ('times','ids','ix'):np.testing.assert_equal(d[f],z[f])
    prior={k:pick(d,k)for k in REFERENCE}
    for k in ('p','pred'):np.testing.assert_equal(prior[MEAN][k],z[k])
    answers,records,trace=delivers(t,z,s)
    f=PAST/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(trace),**{
            k:np.stack([v[k]for v in trace.values()])for k in trace[FULL]}))
        publish(f,dict(cfg=cfg(s),rows=records,sha=sha(p)))
    b=read(f)
    assert b['cfg']==cfg(s)and b['rows']==records and b['sha']==sha(p)
    return prior|answers


def run(s):
    tic=monotonic();reserve(s);scope=cfg(s)
    assert len(set(ARMS))==len(ARMS)
    pairs(left())
    freeze(TRIAL,s,scope,suite,False)
    f=PAST/s/'complete.json';report=[];files={}
    for t in TASKS:
        g=f.parent/(t+'.json');d=read(g)
        assert d['cfg']==scope and d['sha']==sha(g.with_suffix('.npz'))
        files[t]=sha(g);report+=d['rows']
    if not f.exists():
        publish(f,dict(cfg=scope,files=files,trial=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),report),
                 seconds=monotonic()-tic,utc=utc()))
    d=read(f);assert d['cfg']==scope and d['files']==files and sha(mark(TRIAL,s))==d['trial']
    assert sha(f.with_suffix('.csv'))==d['table']
    if s==CLOSE:review_calibration(TRIAL)

CROSS=factorial.cross
MARGINS=len(DESIGN)*len(factorial.DIRECTIONS)


def joint(panel,names,count):
    for group,labels in DESIGN.items():
        with patch.object(factorial,'ARMS',labels):
            for x in CROSS(panel,names,MARGINS):
                yield x|dict(effect=group+'_'+x['effect'])


def compare():
    now=monotonic()
    effects=pairs(left())
    names=list(dict.fromkeys(name for group in effects for name in group))
    spec=dict(stage=CLOSE,trial=TRIAL,definition=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
             cells={k:list(a)for k,a in DESIGN.items()},direct=[list(v)for v in effects],base=sha(mark(TRIAL,CLOSE)),
             costs=sha(PAST/CLOSE/'complete.json'),blocks=list(BLOCKS),replicas=REPS,
             family='paired and fifteen factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_linebook,value_linevalue,value_linerequest,value_clippingtrade,factorial,value_pairs,evaluator)])
    stage=BASE/TRIAL/'factor';f=stage/'complete.json'
    if f.exists():
        t=read(f);assert t['spec']==spec
        for k,v in t['files'].items():assert sha(stage/(k+'.csv'))==v
        return
    assert not (OUT/'frozen.json').exists()
    arrays={};targets={}
    for task in TASKS:
        data=result(TRIAL,task,CLOSE)
        arrays[task]=align(data,{n:pick(data,n)for n in names})
        targets[task]=training(task)[data['ix']]
    with patch.object(factorial,'cross',joint):
        summary=factorial.comparisons(arrays,targets,pairs=effects)
    for r in summary['factorial']+summary['paired']:
        if r['block']==BLOCKS[0] and r['task']=='equal7':
            label=r['effect']if 'effect'in r else r['left']+' '+r['right']
            print(label,*(round(r[k]*100,4)for k in ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')),
                  r.get('fixes',''),r.get('harms',''),r.get('mcnemar_p',''))
    save_summary(stage,summary,spec,now)




if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(CLOSE,'review','factor'))
    s=p.parse_args().stage
    if s=='factor':compare()
    else:run(s)
