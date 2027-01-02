"""Read only the union of registered requests once, then audit the full start-to-finish acquisition policy."""
from value_daytrade import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda,INTAKE,FILE,SIGN,SUBJECT,library,source,items,
    WIRE,TOKEN,records,INVENTORY,signature,split,paragraphs,edition,materials,storage,vi,canonical,META,DB,
    datetime,timezone,re,json,gzip,sqlite3,TITLE,RELEASE,FILES,PROOF,LOCATION,TIMES,MAXAGE,
    slots,index,support,text,relevant,meta,vectors)
from value_clippingask import (SYSTEM,REVISION,LIMIT,prepare,write,jobs_path,done_path,PAID,HIDDEN,MOVED)
from value_countertopic import request
from value_casebook import CONTRACT,frequency
from value_index import query
from value_inquiry import fetch
import value_linebook,value_casebook,value_countertopic,value_signalbook,value_index
from value_daydraft import (TASK,BASE,DEPOT,FOUNDATION,LATER,FINAL,GROUPS,EARLY,PROMISE,OFFER,NONE,LENGTH,
    MAXLINE,RULES,portion,locations,info,history,context,generate,interface,invoke,decode,present,finalize,first)
import value_daydraft
from value_daylookup import (FIXED,HIST,DUAL,STATIC,THEME,CLAUSE,WHOLE,ACTS,PRESET,PROPOSE,LIMIT_CHARS,TEST,
    PREFIX,TIME,METHOD,routine,written,programs,protocols,schema,root,file,tag,checkpoint,plan,
    phrases,encode,lookup,highest,batch,summary,search_paths,search_for,returning,search,trace,article,
    assemble,judge_root,scores_file,judge_spec,judge,ratings,dispatch,options)
from value_signalresponse import (pay,amounts,evaluate_actions,forecast_panel,control,fisher,
      weights,price,deliver,strict,posterior,new_prior,seen,collect,empty,freeze,review_calibration,
      BASE as DIAGNOSE,pairs,evaluate,align,save_summary,REPS,BLOCKS,evaluator,training,absent,
      patch,probe,vote,RIDGE,TOL,ENOUGH)
from value_actionloss import condition,EPSILON,REGULARIZATION
from value_backcast import moved
import value_daylookup,value_signalresponse,value_pairs,value_trials,value_factorials as factorial
import value_bench,value_incrementbook,value_actionloss
from value_dayanswer import (BLIND,UNCERTAIN,UNFILTERED,RAW,STRENGTH,VIEWS,TURN,WARMUP,VALID,CHECK,SPLITS,
    AUDIT,LEDGER,part,offset,prior,take,merge,join,stack,ratings_,earlier,responses,collapse,exposure,
    regress,demean,scale,learn,apply,profile,paid,fee,proof,dialog)
import value_dayanswer
from value_daylessons import (STUDY,CARD,WINDOW,METHODS,LATE,JOB,SNIPPET,LANGUAGE,SCOPE,desc,
     measure,trials,memory,similar,unique,neighbors,recalled,note,stimulus,vocab,path,job,
     details,feedback)
import value_daylessons
from value_daychoices import (PILOT,CONTROLLED,COLD,REPEAT,UNAIDED,RANDOM,PLACEBOS,BORROW,TRAINED_TOPIC,TRAINED_WORDS,DEFAULTS,CHOICES,OPTIONS,MIRROR,COLLISION,FEE,ECHO,designs,requests_,signature_,arrange,support_,form,drafts,answered)
import value_daychoices,value_family,value_countertest,value_purchases
from value_daytrade import (TRIAL,ROOT,STORE,DONE,LOCKED,PEER,INDEPENDENT,MATCH,MUST,IMPOSE,AUTOALL,MATCH_FORCE,
          INTEGRATE,REPLACE,SUPPLEMENT,REPLAY,FILLED,CORE,WHAT,CONTENT,TRAINING,CELLS,DESIGN,BUDGET,TECHNIQUE,
          authorized,market,reserve,mark_,reserved,request_spec,acquire)
import value_daytrade,value_dayheader
from value_dayheader import EMPTY

PAST=ROOT/'trace'
SPEND='use_all_proposals'
OVER='no_refusals'
UNCOVER='automatic_full_update'
FULL_AUTO='forced_automatic_update'
COMMON={REDACT:FULL,ALWAYS:FULL,SPEND:MUST,OVER:IMPOSE,UNCOVER:BROAD,FULL_AUTO:AUTOALL}
ARMS=BUDGET+tuple(COMMON)+tuple(EMPTY)
REFERENCE=(PRIMARY,PRIOR,MEAN)
DIRECT=(FULL,PEER,REDACT,ALWAYS,*MATCH.values(),*DESIGN['submitted'])
CROSS=factorial.cross
MARGINS=len(DESIGN)*len(factorial.DIRECTIONS)


def view(h,r):
    assert np.array_equal(h['match']>=0,r['hit'])
    return dict(x=r['shift'],seen=r['hit'],known=r['hit'].astype(int),ready=r['direct'],
          latest=h['stamp'],bill=h['scans'])


def history_check(t,s,z,book):
    n=len(z['ids'])
    chosen=authorized(book,n)
    h=ratings_(LOCKED,t,s,request_spec)
    np.testing.assert_equal(h['requests']!='',chosen)
    for i,row in enumerate(drafts(s)[t]):
        equal={}
        for j in np.flatnonzero(chosen[i]):
            word=row[OPTIONS[j]]
            assert vi.signature(word)==h['requests'][i,j]
            pair=(h['key'][i,j],h['match'][i,j])
            assert equal.setdefault(word,pair)==pair
    np.testing.assert_equal(h['scans']>0,chosen&(h['scans']>0).any(1,keepdims=True))
    return h


def audit(item,receipt,q,h,r,z):
    selected=q>=0
    chosen=seen(q,h,'match')
    chosen[~selected]=-1
    assert np.array_equal(chosen>=0,receipt['seen'])
    receipt.update(chosen=chosen,token=seen(q,h,'key'),slots=selected.astype(int),words=seen(q,h,'words'),
        amended=(item['pred']!=z['pred']).sum(0))
    for k in ('specific','incidental','outside'):receipt[k]=seen(q,r,k)
    np.testing.assert_equal(receipt['specific']|receipt['incidental']|receipt['outside'],receipt['seen'])
    unchanged=~receipt['modified']
    for key in ('p','pred'):np.testing.assert_equal(item[key][:,unchanged],z[key][:,unchanged])
    assert np.all(receipt['latest']<z['times'])


def check(panels,proofs,z):
    for group in (DIRECT,(INTEGRATE,REPLACE),(MUST,MATCH_FORCE,SPEND),
                  (IMPOSE,REPLAY,*FILLED.values(),OVER,AUTOALL,FULL_AUTO),(BROAD,UNCOVER),*DESIGN.values()):
        for k in group[1:]:
            for w in ('slots','cost','untaken','failed'):
                np.testing.assert_equal(proofs[k][w],proofs[group[0]][w])
    for k,base in EMPTY.items():
        for key in ('q','slots','chosen','latest','cost','words'):
            np.testing.assert_equal(proofs[k][key],proofs[base][key])
    for key in ('p','pred'):
        np.testing.assert_equal(panels[REDACT][key],z[key])
        np.testing.assert_equal(panels[FULL][key],panels[DESIGN['submitted'][3]][key])
        np.testing.assert_equal(panels[MUST][key],panels[DESIGN['available'][3]][key])
    # Check equality per date and blind-reader input, even if a different search found that input.
    for i in range(len(z['ids'])):
        seen_={}
        for k in BUDGET:
            token=proofs[k]['token'][i]
            ref=seen_.setdefault(token,k)
            for key in ('p','pred'):assert np.array_equal(panels[k][key][:,i],panels[ref][key][:,i])


def delivers(t,z,s):
    book=reserved(t,s,z)
    h=history_check(t,s,z,book)
    mod=profile(t,s)
    def generate(raw):
        r=apply(z,raw,mod)
        return raw,r,view(raw,r)
    actual=generate(h)
    hidden=generate(value_dayheader.controls(t,s,h))
    a=market(t)['coeff']
    notes=[];items={};reports={}
    for k in ARMS:
        h,r,g=hidden if k in EMPTY else actual
        q=book[COMMON.get(k,EMPTY.get(k,k))]
        rule=REDACT if k==REDACT else ALWAYS if k in COMMON else FULL
        item,row,receipt=probe(z,q,g,a,TOP,rule)
        strict(z,item)
        audit(item,receipt,q,h,r,z)
        row.update(words=int(receipt['words'].sum()),asked_agent=int((q==OPTIONS.index(WHOLE)).sum()),
              no_change=int((receipt['seen']&~receipt['modified']).sum()),
              **{w:int(receipt[w].sum())for w in ('specific','incidental','outside')})
        notes.append(dict(task=t,arm=k,**row));reports[k]=receipt;items[k]=item
    check(items,reports,z)
    return items,notes,reports


def left():
    others=[PRIMARY,PRIOR,MEAN,PEER,INDEPENDENT,BROAD,*MATCH.values(),MUST,IMPOSE,REDACT,ALWAYS,SPEND,OVER,
            AUTOALL,*[k for k in CORE if k!=FULL]]
    terms=[[FULL,*others],[MUST,MATCH_FORCE,MEAN,SPEND],[IMPOSE,REPLAY,*FILLED.values(),AUTOALL,MEAN,OVER],
        [PEER,MEAN],[BROAD,MEAN,UNCOVER,AUTOALL],[INTEGRATE,BROAD,REPLACE,MEAN,FULL],
        [SUPPLEMENT,BROAD,MEAN],[AUTOALL,FULL_AUTO,MEAN],[COLD,MEAN],[BORROW,MEAN],[REPEAT,MEAN]]
    for k,base in EMPTY.items():terms.append([base,k])
    for v in DESIGN.values():terms.append([v[3],*v[:3],MEAN])
    return [','.join(g)for g in terms]


def cfg(s):
    return dict(program=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,design=list(ARMS),
       cases=sha(CARD),read=sha(DONE),masked=sha(value_dayheader.file(s)),new=sha(scores_file(LOCKED,s)),previous=sha(mark('rival_evidence',s)),
       orders=sha(mark_(s)),pairs=left(),groups={k:list(v)for k,v in DESIGN.items()},
       code=[sha(Path(v.__file__))for v in (value_daytrade,value_dayanswer,value_daychoices,
             value_daylookup,value_dayheader,value_pairs,value_trials,value_countertest,factorial)])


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
             family='paired and twelve factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_daylookup,value_daytrade,value_dayanswer,value_daychoices,factorial,value_pairs,evaluator)])
    stage=DIAGNOSE/TRIAL/'factor';f=stage/'complete.json'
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
    import sys
    if sys.argv[1:2]==[LOCKED]:
        dispatch(options((LOCKED,),(CLOSE,FINAL)),request_spec,acquire)
    else:
        p=ArgumentParser(description=__doc__)
        p.add_argument('stage',choices=(CLOSE,FINAL,'factor'))
        s=p.parse_args().stage
        if s=='factor':compare()
        else:run(s)
