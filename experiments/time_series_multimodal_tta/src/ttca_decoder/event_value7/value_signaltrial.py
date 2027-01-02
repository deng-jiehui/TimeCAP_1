"""A shared quote or bulletin observation, keeping the news search assignments fixed."""
from value_signalresponse import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,PLACE,PROXIES,write_file,DELAY,
    H,SNAPSHOT,NORMAL,OLDER,OLD,REPLICA,GROUPS,LAGS,COUNTERPARTS,panel,train,new_prior,eligible,
    CLOSE,TRAIN,SEAL,ADDED,mark,result,pick,strict,posterior,control,locate,partition,venues,source,select,
    MEAN,MAXIMUM,MIN,RIDGE,ENOUGH,TOL,REGISTER,VAULT,HOME,FINISH,SCHEDULE,TICK,MAIN,REPORT,CENTRE,
    rows,bank,slice_,FULL,OPEN,BROAD,ALWAYS,REDACT,SAME,SAME_SEM,SAME_STAT,SAME_TOP,DEFAULT,
    FORCE,FRAMES,MARGINAL,EQUAL,WRITERS,CONTROLS,COUNCIL,EXPAND,SEMANTIC,STATISTICAL,COLD,DRAFTING,
    choose,forecast,weights,amounts,evaluate_actions,pay,price,deliver,TOP,correct,
    read_signal,sliced,fisher,mark_,available,agenda,price_data,appoint,
    seen,collect,decode,empty,freeze,review_calibration,BASE,pairs,evaluate,
    align,save_summary,REPS,BLOCKS,evaluator,PRIMARY,PRIOR,BASES,training,past,
    normal,value,probe,vote,absent,patch,PRICES,dates,forecast_panel,residual,history,tariff,learned)
import value_signalbook,value_signalresponse,value_countertest,value_trials,value_pairs
import value_claimtrial as archive
import value_topicunion as joint
from value_family import evaluate
from value_claimtrial import LIMITED,LIMIT_AUTO,OVERRIDE

TRIAL='report_news'
FOLDER=VAULT/'common'
LABELS=('all','prior','quotes')
FORMS=tuple(LABELS)+('delayed','yesterday','second','quotes_hour','quotes_day','quotes_twin','blank','forced')
VISITS={k:k for k in GROUPS[1:]}|dict(quotes_hour=OLDER,quotes_day=OLD,quotes_twin=REPLICA)
PRESS=(FULL,SAME,BROAD,DEFAULT,REDACT,LIMITED,LIMIT_AUTO,FORCE,ALWAYS,OVERRIDE)
REFERENCE=(PRIMARY,PRIOR,MEAN)
CONTROL='all'
VERSION='news_'+FULL


def contrasts():
    return [','.join([VERSION,*REFERENCE,CONTROL,'news_'+SAME,'news_'+BROAD,'news_'+DEFAULT,
            'news_'+REDACT,FULL,'news_'+FORCE,'news_'+ALWAYS,'news_'+OVERRIDE]),
            'news_'+LIMITED+',news_'+LIMIT_AUTO,
            ','.join([CONTROL,MEAN,'prior','quotes','blank','forced',OLDER,OLD,REPLICA]),
            ','.join(['quotes',MEAN,'quotes_hour','quotes_day','quotes_twin']),
            'news_'+SAME+','+CONTROL,'news_'+BROAD+','+CONTROL]


def decide(md,score,force):
    n=len(score)
    quotes=np.asarray([v['service']==TICK for v in md],bool)
    all_=np.ones_like(score,bool)
    s=dict(all=choose(score,all_),prior=choose(score,all_&~quotes),quotes=choose(score,all_&quotes))
    s['forced']=choose(score,all_,force)
    for k in VISITS:s[k]=s['quotes'if k.startswith('quotes_')else 'all']
    s['blank']=s['all']
    assert set(s)==set(FORMS)
    return {k:s[k]for k in FORMS}


def pack(t,s,requests):
    # Only a list of column IDs chosen BEFORE receipt delivery may be materialised.
    prior=rows(t,TRAIN);now=rows(t,s)
    ids,want,ix=collect(requests,len(now['ids']))
    if not ids:return ix,np.empty((0,2)),{v:empty(now)for v in GROUPS}
    assert prior['end'].max()<now['times'].min()
    earlier=slice_(t,TRAIN)['x'][:,ids]
    tables={};probe_=set(bank(t)[1]['quotes'])
    for v in GROUPS:
        if v!=NORMAL and not probe_.intersection(ids):
            tables[v]=tables[NORMAL];continue
        h=slice_(t,s,v)
        x=np.where(want,h['x'][:,ids],np.nan)
        y=forecast_panel(prior,now,earlier,x)
        latest=h['stamp'][:,ids]*want
        assert np.all(latest<now['times'][:,None])
        assert np.array_equal(latest>0,y['hit'])
        tables[v]=dict(x=y['shift'],seen=y['hit'],ready=y['ready'],known=y['hit'].astype(int),
                       bill=want.astype(int),latest=latest)
    return ix,tariff(learned(t))['coeff'][ids],tables


def instruments(t,s):
    md=bank(t)[0];z=rows(t,s)
    choices=decide(md,*agenda(t,z,tariff(learned(t))))
    mapping,a,g=pack(t,s,choices)
    results={};traces={};stats=[]
    for k,order in choices.items():
        group=VISITS.get(k,NORMAL)
        rule=REDACT if k=='blank'else ALWAYS if k=='forced'else FULL
        item,row,trace=probe(z,mapping[k],g[group],a,TOP,rule)
        item['request']=np.broadcast_to(order,z['pred'].shape).copy()
        strict(z,item);results[k]=item
        trace['q']=order;traces[k]=trace
        del row['words']
        stats.append(dict(task=t,arm=k,**row,dealer=int(np.isin(order,bank(t)[1]['quotes']).sum())))
    for field in ('p','pred'):np.testing.assert_equal(results['blank'][field],z[field])
    return results,stats,traces


def cfg(s):
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,measurements=list(FORMS),
       estimates=sha(PRICES),terms=list(PRESS),reports=sha(mark(archive.TRIAL,s)),pairs=contrasts(),
       related=[sha(Path(m.__file__))for m in (value_signalbook,value_signalresponse,value_countertest,
                     value_pairs,value_trials,joint,archive)])


def suite(t,s):
    z=rows(t,s);raw=result(archive.TRIAL,t,s)
    for key in ('ids','ix','times'):np.testing.assert_equal(z[key],raw[key])
    previous={k:pick(raw,k)for k in REFERENCE+PRESS}
    for field in ('p','pred'):np.testing.assert_equal(previous[MEAN][field],z[field])
    arms,stats,traces=instruments(t,s)
    side={'news_'+key:joint.combine(z,arms[CONTROL],previous[key])for key in PRESS}
    for key in ('p','pred'):np.testing.assert_equal(arms[CONTROL][key],side['news_'+REDACT][key])
    path=FOLDER/s/(t+'.json');p=path.with_suffix('.npz')
    if not path.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[CONTROL]}))
        publish(path,dict(cfg=cfg(s),rows=stats,file=sha(p)))
    d=read(path);assert d['cfg']==cfg(s)and d['rows']==stats and d['file']==sha(p)
    assert not set(previous).intersection(arms)
    return previous|arms|side


def run(s):
    if s=='analyse':evaluate(TRIAL,'mechanism',contrasts());return
    start=monotonic();scope=cfg(s);pairs(contrasts())
    freeze(TRIAL,s,scope,suite,False)
    f=FOLDER/s/'complete.json';stats=[];files={}
    for t in TASKS:
        g=f.parent/(t+'.json');d=read(g)
        assert d['cfg']==scope and d['file']==sha(g.with_suffix('.npz'))
        files[t]=sha(g);stats+=d['rows']
    if not f.exists():
        publish(f,dict(cfg=scope,files=files,trial=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),stats),
                 seconds=monotonic()-start,utc=utc()))
    d=read(f);assert d['cfg']==scope and d['files']==files and sha(mark(TRIAL,s))==d['trial']
    assert sha(f.with_suffix('.csv'))==d['table']
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=(CLOSE,'review','analyse'))
    run(parser.parse_args().stage)
