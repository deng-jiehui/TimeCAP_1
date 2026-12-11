"""Does joint comparison assign one encoder-issued rain warning to the right city?"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from ablation_stats import RUNS,SEEDS,read,sha,write
from a0_final_score import contrast,draws,weights
from alert_review import OUT as REVIEW
from alert_review_external import projection
from city_transfer_inputs import CITIES,MODEL,OUT as SOURCE,client,periods
from city_transfer_score import samples
from frozen_fifth_replay import PIN,execute,load_bank
from harness import hash_obj,jsonl
from weather_summary_swap import frozen

OUT=RUNS/'timecap_paired_site_warning_k1_order2_seed2026'
SITES=('Philadelphia','San Antonio')
SEED=2026


def inputs():
    dest=SOURCE/'cal'
    texts={r['id']:r['summary'] for r in jsonl(dest/'summaries.jsonl')}
    with np.load(dest/'embeddings.npz') as z:emb=dict(zip(z['ids'],z['vectors']))
    sites={}
    for city,g,_ in samples('cal'):
        if city not in SITES:continue
        ds=CITIES[city];b=load_bank(ds)
        with np.load(dest/(city.replace(' ','_')+'_raw.npz')) as z:
            _,p=projection(ds,z['x'],np.stack([emb[i] for i in g.id]),b)
        np.testing.assert_array_equal(p['ensemble'].argmax(1),g.a0)
        sites[city]=(g,p)
    assert sites[SITES[0]][0].date.equals(sites[SITES[1]][0].date)
    return texts,sites


def plan(out):
    cfg=read(REVIEW/'external_lock.json');assert set(SITES)==set(cfg['eligible'])
    out.mkdir(exist_ok=True)
    frozen(out/'design.json',dict(source=sha(__file__),sites=SITES,inputs='Only previous city CALIBRATION queries, original chronological split, each pair has the same issue date and 24h target. Full sample 125 days in two skilled cities. Exploratory, no independent confirmation or seven-task superiority claim.',
        checks={s:cfg['checks'][s] for s in SITES},block=max(cfg['blocks'][s] for s in SITES),seed=SEED,
        model=MODEL,pin=PIN,temperature=0,top_p=1,max_tokens=600,train_seeds=list(SEEDS),
        hypothesis='A0 determines the number of city alerts. When exactly one of the two sites is alerted, one LLM receives the two original query summaries and allocates the one alert to one of the sites. Both/no alerts unchanged. No true event count, probabilities, previous prediction, or future information in prompt. No case examples in either joint prompt. Same summaries/positions and language model for both instructions.',
        control='Independent classification of both sites in one response, without telling the reader to allocate a single alert. If both or neither predicted, fall back to A0. Additionally compare always preserving A0 and previous independent five-case reader on the same days.',
        order='Use one primary position order from stable hash of date and seed. Also reverse positions for both arms on all triggered dates. A two-call sensitivity fallback keeps the encoder assignment if orders disagree. Primary endpoint uses the one-call design.',
        metrics='All dates, equal-city Macro-F1, accuracy, kappa and balanced accuracy. Among triggered days when exactly one site actually rains, accuracy of which site is warned, day-paired exact McNemar. Dates, not independent city rows, for resampling. Count actual reader requests and tokens for each training seed. Reader generation fixed.'))
    return cfg


def setup(texts,sites):
    g=sites[SITES[0]][0]
    jobs=[];manifest=[]
    for i,day in enumerate(g.date):
        if not any(sites[SITES[0]][1][s][i].argmax()!=sites[SITES[1]][1][s][i].argmax() for s in sites[SITES[0]][1]):
            continue
        date=str(day.date());first=hashlib.sha256(f'{SEED}/{date}'.encode()).digest()[0]%2
        for swap in (0,1):
            loc=first^swap;names=[SITES[loc],SITES[1-loc]]
            reports='\n\n'.join(f"Site {tag} ({city}):\n{texts[city+'/'+date]}" for tag,city in zip(('A','B'),names))
            for task in ('relative','separate'):
                if task=='relative':
                    instruction='Which site is more likely to receive rain during the next 24 hours? Choose one site even if the evidence is close. Reply only A or B.'
                    classes=['a','b']
                else:
                    instruction='For each site decide whether it will rain during the next 24 hours. Reply only A if only A will receive rain, B if only B will receive rain, both if both will receive rain, or neither if neither will receive rain.'
                    classes=['a','b','both','neither']
                msg=[dict(role='system',content='You are a weather forecaster. Use the reports from the previous 24 hours at the two sites.'),
                     dict(role='user',content=reports+'\n\n'+instruction)]
                h=hash_obj(msg)
                j=dict(dataset='two_cities',sample_id=date,arm=task+'_'+str(swap),subset='calibration',position=i,
                       refs=[],prompt_hash=h,messages=msg,class_names=classes)
                jobs.append(j);manifest.append(dict(date=date,task=task,swap=swap,first=loc,prompt_hash=h))
    return jobs,pd.DataFrame(manifest)


def run(out):
    start=time.monotonic();cfg=plan(out);texts,sites=inputs();jobs,manifest=setup(texts,sites)
    frozen(out/'paired_cases.json',manifest.to_dict('records'))
    execute(out,'comparison',jobs,client(MODEL,0,600),3)
    logs={r['prompt_hash']:r for r in jsonl(out/'comparison_responses.jsonl')}
    answers={};cost={}
    for row in manifest.itertuples(index=False):
        k=(row.date,row.task,row.swap);r=logs[row.prompt_hash];ans=r['prediction']
        answers[k]=int(row.first^ans) if ans<2 else -1
        cost[k]=r['usage']['total_tokens']
    dates=sites[SITES[0]][0].date.dt.strftime('%Y-%m-%d').to_numpy()
    y=np.stack([sites[c][0].y.to_numpy() for c in SITES],axis=1)
    ordinary=np.stack([sites[c][0].reader.to_numpy() for c in SITES],axis=1)
    ordinary_cost=sum(int(sites[c][0].reader_tokens.sum()) for c in SITES)
    span,ii=periods('cal')
    w=weights(len(span),max(cfg['blocks'][s] for s in SITES),np.random.default_rng(SEED),5000)[:,ii]
    rec=[];daily=[];boot={};comparison={}
    for seed in ('ensemble',*map(str,SEEDS)):
        a=np.stack([sites[c][1][seed].argmax(1) for c in SITES],axis=1)
        use=a.sum(1)==1
        for method in ('a0','ordinary','relative','separate','relative_both_orders','separate_both_orders'):
            p=a.copy();calls=0;tokens=0;unstable=0
            if method=='ordinary':
                p=ordinary.copy();calls=p.size;tokens=ordinary_cost
            elif method!='a0':
                task=method.split('_')[0]
                for i in np.flatnonzero(use):
                    k=(dates[i],task,0);answer=answers[k];tokens+=cost[k];calls+=1
                    if method.endswith('both_orders'):
                        other=(dates[i],task,1);tokens+=cost[other];calls+=1
                        if answer!=answers[other]:
                            unstable+=1;answer=-1
                    if answer>=0:p[i]=(int(answer==0),int(answer==1))
                np.testing.assert_array_equal(p.sum(1),a.sum(1))
            values=[]
            for j,c in enumerate(SITES):
                v=draws(y[:,j],p[:,j],2,w)
                v['accuracy']=w@(y[:,j]==p[:,j])/w.sum(1)
                values.append(v)
                rec.append(dict(seed=seed,site=c,method=method,**{k:s[0] for k,s in v.items()}))
            if seed=='ensemble':
                boot[method]={k:np.mean([v[k] for v in values],axis=0) for k in values[0]}
            both=use & (y.sum(1)==1)
            rec.append(dict(seed=seed,site='mean',method=method,calls=calls,tokens=tokens,
                    triggered=int(use.sum()),order_disagreement=unstable,decisive=int(both.sum()),
                    assignment_correct=int((p[both]==y[both]).all(1).sum()),
                    **{k:np.mean([v[k][0] for v in values]) for k in values[0]}))
            if seed=='ensemble':
                daily.append(pd.DataFrame(dict(date=dates,method=method,triggered=use,decisive=both,
                    y0=y[:,0],y1=y[:,1],p0=p[:,0],p1=p[:,1])))
    tab=pd.DataFrame(rec);d=pd.concat(daily)
    for other in ('a0','separate','ordinary','relative_both_orders'):
        left=d[d.method=='relative'];right=d[d.method==other]
        true=left[['y0','y1']].to_numpy()
        a=left[['p0','p1']].to_numpy()==true;b=right[['p0','p1']].to_numpy()==true
        mask=left.decisive.to_numpy();ar=a[mask].all(1);br=b[mask].all(1)
        wins=int((ar&~br).sum());loss=int((br&~ar).sum())
        delta={k:boot['relative'][k]-boot[other][k] for k in boot[other]}
        comparison[other]=dict(per_sample=contrast(delta,int((a&~b).sum()),int((~a&b).sum())),
               decisive_days=dict(n=int(mask.sum()),wins=wins,losses=loss,
                 exact_p=binomtest(wins,wins+loss).pvalue if wins+loss else 1.))
    tab.to_csv(out/'metrics.csv',index=False);d.to_csv(out/'predictions.csv',index=False)
    tab.query("seed!='ensemble' and site=='mean'").groupby('method')[['macro_f1','accuracy','kappa','balanced_accuracy']].agg(['mean','std']).to_csv(out/'seed_sensitivity.csv')
    write(out/'paired.json',comparison)
    write(out/'audit.json',dict(seconds=time.monotonic()-start,queries=len(logs),test_used=False))
    print(tab.query("seed=='ensemble' and site=='mean'").to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    with threadpool_limits(limits=1):
        run(p.parse_args().out)
