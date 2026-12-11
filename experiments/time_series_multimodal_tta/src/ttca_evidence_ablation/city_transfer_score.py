"""Lock calibration skills, then score the fixed paired three-city cascade experiment."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ablation_stats import SEEDS, metrics, read, sha, skill, write
from a0_final_score import contrast, draws, weights
from city_transfer_inputs import CITIES, OUT, periods
from forecast_origin_risk_check import candidates
from frozen_fifth_replay import PIN
from harness import jsonl, parse_prediction
from weather_summary_swap import frozen

ARMS = ('aligned','repeat','copied')
NAMES = ('macro_f1','accuracy','kappa','balanced_accuracy')


def samples(part):
    dest=OUT/part
    assert sha(dest/'reader_responses.jsonl')==read(dest/'reader_complete.json')['responses']
    summaries={r['id']:r for r in jsonl(dest/'summaries.jsonl')}
    replies={r['sample_id']:r for r in jsonl(dest/'reader_responses.jsonl')}
    jobs={j['sample_id']:j for j in read(dest/'reader_manifest.json')}
    assert summaries.keys()==replies.keys()==jobs.keys()
    span,idx=periods(part)
    days=span[idx]
    for city in CITIES:
        file='calibration.csv' if part=='cal' else 'predictions.csv'
        nums=pd.read_csv(OUT/'numeric'/city.replace(' ','_')/file,parse_dates=['date'],dtype={'seed':str})
        nums=nums[nums.date.isin(days)]
        assert (nums.groupby('date').y.nunique()==1).all()
        truth=nums.groupby('date').y.first().loc[days].to_numpy(int)
        probs=nums.pivot(index='date',columns=['arm','seed'],values='p').loc[days]
        assert probs.shape==(len(days),len(ARMS)*(len(SEEDS)+1)) and np.isfinite(probs.values).all()
        rows=[]
        for d,y in zip(days,truth):
            sid=city+'/'+d.strftime('%Y-%m-%d')
            rep,s,j=replies[sid],summaries[sid],jobs[sid]
            assert rep['prompt_hash']==j['prompt_hash'] and rep['refs']==j['refs'] and rep['a0']==j['a0']
            assert s['served']==rep['returned_model']==PIN
            assert parse_prediction(rep['raw'],j['class_names'])==rep['prediction']
            rows.append(dict(id=sid,date=d,y=y,reader=rep['prediction'],a0=j['a0'],
                             summary_tokens=s['usage']['total_tokens'],reader_tokens=rep['usage']['total_tokens']))
        yield city,pd.DataFrame(rows),probs


def block_length(errors, indices):
    # The seven-day omissions remain actual gaps at every calendar lag.
    residual=pd.Series(np.asarray(errors,float),index=indices)
    for lag in range(1,min(20,len(residual)//4)+1):
        old=residual.reindex(indices-lag).to_numpy()
        used=np.isfinite(old)
        now=residual.to_numpy()[used]
        if used.sum()<3 or min(np.std(now),np.std(old[used]))==0:
            return lag
        if abs(np.corrcoef(now,old[used])[0,1])<1/np.sqrt(used.sum()):
            return lag
    return min(20,len(residual)//4)


def calibrate():
    skills,blocks={},{}
    _,ii=periods('cal')
    for city,rows,probs in samples('cal'):
        y=rows.y.to_numpy()
        pred=dict(reader=rows.reader.to_numpy(),a0=rows.a0.to_numpy(),
                  aligned=(probs['aligned','ensemble'].to_numpy()>=.5).astype(int))
        skills[city]={k:skill(y,v,2,2026) for k,v in pred.items()}
        blocks[city]=max(block_length(y!=v,ii) for v in pred.values())
    enabled=[c for c in CITIES if all(s['kappa']>0 and s['kappa_permutation_p']<.05 for s in skills[c].values())]
    frozen(OUT/'locked.json',dict(skills=skills,eligible=enabled,blocks=blocks,block=max(blocks.values()),
          rules=sha(OUT/'numeric/rules.json'),reader=sha(OUT/'cal/reader_responses.jsonl'),scorer=sha(__file__),
          reader_script=sha(Path(__file__).with_name('city_transfer_reader.py'))))
    for c,values in skills.items():
        print(c,[(name,round(v['kappa'],3),round(v['balanced_accuracy'],3),round(v['kappa_permutation_p'],4))
                 for name,v in values.items()],flush=True)
    print('Eligible:',enabled,flush=True)


def evaluate():
    start=time.monotonic()
    locked=read(OUT/'locked.json')
    assert locked['scorer']==sha(__file__) and locked['reader_script']==sha(Path(__file__).with_name('city_transfer_reader.py'))
    assert locked['reader']==sha(OUT/'cal/reader_responses.jsonl') and locked['rules']==sha(OUT/'numeric/rules.json')
    rules=read(OUT/'numeric/rules.json')
    span,idx=periods('later')
    w=weights(len(span),locked['block'],np.random.default_rng(2026),5000)[:,idx]
    assert np.all(w.sum(1)>0)
    data=[];table=[];boot={}
    for city,rows,probs in samples('later'):
        y=rows.y.to_numpy();llm=rows.reader.to_numpy()
        for seed in ('ensemble',*map(str,SEEDS)):
            for arm in ('reader',*ARMS):
                mask=np.zeros(len(y),bool);prediction=llm.copy()
                if arm!='reader' and city in locked['eligible']:
                    rule=rules[city][arm+'/'+seed]
                    cls,flags=candidates(probs[arm,seed].to_numpy(),rule['boundary'],rule['gates'])
                    mask=flags['both']
                    prediction[mask]=cls[mask]
                score=metrics(y,prediction,2)
                table.append(dict(city=city,arm=arm,seed=seed,**{k:score[k] for k in NAMES},
                        n=len(y),calls=int((~mask).sum()),summary_tokens=int(rows.summary_tokens[~mask].sum()),
                        reader_tokens=int(rows.reader_tokens[~mask].sum())))
                if seed=='ensemble':
                    current=draws(y,prediction,2,w)
                    current['accuracy']=w@(y==prediction)/w.sum(1)
                    boot[city,arm]=current
                data.append(rows.assign(city=city,arm=arm,seed=seed,exited=mask,pred=prediction))
    frame=pd.concat(data,ignore_index=True);tab=pd.DataFrame(table)
    frame.to_csv(OUT/'paired_predictions.csv',index=False)
    tab.to_csv(OUT/'metrics.csv',index=False)
    daily=frame[frame.seed=='ensemble'].pivot(index=['city','id','y'],columns='arm',values='pred')
    groups={'all':list(CITIES),**{c:[c] for c in CITIES}}
    if locked['eligible']:
        groups['eligible']=locked['eligible']
    paired={}
    for name,sites in groups.items():
        g=daily.loc[daily.index.isin(sites,level='city')]
        truth=g.index.get_level_values('y').to_numpy()
        ok=g.aligned==truth
        for ref in ('reader','repeat','copied'):
            old=g[ref]==truth
            d={k:np.mean([boot[c,'aligned'][k]-boot[c,ref][k] for c in sites],axis=0) for k in NAMES}
            paired[name+'/'+ref]=contrast(d,int((ok&~old).sum()),int((old&~ok).sum()))
    write(OUT/'paired.json',paired)
    agg=tab.groupby(['arm','seed']).agg({**{k:'mean' for k in NAMES},
              **{k:'sum' for k in ('n','calls','summary_tokens','reader_tokens')}}).reset_index()
    agg.to_csv(OUT/'aggregate.csv',index=False)
    agg[agg.seed!='ensemble'].groupby('arm')[list(NAMES)].agg(['mean','std']).to_csv(OUT/'seed_sensitivity.csv')
    write(OUT/'evaluation.json',dict(seconds=time.monotonic()-start,n=len(daily),eligible=locked['eligible'],
              block=locked['block'],bootstrap=5000,test_used=False,bootstrap_seed=2026,
              prediction_file=sha(OUT/'paired_predictions.csv'),paired=sha(OUT/'paired.json')))
    print(agg[agg.seed=='ensemble'].to_string(index=False),flush=True)
    print(paired['all/reader'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('calibrate','evaluate'),required=True)
    with threadpool_limits(limits=1):
        if p.parse_args().stage=='calibrate':
            calibrate()
        else:
            evaluate()
