"""Seven-task historical check of the externally defined two-city comparison prompt."""
import argparse
import time
import hashlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ablation_stats import ROOT,RUNS,read,sha,write
from alert_pair_probe import OUT as PILOT
from alert_review import OUT as REVIEW,seven
from city_transfer_inputs import MODEL,client
from frozen_fifth_replay import SOURCE,execute
from harness import hash_obj
from pressure_omission import read_pickle
from weather_summary_swap import frozen

OUT=RUNS/'timecap_paired_site_warning_k1_order2_seven_cal_seed2026'
PAIR=('weather_ny','weather_hs')
NAMES=('New York','Houston')


def original_dates(ids):
    dates=np.asarray(read_pickle(ROOT/'dataset/weather/dates.pkl'),dtype='datetime64[D]')
    ix=[int(s.rsplit('_',1)[1]) for s in ids]
    return pd.DatetimeIndex(dates[ix])+pd.Timedelta(days=1)


def jobs_for_sites(texts,sites,names):
    g=sites[names[0]][0]
    jobs=[];manifest=[]
    for i,day in enumerate(g.date):
        if not any(sites[names[0]][1][s][i].argmax()!=sites[names[1]][1][s][i].argmax() for s in sites[names[0]][1]):
            continue
        date=str(day.date());first=hashlib.sha256(f'{2026}/{date}'.encode()).digest()[0]%2
        for swap in (0,1):
            loc=first^swap;display=[names[loc],names[1-loc]]
            reports='\n\n'.join(f"Site {tag} ({city}):\n{texts[city+'/'+date]}" for tag,city in zip(('A','B'),display))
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


def run():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    cfg=read(REVIEW/'seven_lock.json')
    assert set(PAIR)==set(cfg['eligible'])
    frozen(OUT/'protocol.json',dict(pilot=sha(PILOT/'design.json'),protocol='Frozen single-call relative, same two summaries and separate-prediction ablation, counterbalanced order. Reuse earlier seven-task historical calibration-tail IDs and qualified city list from veto experiment; current technique not selected on these joint responses. Development check only. Other five tasks retain original reader in all intervention arms. No official test or previously locked select.',script=sha(__file__),calibration=sha(REVIEW/'seven_lock.json'),model=MODEL,seed=2026,temperature=0,top_p=1,max_tokens=600))
    sites={};texts={}
    for part,ds,d in seven():
        if part!='later' or ds not in PAIR:continue
        c=NAMES[PAIR.index(ds)];dates=original_dates(d['ids'])
        original={r['sample_id']:r['summary'] for r in read(SOURCE/f'{ds}_inputs.json')['rows']}
        texts.update({c+'/'+str(day.date()):original[i] for day,i in zip(dates,d['ids'])})
        sites[c]=pd.DataFrame(dict(date=dates)),d['p']
    assert sites[NAMES[0]][0].date.equals(sites[NAMES[1]][0].date)
    jobs,m=jobs_for_sites(texts,sites,NAMES)
    # Verify different city identifiers are the only adaptation to the frozen prompt builder.
    from alert_pair_probe import SITES,setup
    renamed={name:sites[city] for name,city in zip(SITES,NAMES)}
    renamed_text={name+'/'+key.split('/',1)[1]:v for name,city in zip(SITES,NAMES) for key,v in texts.items() if key.startswith(city+'/')}
    check,check_manifest=setup(renamed_text,renamed)
    local,local_manifest=jobs_for_sites(renamed_text,renamed,SITES)
    assert check==local and check_manifest.equals(local_manifest)
    frozen(OUT/'paired_cases.json',m.to_dict('records'))
    execute(OUT,'comparison',jobs,client(MODEL,0,600),3)
    write(OUT/'complete.json',dict(seconds=time.monotonic()-start,sha=sha(OUT/'comparison_responses.jsonl')))


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
