"""Prepare matched external-city prompts without inspecting evaluation outcomes."""
import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_stats import ROOT, RUNS, SRC, read, sha, write
from a0_llm_hint import MODEL
from cross_city_event_train import STATIONS, VARIABLES, indices
from forecast_origin_city_panel import FIRST, LAST, data
from frozen_fifth_replay import PIN
from harness import hash_obj, jsonl
from weather_summary_swap import frozen
from wind_field_reader import windows
sys.path.insert(0,str(SRC))
from generate_timecap_deepseek_summaries import CITY_NAMES, weather_messages
from llm_evidence_client import OpenAICompatibleLLMClient, load_env_file

OUT=RUNS/'timecap_city_transfer_latest_k5_phase6_week14_v41_seed2026'
CITIES={'Philadelphia':'weather_ny','San Antonio':'weather_hs','Los Angeles':'weather_sf'}
SMODEL=MODEL


def periods(part):
    days=pd.date_range(FIRST,LAST);a,b=int(.6*len(days)),int(.8*len(days))
    span=days[a+1:b-1] if part=='cal' else days[b+1:]
    return span, np.flatnonzero((np.arange(len(span))//7)%2==0)


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    frozen(out/'protocol.json',dict(source=sha(__file__),sites=CITIES,seed=2026,source_encoder_seeds=[2022,2024,2026],
       city_selection='Nearest nonbenchmark archive city to each original weather task by coordinates, previously identified before the 27-city numeric panel results. New end-to-end labels/comparisons in these locations. City outcomes have been used in numerical-only work.',
       sample='Fixed alternating 7-day blocks starting with the first week in each preexisting 60/20/20 calibration and later period. Same retained dates for all cities. Latest policy: target-site numeric branch trained only on historical hours. Source A0 and five source example cases all predate target calibration. Source cities fixed by geography. Do not assess original official test.',
       summary_note='Archived v4-flash summary service access denied (403) before any usable generation. All new query summaries use the pinned available v4.1 classifier model with the original weather summary prompt and sampling parameters. Historical source cases retain archived summaries.',
       summaries=dict(model=SMODEL,temperature=.7,top_p=1,seed=2022,max_tokens=2048,thinking='disabled',workers=2),
       reader=dict(model=MODEL,pin=PIN,temperature=0,top_p=1,seed=2026,max_tokens=600),
       gate='Before later classification generate baseline A0+LLM replies on each calibration sample. Require positive marginal-permutation-tested kappa (p<.05) of transferred A0, baseline five-case reader and numeric aligned head at .5. If a city fails, leave original reader unchanged, report it as a negative control. No counterfactual seven-task estimate.',
       arms='Original transferred five-case reader, correctly relabeled numeric head, repeated midnight head, shifted inputs with copied labels. All numeric boundaries and upper-third within-class confidence gates fit on unsampled-full earlier cal except its last day. Full system is compared on all selected sites/dates; include inactive sites with unchanged reader. Reuse each measured LLM answer exactly across arms; no generation-seed repeats. Log three training seeds, calendar-block paired intervals, exact McNemar, calls and actual token usage.',
       primary='Equal city Macro-F1 and accuracy; net changes and 95% intervals for aligned versus reader, repeat and copied; compare downstream before interpreting training. Success requires improvement or parity with strong reader across accuracy and F1; all fallback cannot establish gain.'))
    shutil.copy(Path(__file__).with_name('requirements.txt'),out/'requirements.txt')


def client(model,temp,tokens):
    env={};load_env_file(ROOT/'.env',target=env)
    return OpenAICompatibleLLMClient(env['OPENAI_BASE_URL'],model,api_key=env['OPENAI_API_KEY'],temperature=temp,top_p=1,
            max_tokens=tokens,extra_payload={'thinking':{'type':'disabled'}},timeout=90)


def produce(out,part):
    prepare(out)
    if part=='later':assert (out/'locked.json').is_file()
    names,fields=data()
    span,ii=periods(part);dates=span[ii]
    jobs=[];dest=out/part;dest.mkdir(exist_ok=True)
    for city,src in CITIES.items():
        assert city in names
        source_last=indices('historic',src)['dates'][0][-1]+pd.Timedelta(hours=47)
        assert source_last<dates[0]-pd.Timedelta(days=1)
        raw=np.concatenate([windows(fields[k],dates-pd.Timedelta(days=1),[city]) for k in VARIABLES],axis=2)
        assert np.isfinite(raw).all()
        path=dest/(city.replace(' ','_')+'_raw.npz')
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z['x'],raw);np.testing.assert_array_equal(z['dates'],dates.to_numpy())
        else:np.savez_compressed(path,x=raw,dates=dates.to_numpy())
        CITY_NAMES[city]=city
        for day,x in zip(dates,raw):
            sid=city+'/'+day.strftime('%Y-%m-%d');msgs=weather_messages(x,city)
            jobs.append(dict(id=sid,city=city,prompt_hash=hash_obj(msgs),messages=msgs))
    frozen(dest/'summary_inputs.json',[{k:v for k,v in j.items() if k!='messages'} for j in jobs])
    path=dest/'summaries.jsonl';past=jsonl(path);done={r['id']:r for r in past}
    assert len(done)==len(past)
    for j in jobs:
        if j['id'] in done:assert done[j['id']]['prompt_hash']==j['prompt_hash']
    active=[jobs[i] for i in np.random.default_rng(2026).permutation(len(jobs)) if jobs[i]['id'] not in done]
    remote=client(SMODEL,.7,2048)
    def call(j):
        for attempt in range(4):
            try:
                t=time.monotonic();res=remote.chat(j['messages'],seed=2022);ch=res['choices'][0];v=ch['message']['content'].strip()
                assert v and ch['finish_reason']=='stop' and res['model']==PIN
                return dict(id=j['id'],city=j['city'],prompt_hash=j['prompt_hash'],summary=v,usage=res['usage'],served=res['model'],seconds=time.monotonic()-t)
            except Exception as e:
                if attempt==3 or any('HTTP '+str(k) in str(e) for k in (400,401,402,403,404)):raise
                time.sleep(2**(attempt+1))
    with path.open('a',buffering=1) as sink,ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0,len(active),10):
            for row in pool.map(call,active[start:start+10]):sink.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(part,start+len(done)+min(10,len(active)-start),'/',len(jobs),flush=True)
    loaded=jsonl(path)
    assert len(loaded)==len(jobs) and len({r['served'] for r in loaded})==1
    write(dest/'summaries_complete.json',dict(n=len(jobs),served=loaded[0]['served'],sha=sha(path)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--part',choices=('cal','later'),required=True)
    p.add_argument('--out',type=Path,default=OUT);args=p.parse_args();produce(args.out,args.part)
