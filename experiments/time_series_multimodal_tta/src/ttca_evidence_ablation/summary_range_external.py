"""Two new sites: certify before making a cold summary request, then audit against exhaustive forecasts."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ablation_stats import RUNS,SEEDS,SRC,read,sha,skill,write
from alert_pair_seven import original_dates
from a0_llm_hint import ARCHIVE
from city_transfer_inputs import MODEL,client
from city_transfer_reader import PHYSICAL_TO_LOGICAL,embeddings
from city_transfer_score import block_length
from cross_city_event_train import VARIABLES
from frozen_fifth_replay import PIN,SOURCE,execute
from harness import hash_obj,jsonl
from run_timecap_faithful_incontext import CITY_NAMES,DatasetBundle,build_user_prompt,system_prompt
from single_case_reader import unit
from summary_range import ScoreRange,final_class,radius_from,read_vote,scores
from summary_range_inputs import OUT as DEV,K,archived_net,choose,forward_views
from weather_source_audit import CACHE
from weather_summary_swap import frozen
from wind_field_reader import windows

OUT=RUNS/'timecap_summary_range_k8_alpha05_boston_dallas_seed2026'
SITES={'Boston':'weather_ny','Dallas':'weather_hs'}
PERIOD={'cal':pd.date_range('2017-02-01',periods=90),'eval':pd.date_range('2017-05-05',periods=90)}
SEED_NAMES=('ensemble',*map(str,SEEDS))


def setup(out):
    out.mkdir(parents=True,exist_ok=True)
    with ZipFile(CACHE/'historical_hourly_weather.zip') as arc:
        loc=pd.read_csv(arc.open('city_attributes.csv')).set_index('City')
    rad=np.deg2rad(loc[['Latitude','Longitude']])
    for city,parent in [('Boston','New York'),('Dallas','Houston')]:
        lat,lon=rad.loc[parent]
        h=np.sin((rad.Latitude-lat)/2)**2+np.cos(lat)*np.cos(rad.Latitude)*np.sin((rad.Longitude-lon)/2)**2
        candidates=h.drop(['New York','Houston','San Francisco','Philadelphia','San Antonio','Los Angeles'])
        assert candidates.idxmin()==city
    frozen(out/'protocol.json',dict(source=sha(__file__),geometry=sha(Path(__file__).with_name('summary_range.py')),
         seven_protocol=sha(DEV/'protocol.json'),seven_results=sha(DEV/'evaluation/aggregate.csv'),
         cities=SITES,choice='Geographically nearest archive cities to NY/Houston after excluding the three benchmark and three previously studied transfer sites. Preceding archive numerical-only study included these locations through May 2016. Do not open either scoring target column until eager and lazy predictions are committed.',
         split='For each city: 720 earlier actual source summary/window pairs uniformly indexed across the frozen source train bank for label-free substitution, 90 new target-city calendar dates for skill and radius, 90 later new target-city dates for assessment (80/10/10 across domains). Parent A0 weights, normalization and the original five-case reader retain their entire existing source training bank. Require source model training and validation timestamps before Feb 2017. Both cities share dates retained with finite 24h prior five-channel history after past-only 6h filling and complete targets. Report exclusions. No use of official source test.',
         method='Same centered-log-score convex hull plus .05 split-calibrated Euclidean radius. Both cal skill tests must have positive kappa and fixed-margin permutation p<.05. Ineligible sites preserve original A0 with the exact reader shortcut. All targets kept as negative controls. No tuning. Use both pure A0 and original local fusion .05; primary live deployment is three-seed ensemble fusion .05, paired exact classes vs eager restricted and unrestricted A0. Publish differences and costs versus nearest/random/no-radius/mean and unrestricted with reader shortcut. Replayed train seeds only; fixed per-prompt decoding.',
         live='Compute candidate scores using only numeric inputs and past source text. Write summary exits before issuing any evaluation summary request. On remaining rows compute projected real score then ask the five-case reader only when its answer could change the class. Seal all live classes before filling in the omitted answers for ablations or scoring. If no site qualifies, keep evaluation labels sealed until a useful negative-control analysis is specified.',
         cal_dates=[str(d.date()) for d in PERIOD['cal'][[0,-1]]],eval_dates=[str(d.date()) for d in PERIOD['eval'][[0,-1]]],
         seed=2026,training_seeds=SEEDS,k=K,alpha=.05,model=MODEL,pin=PIN,summary_temperature=.7,summary_seed=2022,summary_max_tokens=2048,
         reader_temperature=0,reader_seed=2026,reader_max_tokens=600,top_p=1,physical_to_logical=PHYSICAL_TO_LOGICAL))


def input_windows(out,part):
    dest=out/part;dest.mkdir(exist_ok=True)
    labels=list(SITES)
    dates=PERIOD[part];fields=[]
    with ZipFile(CACHE/'historical_hourly_weather.zip') as arc:
        for name in VARIABLES:
            with arc.open(name+'.csv') as stream:
                tab=pd.read_csv(stream,usecols=['datetime',*labels],parse_dates=['datetime'],index_col='datetime')
            fields.append(tab.ffill(limit=6))
    raw={c:np.concatenate([windows(f,dates-pd.Timedelta(days=1),[c]) for f in fields],axis=2) for c in labels}
    ok=np.logical_and.reduce([np.isfinite(v).all((1,2)) for v in raw.values()])
    frame={c:v[ok].astype('float32') for c,v in raw.items()};days=dates[ok]
    for c,v in frame.items():
        path=dest/(c+'_raw.npz')
        if path.exists():
            with np.load(path) as w:np.testing.assert_array_equal(w['x'],v);np.testing.assert_array_equal(w['dates'],days)
        else:np.savez_compressed(path,x=v,dates=days.to_numpy())
    return days,frame


def observe(days,part):
    assert len(days.difference(PERIOD[part]))==0
    hours=pd.DatetimeIndex((days.values[:,None]+np.arange(24)*np.timedelta64(1,'h')).ravel())
    lines=set(((hours-pd.Timestamp('2012-10-01 12:00'))/pd.Timedelta(hours=1)).astype(int)+1)
    with ZipFile(CACHE/'historical_hourly_weather.zip') as arc,arc.open('weather_description.csv') as stream:
        f=pd.read_csv(stream,usecols=['datetime',*SITES],skiprows=lambda i:i>0 and i not in lines,index_col='datetime',parse_dates=['datetime'])
    assert f.index.equals(hours)
    complete=f.notna().all(1).to_numpy().reshape(-1,24).all(1)
    result=pd.DataFrame(index=days[complete])
    for c in SITES:
        txt=np.char.lower(np.char.strip(f[c].to_numpy().reshape(-1,24)[complete].astype(str)))
        result[c]=((np.char.find(txt,'rain')>=0)&(txt!='light rain')).any(1).astype(int)
    return result


def sid(city,d):return city+'/'+str(pd.Timestamp(d).date())


def collect_summaries(dest,rows):
    from generate_timecap_deepseek_summaries import CITY_NAMES as NAMES,weather_messages
    dest.mkdir(exist_ok=True,parents=True)
    keys=sorted(rows)
    path=dest/'summaries.jsonl'
    if not keys:
        path.touch(exist_ok=True)
        assert not jsonl(path)
        return {}
    messages={}
    for i in keys:
        city=i.split('/')[0];NAMES[city]=city
        messages[i]=weather_messages(rows[i],city)
    frozen(dest/'summary_manifest.json',{i:hash_obj(messages[i]) for i in keys})
    replies={r['id']:r for r in jsonl(path)}
    assert len(replies)==len(jsonl(path)) and set(replies)<=set(keys)
    for i,r in replies.items():assert r['prompt_hash']==hash_obj(messages[i]) and r['served']==PIN
    api=client(MODEL,.7,2048)
    def request(i):
        for retry in range(4):
            try:
                start=time.monotonic();res=api.chat(messages[i],seed=2022);ch=res['choices'][0]
                assert res['model']==PIN and ch['finish_reason']=='stop' and ch['message']['content'].strip()
                return dict(id=i,city=i.split('/')[0],summary=ch['message']['content'].strip(),served=PIN,
                            prompt_hash=hash_obj(messages[i]),usage=res['usage'],seconds=time.monotonic()-start)
            except Exception as exc:
                if retry==3 or any('HTTP '+str(k) in str(exc) for k in (400,401,402,403,404)):raise
                time.sleep(2**(retry+1))
    todo=np.random.default_rng(2026).permutation([k for k in keys if k not in replies]).tolist()
    with path.open('a',buffering=1) as sink,ThreadPoolExecutor(max_workers=4) as pool:
        for first in range(0,len(todo),16):
            for work in as_completed([pool.submit(request,i) for i in todo[first:first+16]]):
                r=work.result();sink.write(json.dumps(r,ensure_ascii=False)+'\n');replies[r['id']]=r
            print('summaries',dest.parent.name,dest.name,len(replies),'/',len(keys),flush=True)
    assert set(replies)==set(keys)
    return replies


def bank(city):
    from fnspid.train_structured_only import safe_stats
    ds=SITES[city]
    with np.load(SOURCE/f'{ds}.npz') as z:
        x=z['train_windows'].astype('float32');ids=z['train_ids'];t=z['train_summary'].astype('float32');y=z['train_y']
        validation=z['val_ids']
    assert original_dates(validation).max()+pd.Timedelta(days=2)<=PERIOD['cal'][0]
    center,scale=safe_stats(x.reshape(-1,5))
    take=np.rint(np.linspace(0,len(ids)-1,720)).astype(int)
    assert len(np.unique(take))==720 and original_dates(ids[take]).max()<PERIOD['cal'][0]
    with np.load(ARCHIVE/f'{ds}_vectors.npz') as z:
        np.testing.assert_array_equal(z['train_ids'],ids)
        vectors=z['train_vectors']
    return (x-center)/scale,t,ids,y,center,scale,take,vectors


def candidates(out,part,days,raw):
    dest=out/part
    for city in SITES:
        bx,bt,ids,y,center,scale,take,_=bank(city)
        x=(raw[city]-center)/scale;keys=[sid(city,d) for d in days]
        a,b=choose(bx[take],x,keys)
        text=bt[take[np.column_stack([a,b])]]
        ps=[]
        for s in SEEDS:
            net,_=archived_net(SITES[city],s,5);net=net.cuda()
            ps.append(forward_views(net,torch.tensor(x,device='cuda'),torch.tensor(text,device='cuda')))
        np.savez_compressed(dest/(city+'_vertices.npz'),ids=keys,p=np.stack(ps),local=ids[take[a]],random=ids[take[b]])


def real_scores(dest,requested,rows,physical):
    """Request only the specified summaries, encode them and reconstruct original five-case prompts."""
    replies=collect_summaries(dest,{i:rows[i] for i in requested})
    if not replies:return {},{}
    ids=sorted(replies)
    vec=embeddings(dest,ids,[replies[s]['summary'] for s in ids],SOURCE,list(SITES.values()),physical)
    p={};prompts={}
    for city,ds in SITES.items():
        ix=[j for j,i in enumerate(ids) if i.startswith(city+'/')]
        if not ix:continue
        chosen=[ids[j] for j in ix];bx,bt,train_ids,y,center,scale,_,bank_v=bank(city)
        x=torch.tensor((np.stack([rows[i] for i in chosen])-center)/scale,device='cuda')
        t=torch.tensor(vec[ix],device='cuda');pr=[];v=[]
        for s in SEEDS:
            net,_=archived_net(ds,s,5);net=net.cuda()
            with torch.inference_mode():
                logits,en=net(x,{},dict(summary_text_embedding=t),return_embedding=True)
                pr.append(logits.softmax(1).cpu().numpy());v.append(unit(en.cpu().numpy()))
                _,anchors=net(torch.tensor(bx[:3],device='cuda'),{},dict(summary_text_embedding=torch.tensor(bt[:3],device='cuda')),return_embedding=True)
                j=SEEDS.index(s);np.testing.assert_allclose(unit(anchors.cpu().numpy())/np.sqrt(3),bank_v[:3,j*64:(j+1)*64],atol=2e-5)
        acts=np.concatenate(v,1)/np.sqrt(3);ps=np.stack(pr,axis=1)
        detail=read(SOURCE/f'{ds}_inputs.json');train_codes=[int(s.rsplit('_',1)[1]) for s in train_ids]
        old={int(r['sample_id'].rsplit('_',1)[1]):r['summary'] for r in detail['rows'] if r['split']=='train'}
        codes=[pd.Timestamp(i.split('/')[1]).toordinal() for i in chosen]
        CITY_NAMES[city]=city
        bundle=DatasetBundle(ds,'weather',city,[*train_codes,*codes],[],{**old,**dict(zip(codes,[replies[i]['summary'] for i in chosen]))},
                             np.empty((0,0)),np.arange(len(y)),np.array([],int),np.array([],int),tuple(detail['class_names']),24)
        for j,i in enumerate(chosen):
            ref=np.argsort(-(bank_v@acts[j]),kind='stable')[:5]
            demos=[dict(rank=k+1,sample_index=train_codes[u],label_id=int(y[u])) for k,u in enumerate(ref)]
            msg=[dict(role='system',content=system_prompt(bundle)),dict(role='user',content=build_user_prompt(bundle,len(y)+j,demos))]
            p[i]=ps[j]
            prompts[i]=dict(arm='reader',subset=dest.parent.name,dataset=city,sample_id=i,position=codes[j],refs=train_ids[ref].tolist(),
                           class_names=list(bundle.class_names),prompt_hash=hash_obj(msg),messages=msg)
    np.savez_compressed(dest/'actual_scores.npz',ids=ids,p=np.stack([p[i] for i in ids]))
    return p,prompts


def readers(dest,keys,jobs):
    if not keys:
        frozen(dest/'reader_jobs.json',[])
        (dest/'ordinary_responses.jsonl').touch(exist_ok=True)
        return {}
    ordered=[jobs[i] for i in sorted(keys)]
    frozen(dest/'reader_jobs.json',[{k:v for k,v in j.items() if k!='messages'} for j in ordered])
    execute(dest,'ordinary',ordered,client(MODEL,0,600),4)
    return {r['sample_id']:r for r in jsonl(dest/'ordinary_responses.jsonl')}


def full_rows(days,x):
    return {sid(c,d):v for c in SITES for d,v in zip(days,x[c])}


def splits(p):
    return dict(zip(SEED_NAMES,[p.mean(0),*p]))


def make_hulls(p):
    return {'local':ScoreRange(p[:K]),'random':ScoreRange(p[K:]),'nearest':ScoreRange(p[:1])}


def calibrate(out,physical):
    setup(out);dest=out/'cal';days,x=input_windows(out,'cal');rows=full_rows(days,x)
    candidates(out,'cal',days,x)
    p,jobs=real_scores(dest/'baseline',set(rows),rows,physical)
    response=readers(dest/'baseline',set(rows),jobs)
    labels=observe(days,'cal');rule={}
    for city in SITES:
        with np.load(dest/(city+'_vertices.npz')) as z:
            pred=z['p'];ids=z['ids']
        good=[i for i,d in enumerate(days) if d in labels.index]
        act=np.stack([p[i] for i in ids],axis=1)
        y=labels[city].to_numpy();r=np.array([response[ids[j]]['prediction'] for j in good])
        assert len(y)==len(good)
        a=act.mean(0)[good].argmax(1);tests={k:skill(y,v,2,2026) for k,v in [('A0',a),('reader',r)]}
        eligible=all(s['kappa']>0 and s['kappa_permutation_p']<.05 for s in tests.values())
        radius={}
        for seed,z0 in splits(act).items():
            all_z=scores(splits(pred)[seed]);actual=scores(z0)
            err={m:[] for m in ('local','random','nearest')}
            for i in good:
                for m,h in make_hulls(all_z[i]).items():err[m].append(h.nearest(actual[i])[1])
            radius[seed]={m:radius_from(v) for m,v in err.items()}
        block=max(block_length(y!=v,(labels.index-labels.index[0]).days.to_numpy()) for v in (r,a))
        rule[city]=dict(checks=tests,eligible=eligible,classes=2,block=int(block),radii=radius,n_cal=len(y))
    frozen(out/'calibration_lock.json',dict(protocol=sha(out/'protocol.json'),rules=rule,ordinary=sha(dest/'baseline/ordinary_responses.jsonl'),
           summaries=sha(dest/'baseline/summaries.jsonl'),observed_days=len(labels)))
    print({c:(r['eligible'],r['checks']['A0']['kappa'],r['checks']['reader']['kappa']) for c,r in rule.items()})


def evaluation(out,physical):
    setup(out);lock=read(out/'calibration_lock.json');rule=lock['rules']
    if not any(r['eligible'] for r in rule.values()):raise RuntimeError('No qualified target city on calibration')
    dest=out/'eval';days,x=input_windows(out,'eval');rows=full_rows(days,x)
    candidates(out,'eval',days,x)
    h={};decision={};need=[]
    for city in SITES:
        with np.load(dest/(city+'_vertices.npz')) as z:
            v=scores(z['p'].mean(0));ids=z['ids']
        for i,values in zip(ids,v):
            h[i]=ScoreRange(values[:K])
            cls=h[i].certified(rule[city]['radii']['ensemble']['local'],.05) if rule[city]['eligible'] else None
            if cls is None:need.append(i)
            else:decision[i]=cls
    frozen(dest/'before_summary.json',dict(skip=decision.copy(),acquire=sorted(need),cal_lock=sha(out/'calibration_lock.json')))
    p,jobs=real_scores(dest/'live',set(need),rows,physical);ask=[];actual={}
    for i in need:
        city=i.split('/')[0];z=scores(p[i].mean(0))
        proj=h[i].restrict(z,rule[city]['radii']['ensemble']['local']) if rule[city]['eligible'] else z
        actual[i]=proj
        opts=[final_class(proj,.05,k) for k in (0,1)]
        if opts[0]==opts[1]:decision[i]=opts[0]
        else:ask.append(i)
    frozen(dest/'before_reader.json',dict(skip=decision.copy(),acquire=sorted(ask)))
    r=readers(dest/'live',ask,jobs)
    for i in ask:decision[i]=final_class(actual[i],.05,r[i]['prediction'])
    assert set(decision)==set(rows)
    frozen(dest/'live_predictions.json',dict(predictions=decision,summaries=len(need),readers=len(ask),
                summary_ids=sorted(need),reader_ids=sorted(ask),reader_receipts=sha(dest/'live/ordinary_responses.jsonl')))
    missing=set(rows)-set(need)
    more,extra_jobs=real_scores(dest/'audit',missing,rows,physical)
    p.update(more);jobs.update(extra_jobs)
    other=readers(dest/'audit',set(rows)-set(ask),jobs)
    assert not r.keys()&other.keys();r.update(other)
    sum_rows={row['id']:row for tag in ('live','audit') for row in jsonl(dest/tag/'summaries.jsonl')}
    for city in SITES:
        ids=[sid(city,d) for d in days]
        np.savez_compressed(dest/(city+'_eager.npz'),ids=ids,day=days.to_numpy(dtype='datetime64[D]').astype(int),
            actual=np.stack([p[i] for i in ids],axis=1),reader=[r[i]['prediction'] for i in ids],
            st=[sum_rows[i]['usage']['total_tokens'] for i in ids],rt=[r[i]['usage']['total_tokens'] for i in ids])
    frozen(out/'eager_lock.json',dict(live=sha(dest/'live_predictions.json'),scores={c:sha(dest/(c+'_eager.npz')) for c in SITES},
                vertices={c:sha(dest/(c+'_vertices.npz')) for c in SITES},cal=sha(out/'calibration_lock.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--stage',choices=['cal','eval'],required=True);parser.add_argument('--physical-gpu',type=int,choices=range(4),default=0)
    a=parser.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL_TO_LOGICAL[a.physical_gpu]);os.environ['TOKENIZERS_PARALLELISM']='false'
    torch.set_num_threads(1);start=time.monotonic()
    with threadpool_limits(limits=1):
        (calibrate if a.stage=='cal' else evaluation)(a.out,a.physical_gpu)
    write(a.out/(a.stage+'_wall.json'),dict(seconds=time.monotonic()-start,physical=a.physical_gpu,logical=PHYSICAL_TO_LOGICAL[a.physical_gpu]))
