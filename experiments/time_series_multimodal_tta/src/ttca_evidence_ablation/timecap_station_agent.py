"""Optional station-target adapter for the TimeCAP agent; general tasks use its ordinary entry point."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ablation_stats import DATASETS,read,sha
from timecap_agent_station_data import OUT,TASKS,forecasts,subranges
from timecap_agent_station_fusion import TARGET,classify,probabilities
from timecap_context_v1 import checked_batch
from timecap_evidence_agent import Sources,predict_with_agent


def station_decision(task, dates, station, target, previous, archive, release=OUT, offline=False):
    """Resolve a single ensemble prediction on every date. The fallback accepts row indices."""
    dates=pd.DatetimeIndex(dates)
    if dates.hasnans or dates.has_duplicates:
        raise ValueError('Expected unique prediction dates')
    idx=np.arange(len(dates))
    inactive=dict(used_station_head=np.zeros(len(idx),bool),issue=np.full(len(idx),np.datetime64('NaT'),dtype='datetime64[ns]'))
    if not len(idx):
        return dict(prediction=np.empty(0,int),**inactive,reason='empty batch')
    if task not in TASKS or target!=TARGET:
        return dict(prediction=previous(idx),**inactive,reason='original task contract')
    path=Path(release)/'models'/(task+'.json')
    lock=read(Path(release)/'fit_lock.json')
    if sha(path)!=lock['models'][task]:
        raise ValueError('Station policy digest mismatch')
    policy=read(path)
    if station is None:station=policy['station']
    if station!=policy['station'] or policy['chosen']=='v1':
        return dict(prediction=previous(idx),**inactive,reason='original head selected')
    if dates.tz is not None:dates=dates.tz_convert('UTC').tz_localize(None)
    if not dates.equals(dates.normalize()):raise ValueError('Expected station target at 00:00 UTC')
    root=Path(archive);(root/'sources').mkdir(exist_ok=True,parents=True)
    if offline:
        spans=subranges(dates.min()-pd.Timedelta(days=1),dates.max()-pd.Timedelta(days=1))
        if any(not (root/'sources'/f'{task}_mos_{a.date()}_{b.date()}.json').is_file() for a,b in spans):
            return dict(prediction=previous(idx),**inactive,reason='no matching offline forecast snapshot')
    try:
        g,extended=forecasts(root,task,dates)
    except (requests.RequestException,ValueError,KeyError,OSError,AssertionError) as exc:
        return dict(prediction=previous(idx),**inactive,reason='source unavailable: '+str(exc))
    prob=probabilities(policy,policy['chosen'],g,extended,dates)
    valid=np.isfinite(prob).all(0)
    # Production needs the ensemble only. Identical fallback rows fill the seed
    # slots used by the station evaluation helper; its ensemble is returned.
    pred=classify(policy,task,station,target,g,extended,dates,lambda i:np.tile(previous(i),(4,1)))[-1]
    return dict(prediction=pred,used_station_head=valid,issue=np.where(valid,(dates-pd.Timedelta(hours=12)).to_numpy(),np.datetime64('NaT')),
                reason=policy['chosen'])


def predict(task,bank,query,reader,sources,station=None,target=None,release=OUT):
    origin=checked_batch(query,task)
    def previous(ix):
        q={k:(v if k=='task' else np.asarray(v)[ix]) for k,v in query.items()}
        return predict_with_agent(task,bank,q,lambda j:reader(ix[j]),sources)['prediction']
    result=station_decision(task,origin,station,target,previous,sources.directory,release,sources.offline)
    return dict(ids=query['ids'],**result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=DATASETS,required=True)
    for name in ('bank','queries','snapshots','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--release',type=Path,default=OUT);p.add_argument('--station')
    p.add_argument('--station-rain',action='store_true',help='Predict the station METAR intensity endpoint')
    a=p.parse_args()
    with np.load(a.bank) as bank,np.load(a.queries) as query:
        r=predict(a.task,bank,query,lambda i:query['reader_votes'][i],Sources(a.snapshots,a.offline),a.station,TARGET if a.station_rain else None,a.release)
    with a.out.open('xb') as f:np.savez_compressed(f,**r)
