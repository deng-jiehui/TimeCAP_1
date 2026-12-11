"""Check deployable predictions against the blind lock and recompute report metrics from its export."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score

from ablation_stats import DATASETS,read,sha,write
from issued_analog_data import STATIONS
from timecap_agent_station_data import OUT,TASKS,PHASE
from timecap_agent_station_fusion import TARGET
from timecap_station_agent import station_decision


def audit(out):
    evaluation=out/'evaluation'
    sample=pd.read_csv(evaluation/'predictions.csv');metric=pd.read_csv(evaluation/'metrics.csv')
    paired=read(evaluation/'paired.json')
    assert not sample.duplicated(['task','id']).any()
    assert list(pd.date_range(*PHASE['train']))[-1]+pd.Timedelta(days=2)<pd.Timestamp(PHASE['cal'][0])
    assert pd.Timestamp(PHASE['cal'][1])+pd.Timedelta(days=2)<pd.Timestamp(PHASE['test'][0])
    records={}
    for t in DATASETS:
        path=out/'blind'/(t+'.npz');assert sha(path)==read(out/'blind/lock.json')['tasks'][t]
        with np.load(path) as z:
            fallback=z['v1'][-1];dates=pd.DatetimeIndex(z['days'])
            result=station_decision(t,dates,STATIONS.get(t),TARGET if t in TASKS else None,
                                    lambda ix:fallback[ix],out,out)
            np.testing.assert_array_equal(result['prediction'],z['agent'][-1])
            if t in TASKS:
                ok=result['used_station_head']
                assert (result['issue'][ok]<dates.to_numpy()[ok]).all()
            # The original city-description endpoint must preserve released v1.
            old=station_decision(t,dates,None,None,lambda ix:fallback[ix],out,out)
            np.testing.assert_array_equal(old['prediction'],fallback)
            records[t]=dict(blind_rows=len(dates),station_head=int(result['used_station_head'].sum()),
                            deployment_matches=int((result['prediction']==z['agent'][-1]).sum()))
        rows=sample[sample.task==t];n=3 if t.startswith('finance') else 2
        for arm in metric.arm.unique():
            m=metric[(metric.task==t)&(metric.arm==arm)&(metric.seed=='ensemble')].iloc[0]
            values=[f1_score(rows.truth,rows[arm],labels=range(n),average='macro',zero_division=0),
                    cohen_kappa_score(rows.truth,rows[arm]),balanced_accuracy_score(rows.truth,rows[arm])]
            np.testing.assert_allclose(values,[m.macro_f1,m.kappa,m.balanced_accuracy],atol=1e-12)
        corrected=int(((rows.agent==rows.truth)&(rows.v1!=rows.truth)).sum())
        harmful=int(((rows.agent!=rows.truth)&(rows.v1==rows.truth)).sum())
        delta=paired['tasks'][t]['v1']
        assert (corrected,harmful)==(delta['corrected'],delta['harmful'])
        records[t].update(scored=len(rows),corrected=corrected,harmful=harmful)
    from issued_final_inputs import OUT as official
    from all_sources_data import calendar
    legacy={}
    for t in DATASETS:
        path=official/(t+'_final.npz')
        assert sha(path)==read(official/'predictions_lock.json')['tasks'][t]['predictions']
        with np.load(path) as z:
            base=z['joint'][-1]
            frame=calendar(t,z['ids'])
            actual=station_decision(t,pd.DatetimeIndex(frame.origin),None,None,lambda ix:base[ix],out,out)
            np.testing.assert_array_equal(base,actual['prediction'])
            assert not actual['used_station_head'].any()
            legacy[t]=len(base)
    result=dict(original_archived_decision_replay=legacy,deploy_source=sha(Path(__file__).with_name('timecap_station_agent.py')),fit=sha(out/'fit_lock.json'),
                predictions=sha(out/'blind/lock.json'),scored_export=sha(evaluation/'predictions.csv'),tasks=records)
    write(out/'deployment_audit.json',result);print(result['tasks'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--out',type=Path,default=OUT);audit(cli.parse_args().out)
