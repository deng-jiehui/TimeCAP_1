"""Resume the local nonlinear-reader precheck, explicitly marking undefined class metrics."""
import value_incontext as core
from value_incontext import (TASKS,SEEDS,STAGES,Path,ArgumentParser,read,publish,sha,np,
             training,rows,summary,stamp,spec,run)
from unittest.mock import patch


def finite(z,t,q):
    record=summary(z,t,q)
    for key in ('kappa','balanced_accuracy','macro_f1','auroc'):
        if not np.isfinite(record[key]):
            record[key]=None
            record['eligible']=False
            record['role']='negative control'
    return record


def recover(expected):
    """Only an explicitly audited artifact, committed by the writer before serializing the metric, can resume."""
    stage='fit'
    cfg=spec(stage)
    folder=stamp(stage).parent
    for t in TASKS:
        q=folder/(t+'.npz')
        log=q.with_suffix('.json')
        if not q.exists() or log.exists() or sha(q)!=expected:continue
        z,ids=rows(t,stage)
        with np.load(q,allow_pickle=False) as r:
            np.testing.assert_array_equal(r['ids'],z['ids'])
            p=r['p']
        assert np.isfinite(p).all() and p.shape==z['p'].shape and p.min()>=0.
        np.testing.assert_allclose(p.sum(-1),1.)
        s=finite(z,t,p)
        assert s['auroc']is None and len(set(training(t)[z['ix']]))<p.shape[-1]
        devices=[]
        for other in TASKS:
            f=folder/(other+'.json')
            if f.is_file()and read(f)['spec']==cfg:devices.append(read(f)['device'])
        assert devices and all(x==devices[0]for x in devices)
        publish(log,dict(spec=cfg,sha=expected,n=len(ids),device=devices[0],screen=s,
              recovered=sha(Path(__file__)),reason='saved probabilities, undefined one-class AUROC'))
        print(t,'recovered',len(z['ix']),'forecasts, AUROC undefined')
        return
    raise RuntimeError('No matched unsealed and verified artifact')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    p.add_argument('--physical',type=int,choices=(0,1),required=True)
    p.add_argument('--recover')
    a=p.parse_args()
    if a.recover:recover(a.recover)
    with patch.object(core,'summary',finite):run(a.physical,a.stages)
