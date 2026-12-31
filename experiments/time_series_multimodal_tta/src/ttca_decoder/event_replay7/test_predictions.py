"""Exercise the paired forecast, calibration scoring shapes and timing without target labels."""
from replay_predict import (data, TASKS, PARTS, np, SEEDS, ARMS, ALT, INIT, BASE, MAIN, SHUFFLE,
    decision, effects, recipe, HISTORY, weights, GRID, combine, stats)
from replay_feedback import utility
from replay_lora import assign
from replay_retrieve import AUTOMATIC, TARGET
from replay_data import SEED
from unittest.mock import patch
import replay_predict as rp
import os


def artificial(t):
    d=data(t,'replay')
    n=len(d['ids'])
    k=d['p'].shape[-1]
    values={'A':np.eye(k+1)[0],'B':np.eye(k+1)[1],'C':np.eye(k+1)[k]}
    rows=[]
    for i,key in enumerate(d['ids']):
        tags=[INIT,ALT,AUTOMATIC,TARGET]
        h={tag:{'status':'search','article':'X','published':int(d['times'][i])-1,'body':'hash'} for tag in tags}
        keys={tag:{'body':v,'title':'C'} for tag,v in zip(tags,'ABAC')}
        if i%7==0:
            h[ALT]={'status':'stop','article':''}
            keys[ALT]={}
        route={'choices':{MAIN:[INIT,ALT,ALT],SHUFFLE:[ALT,INIT,ALT],'other':[ALT,INIT,INIT]}}
        rows.append((route,dict(cut=int(d['times'][i]),hits=h),dict(keys=keys)))
    with patch.object(rp,'values',return_value=({t:rows},values)):
        base,diff,extras=effects(t,'replay',ARMS)
    assert not diff[0].any()
    np.testing.assert_array_equal(extras['article'][ARMS.index(MAIN)]!='',
                                  extras['article'][ARMS.index('auto_equal')]!='')
    assert not diff[ARMS.index('agent_title')].any()
    alpha=dict(shared=.25,**dict.fromkeys(HISTORY,.125))
    p=combine(base,diff,weights(alpha))
    pred=decision(d,p)
    np.testing.assert_array_equal(pred[0],d['pred'])
    np.testing.assert_array_equal(p[ARMS.index(MAIN)],p[ARMS.index('agent_fixed')])
    y=np.arange(n)%k
    vals=stats(y,pred.reshape(-1,n),p.reshape(-1,n,k)).reshape(len(ARMS),len(SEEDS),-1)
    assert np.isfinite(vals).all() and vals.shape[-1]==5
    assert utility(base[:,0],0,values['A'])>=0
    assert utility(base[:,0],0,values['C'])==0
    print(t,len(y),'synthetic response and matched decisions OK',flush=True)


def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert assign(dict(inputs=[],status=['stop','search']),1)==INIT
    assert assign(dict(inputs=[],status=['invalid','search']),1)==ALT
    assert assign(dict(inputs=['x','y']),-1)==ALT
    for t in TASKS:
        artificial(t)


if __name__=='__main__':
    check()
