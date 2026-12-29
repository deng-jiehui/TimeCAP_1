"""Rebuild released-summary encoders on train + the permitted early validation prefix."""
from types import SimpleNamespace as NS
import argparse
import os
from paper_common import (TASKS, GT, DEFAULT, Path, monotonic, MT, TP, np, sha,
    read, write, seed_all, PHYSICAL, aligned, raw, summaries, history, stamp, bundle, HERE,
    ROOT, table, vote)

RAW = MT+'_native'
JOBS = (*TASKS, RAW)


def prefix(name):
    native = name == RAW
    t = MT if native else name
    with history(t, True) as v:
        if native:
            # Raw MT is a diagnostic only. Do not use the unavailable select suffix.
            w = raw(t)
            dates = v['dates'][len(v['tr']):]
            ix = {w['dates'][i]:i for i in w['val']}
            assert max(w['dates'][w['tr']]) < min(dates)
            take = np.r_[w['tr'], [ix[i] for i in dates]]
            x, keys, days = [w[k][take] for k in ('x','ids','dates')]
            train_y = w['train_y']
            released, match = keys, np.ones(len(keys),bool)
        else:
            x, keys, days, train_y = [v[k] for k in ('x','ids','dates','train_y')]
            released, match = aligned(t, keys, days, x)
        docs = summaries(t, released, match)
        m = len(train_y)
        assert len(x)==m+len(v['valid_y'])
        return dict(x=x, ids=keys, texts=docs, dates=days, train_y=train_y, val_y=v['valid_y'],
                    tr=np.arange(m), val=np.arange(m,len(x)), test=np.empty(0,dtype=int),
                    released=released, matched=match)


def config(t,x):
    h = 16 if t.startswith('weather') else 8 if t == TP else 4
    return NS(d_model=64, n_heads=h, e_layers=1, d_ff=128, dropout=.2, activation='gelu', factor=1,
              output_attention=False, task_name='classification', pred_len=0, lm_model='bert',
              seq_len=x.shape[1], enc_in=x.shape[2], num_class=3 if t.startswith('finance') else 2)


def main(a):
    import torch
    import paper_bert as pb
    from transformers import AutoTokenizer
    start = monotonic()
    assert read(a.out/'preflight.json')['test_labels_read'] is False
    assert pb.gd.GPU == PHYSICAL == {0:2,1:3,2:0,3:1}
    os.environ['RAYON_NUM_THREADS']='1'
    device=pb.gb.device(a.physical)
    seed_all()
    torch.manual_seed(2026)
    print('GPU physical',a.physical,'logical',PHYSICAL[a.physical],torch.cuda.get_device_name(0),flush=True)
    tok=AutoTokenizer.from_pretrained(pb.BERT,local_files_only=True)
    assert tok.padding_side=='right'
    base=a.out/'released'
    base.mkdir(exist_ok=True)
    models=base/'models'
    src=[Path(__file__),HERE/'paper_common.py',HERE.parent/'paper_bert.py',
         HERE.parent/'ground_baseline.py',ROOT/'encoder/model.py',
         *[p for p in pb.BERT.iterdir() if p.suffix in ('.safetensors','.json','.txt')]]
    params=dict(seeds=a.seeds, epochs=a.epochs, batch=a.batch, lr=a.lr, clip=a.clip,
                patience=a.patience, dynamic_padding=a.dynamic_padding,source={str(p):sha(p) for p in src})
    plan=base/'parameters.json'
    if not plan.exists():
        write(plan,params)
    assert read(plan)==params
    rows=[]
    for name in a.tasks:
        tick=monotonic()
        inp=base/'early'/(name+'.npz')
        d0=prefix(name)
        if inp.exists():
            with np.load(inp) as x:
                for k,v in d0.items():
                    np.testing.assert_array_equal(x[k],v)
        else:
            bundle(inp,**d0)
        d,_=pb.prepare(inp,tok,device)
        print(name,'N training / early stop',len(d.tr),len(d.val),'matched',
              d0['matched'].sum(),'max tokens',d.length.max(),flush=True)
        assert not len(d.test)
        cfg=config(name,d.x)
        label=f'bert_d64_h{cfg.n_heads}_lr-{a.lr:g}_bs-{a.batch}_ep{a.epochs}_pat{a.patience}'
        dest=models/name/label
        dest.mkdir(exist_ok=True,parents=True)
        vals=[]
        for seed in a.seeds:
            target=dest/f'seed-{seed}.pt'
            meta=target.with_suffix('.json')
            val=target.with_suffix('.npz')
            if not meta.exists():
                assert not target.exists() and not val.exists(), 'partial checkpoint'
                logits,refs,rec=pb.fit(name,d,cfg,a,device,seed,target)
                rec.update(config=vars(cfg),inputs=sha(inp),plan=sha(plan),utc=stamp(),
                    physical=a.physical,logical=PHYSICAL[a.physical],
                    valid_output=bundle(val,logits=logits,refs=refs))
                write(meta,rec)
            rec=read(meta)
            assert rec['sha256']==sha(target) and rec['inputs']==sha(inp) and rec['plan']==sha(plan)
            assert rec['valid_output']==sha(val) and rec['config']==vars(cfg)
            vals.append(np.load(val)['logits'].argmax(-1))
        diag=pb.gd.skill(d.val_y,vote(np.stack(vals),cfg.num_class),cfg.num_class,2026,10000)
        rows.append(dict(task=name,**diag,n_train=len(d.tr),matched=int(d0['matched'].sum()),
            diagnostic='encoder only; no GPT-4 validation votes in release',seconds=monotonic()-tick))
        print(name,'encoder diagnostics',diag,flush=True)
    if list(a.tasks)==list(JOBS):
        table(base/'diagnostics.csv',rows)
        write(base/'trained.json',dict(utc=stamp(),params=sha(plan),tasks=rows,seconds=monotonic()-start,
            models={str(p.relative_to(base)):sha(p) for p in sorted(models.rglob('*.json'))},
            author_targets_scored=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--physical',type=int,choices=PHYSICAL,default=1)
    p.add_argument('--seeds',type=int,nargs='+',default=list(GT))
    p.add_argument('--tasks',nargs='+',choices=JOBS,default=list(JOBS))
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--lr',type=float,default=.0001)
    p.add_argument('--clip',type=float,default=4.)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--dynamic-padding',action=argparse.BooleanOptionalAction,default=True)
    main(p.parse_args())
