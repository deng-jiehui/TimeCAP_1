"""Pair released author text and *the one released action* with each encoder history."""
from argparse import ArgumentParser
from types import SimpleNamespace as NS
from contextlib import nullcontext
import os
import hashlib
from paper_common import (H, TASKS, SEEDS, MT, GT, DEFAULT, PHYSICAL, BASE, Path, ROOT,
    history, aligned, raw, summaries, fpath, sha, stamp, write, read, seed_all,
    np, monotonic, bundle, digest, table, SIZES)
from paper_train import RAW, JOBS, config
from paper_inputs import base, load

TOKENS={'weather':('not rain','rain'), 'finance':('decrease','neutral','increase'),
        'healthcare':('not exceed','exceed')}
EMBED=H.parents[1]/'models/Qwen3-Embedding-0.6B'
TRACKS=('appendix','code','local')
PREFIX=('appendix','code')


def directory(out,kind):
    return (out/'appendix' if kind=='appendix' else out)/'released'


def parse(t,uid):
    s=fpath(t,uid,True).read_text(encoding='utf-8').strip()
    line=s.splitlines()[0].strip().lower()
    choices=TOKENS[t.split('_')[0]]
    options=[i for i,v in enumerate(choices) if line.startswith(v)]
    if len(options)!=1:
        raise ValueError((uid,line))
    return options[0],hashlib.sha256(s.encode()).hexdigest()


def material(out):
    root=out/'public'
    root.mkdir(exist_ok=True)
    rows=[]
    for name in JOBS:
        tick=monotonic()
        d=base(name)
        t=d.ds
        w=raw(t)
        released,matched=aligned(t,d.ids,d.dates,d.x)
        target=released[d.c:]
        assert len(target)==len(set(target))==SIZES[t]
        assert set(target)==set(w['ids'][w['test']])
        idx={uid:i for i,uid in enumerate(w['ids'])}
        pos=np.array([idx[uid] for uid in target])
        leak=np.array([bool(np.any(w['dates'][i-20:i]>=w['dates'][i])) for i in pos])
        if t==MT:
            assert leak.sum()==26
            assert matched[d.c:].sum()==(75 if d.native else 19)
        else:
            assert not leak.any() and matched.all()
        if not d.native:
            assert not (leak & matched[d.c:]).any()
        docs=summaries(t,released,matched)
        actions,hashes=zip(*(parse(t,u) if ok else (-1,'') for u,ok in zip(target,matched[d.c:])))
        assert np.array_equal(np.array(actions)>=0,matched[d.c:])
        # No validation target contributes a public prediction.
        surplus=[u for u in w['ids'][w['val']] if fpath(t,u,True).is_file()]
        assert surplus==([t+'_990'] if d.group=='finance' else [])
        record=dict(ids=d.ids,dates=d.dates,docs=docs,released=released,matched=matched,vote=np.array(actions),
                    public_hash=np.array(hashes),leak=leak)
        p=root/(name+'.npz')
        if p.exists():
            with np.load(p) as z:
                for k,v in record.items():
                    np.testing.assert_array_equal(z[k],v)
        else:
            bundle(p,**record)
        rows.append(dict(task=name,n_train=d.m,n_test=len(target),available_train=matched[:d.m].sum(),
                         available_test=matched[d.c:].sum(),surplus=surplus,future_in_raw=leak.sum(),
                         included_future=int((matched[d.c:]&leak).sum()),input_sha256=sha(p),
                         seconds=monotonic()-tick))
        print(name,len(target),'matched',matched[d.c:].sum(),'native lookahead',leak.sum(),flush=True)
    table(root/'alignment.csv',rows)
    write(root/'alignment.json',dict(time=stamp(),rows=rows,replayed_api=False,
          declared=dict(model='gpt-4-1106-preview',temperature=.7,top_p=1,max_tokens=2048,k=5,
          seed='API seed unavailable. Fixed released file per target.'),
          note='No author validation series available. Two index-990 votes are excluded.'))


def contents(out,t):
    p=out/'public'/(t+'.npz')
    rec=read(p.parent/'alignment.json')
    assert rec['rows'][JOBS.index(t)]['input_sha256']==sha(p)
    with np.load(p) as z:
        return NS(**{k:z[k] for k in z.files})


def gpu(physical):
    assert PHYSICAL=={0:2,1:3,2:0,3:1}
    os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL[physical])
    import torch
    from ground_baseline import device
    dev=device(physical)
    torch.manual_seed(2026)
    print('GPU',physical,'logical',PHYSICAL[physical],torch.cuda.get_device_name(0),flush=True)
    return dev


def embed_all(out,physical,batch):
    device=gpu(physical)
    from origin7_embed import embed
    import transformers as tf
    import torch
    tok=tf.AutoTokenizer.from_pretrained(EMBED,local_files_only=True,padding_side='left')
    model=tf.AutoModel.from_pretrained(EMBED,local_files_only=True,dtype=torch.bfloat16,
                          attn_implementation='sdpa').to(device).eval()
    root=out/'vectors'
    root.mkdir(exist_ok=True)
    meta=dict(weights={p.name:sha(p) for p in EMBED.glob('*.safetensors')},seed=2026,
              model=EMBED.name,logical=PHYSICAL[physical],physical=physical,precision='bf16',batch=batch)
    assert meta['weights']
    for t in JOBS:
        start=monotonic()
        f=root/(t+'.npz')
        path=out/'public'/f.name
        if f.exists():
            s=read(f.with_suffix('.json'))
            assert s['source']==sha(path) and s['output']==sha(f) and s['parameters']==meta
            continue
        d=contents(out,t)
        words,stats=embed(d.docs.tolist(),model,tok,batch,device)
        assert words.shape==(len(d.docs),1024)
        np.testing.assert_allclose(np.linalg.norm(words,axis=1),1.,atol=2.e-6)
        h=bundle(f,vector=words,ids=d.ids,dates=d.dates)
        write(f.with_suffix('.json'),dict(time=stamp(),parameters=meta,stats=stats,output=h,
               source=sha(path),seconds=monotonic()-start))
        print('Qwen3',t,stats['longest'],flush=True)


def prepared(task,out,public):
    d=load(task,out,False)
    if public:
        c=contents(out,task)
        d.texts=c.docs
        d.match=c.matched
        d.vote=c.vote
        f=out/'vectors'/(task+'.npz')
        s=read(f.with_suffix('.json'))
        assert s['source']==sha(out/'public'/f.name) and s['output']==sha(f)
        with np.load(f) as z:
            np.testing.assert_array_equal(z['ids'],d.ids)
            np.testing.assert_array_equal(z['dates'],d.dates)
            d.words=z['vector'].astype(float)
    else:
        assert not d.native
    return d


def predict(out,physical,track):
    import paper_bert as pb
    import torch
    from appendix_bert import use_uncased, MODEL
    from transformers import AutoTokenizer
    device=gpu(physical)
    root=directory(out,track)
    trained=read(root/'trained.json')
    assert sha(root/'parameters.json')==trained['params']
    params=read(root/'parameters.json')
    assert tuple(params['seeds'])==GT
    args=NS(batch=params['batch'],dynamic_padding=params['dynamic_padding'])
    assert all(sha(Path(p))==h for p,h in params['source'].items())
    tokenizer=AutoTokenizer.from_pretrained(MODEL if track=='appendix' else pb.BERT,local_files_only=True)
    assert tokenizer.padding_side=='right'
    assert tokenizer.vocab_size==(30522 if track=='appendix' else 28996)
    receipt={}
    for name in JOBS:
        tick=monotonic()
        c=contents(out,name)
        d=base(name)
        np.testing.assert_array_equal(c.dates,d.dates)
        np.testing.assert_array_equal(c.ids,d.ids)
        f=root/'blind'/(name+'.npz')
        p=f.with_suffix('.json')
        if p.exists():
            assert read(p)['sha256']==sha(f)
            receipt[name]=sha(p)
            continue
        query=np.arange(d.c,d.n)
        with np.load(root/'early'/f.name) as z:
            lookup={uid:j for j,uid in enumerate(d.ids)}
            ix=np.array([lookup[uid] for uid in z['ids']])
            np.testing.assert_array_equal(d.x[ix],z['x'])
            np.testing.assert_array_equal(c.docs[ix],z['texts'])
            stop=ix[z['val']]
        assert set(stop).isdisjoint(query) and max(d.dates[stop])<d.dates[d.c]
        tok=tokenizer(c.docs.tolist(),padding=True,truncation=False,return_tensors='pt')
        d.length=tok.attention_mask.sum(1).numpy()
        assert d.length.max()<=512
        d.tokens={k:tok[k].to(device) for k in ('input_ids','attention_mask')}
        d.x=torch.as_tensor(d.x,dtype=torch.float32,device=device)
        cfg=config(name,d.x)
        logits,checks=[],[]
        for seed in GT:
            paths=[root/k for k in trained['models'] if k.startswith('models/'+name+'/') and k.endswith(f'seed-{seed}.json')]
            meta,=paths
            assert trained['models'][str(meta.relative_to(root))]==sha(meta)
            rec=read(meta)
            state=Path(rec['checkpoint'])
            assert state.resolve()==meta.with_suffix('.pt').resolve() and sha(state)==rec['sha256']
            assert rec['config']==vars(cfg) and rec['seed']==seed
            assert rec['valid_output']==sha(meta.with_suffix('.npz'))
            torch.manual_seed(seed)
            with (use_uncased() if track=='appendix' else nullcontext()):
                model=pb.gb.Model(cfg,device,patch_len=16,stride=8).float().to(device)
            model.load_state_dict(torch.load(state,weights_only=True,map_location='cpu'),strict=True)
            z=pb.representations(model,d,stop,args)[0].cpu().numpy()
            with np.load(meta.with_suffix('.npz')) as v:
                np.testing.assert_allclose(z,v['logits'],rtol=1.e-4,atol=1.e-4)
                np.testing.assert_array_equal(z.argmax(1),v['logits'].argmax(1))
                checks.append(float(np.max(np.abs(z-v['logits']))))
            logits.append(pb.representations(model,d,query,args)[0].cpu().numpy())
            del model
        assert np.isfinite(logits).all()
        output=bundle(f,ids=d.ids[query],dates=d.dates[query],votes=c.vote,logits=np.stack(logits),seeds=GT)
        write(p,dict(time=stamp(),source=sha(out/'public'/f.name),training=sha(root/'trained.json'),
                     seconds=monotonic()-tick,sha256=output,max_length=int(d.length.max()),
                     physical=physical,logical=PHYSICAL[physical],valid_reload_error=checks))
        receipt[name]=sha(p)
        print('verified BERT',track,name,len(query),max(checks),round(monotonic()-tick,2),flush=True)
    write(root/'blind'/'index.json',dict(time=stamp(),files=receipt))


def reader(d,out,track):
    from scipy.special import softmax
    t=RAW if d.native else d.ds
    if track in PREFIX:
        root=directory(out,track)/'blind'
        file=root/(t+'.npz')
        meta=file.with_suffix('.json')
        assert read(root/'index.json')['files'][t]==sha(meta)
        assert read(meta)['sha256']==sha(file) and read(meta)['source']==sha(out/'public'/file.name)
        with np.load(file) as z:
            np.testing.assert_array_equal(z['ids'],d.ids[d.c:])
            np.testing.assert_array_equal(z['dates'],d.dates[d.c:])
            np.testing.assert_array_equal(z['seeds'],GT)
            logits=z['logits'].astype(float)
            votes=np.repeat(z['votes'][None],len(GT),axis=0)
            np.testing.assert_array_equal(votes[0],d.vote)
    else:
        assert track=='local' and not d.native
        n=d.n-d.c
        assert read(H/'preflight.json')['model']==BASE
        with history(t) as z:
            np.testing.assert_array_equal(z['ids'],d.ids)
            np.testing.assert_array_equal(z['dates'],d.dates)
            np.testing.assert_array_equal(z['texts'],d.texts)
            logits=z['logits'][:,-n:].astype(float)
            votes=z['votes'][:,-n:]
            assert (z['refs'][:,-n:]<d.m).all()
    mask=votes>=0
    v=np.eye(d.k)[np.maximum(0,votes)]
    z=np.where(mask[:,:,None],.5*(logits+v),logits)
    assert logits.shape==(len(SEEDS if track=='local' else GT),d.n-d.c,d.k)
    return NS(r=softmax(z,axis=2),z=logits,votes=votes,encoder=softmax(logits,axis=2))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('files','embed','code','appendix'))
    p.add_argument('--physical',type=int,choices=PHYSICAL,default=1)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--batch',type=int,default=32)
    a=p.parse_args()
    assert (a.out/'design.json').exists()
    seed_all()
    if a.stage=='files':
        material(a.out)
    elif a.stage=='embed':
        embed_all(a.out,a.physical,a.batch)
    else:
        predict(a.out,a.physical,a.stage)
