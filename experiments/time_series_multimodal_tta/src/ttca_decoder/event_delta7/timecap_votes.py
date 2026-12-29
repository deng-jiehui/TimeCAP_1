"""End-to-end same-summary, same-9B TimeCAP control for the training-period comparison."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from types import SimpleNamespace as NS
import numpy as np
from scipy.special import softmax
from observations import Hidden
from inference import Model
from delta_config import (OUT,PLAN,TASKS,SPEC,SEEDS,check,read,sha,seal,utc,checkpoint,matrix,
                          digest,time_indices)
from select_base import verified,summary
from effects import training
from timecap_encoder import data

ARMS=("bert","zero_example","five_examples","timecap_half","timecap_9b")
GRID=tuple(i*.1 for i in range(11))


class Chats(Hidden):
    def text(self,chat):
        sys,msg=chat
        return self.model.tok.apply_chat_template([dict(role="system",content=sys),dict(role="user",content=msg)],
              tokenize=False,add_generation_prompt=True,enable_thinking=False)


def combine(logit,vote,alpha):
    k=logit.shape[-1]
    return softmax((1-alpha)*logit+alpha*np.eye(k)[vote],axis=-1)


def predict(t,encoder):
    from paper_local import iter_messages,PROMPTS
    start=monotonic()
    dest,done=checkpoint("cal",t,"timecap")
    if done:
        return
    a=matrix("cal",t,"encoder")
    assert tuple(a["seeds"])==SEEDS
    d=data(t)
    np.testing.assert_array_equal(a["tr"],d.tr)
    np.testing.assert_array_equal(a["indices"],np.r_[d.val,d.test])
    np.testing.assert_array_equal(a["ids"],d.ids[a["indices"]])
    eligible=t in read(OUT/"screen.json")["eligible"]
    skip=0 if eligible else len(d.val)
    q=a["indices"][skip:]
    d.refs=a["refs"][:,skip:]
    assert np.isin(d.refs,d.tr).all()
    k=len(SPEC[t]["classes"])
    prompts=list(iter_messages(t,d,q))
    assert len(prompts)==4*len(q)
    val=len(q)-len(d.test)
    # P3 for calibration only. P4 for calibration plus eligible inner tuning origins.
    _,logits,meta=encoder.encode(t+" TimeCAP",prompts[val:],False)
    z=logits[:,:k].astype(float)
    p3=np.broadcast_to(softmax(z[:len(d.test)],axis=-1),(3,len(d.test),k))
    p4=softmax(z[len(d.test):].reshape(3,len(q),k),axis=-1)
    votes=p4.argmax(-1)
    raw=a["logits"][:,skip:].astype(float)
    grid=[]
    alpha=.5
    if eligible:
        y=training(t,"policy")[time_indices(t,"check")]
        assert len(y)==val
        for w in GRID:
            v=combine(raw[:,:val],votes[:,:val],w)
            grid.append(dict(weight=w,**summary(y,v,v.argmax(-1))))
        alpha=max(grid,key=lambda u:u["f1"])["weight"]
    r=raw[:,val:]
    h=votes[:,val:]
    p=np.stack([softmax(r,axis=-1),p3,p4[:,val:],combine(r,h,.5),combine(r,h,alpha)])
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-10)
    arrays=dict(ids=d.ids[d.test],seeds=SEEDS,p=p,pred=p.argmax(-1),arms=ARMS,refs=d.refs[:,val:],
                val_p4=p4[:,:val],val_ids=d.ids[q[:val]])
    seal(dest,"cal",t,arrays,__file__,source=sha(OUT/"cal/encoder"/(t+".json")),setup=sha(PLAN),
         hardware=encoder.model.device,info=meta,template=sha(PROMPTS),eligible=eligible,
         weight=alpha,inner_grid=grid,seconds=monotonic()-start)
    print(utc(),t,"sealed",len(d.test),meta["distinct"],alpha,flush=True)


def main(args):
    check()
    verified()
    todo=[t for t in args.tasks if not checkpoint("cal",t,"timecap")[1]]
    if not todo:
        return
    cache=OUT/"vote_cache"
    cache.mkdir(exist_ok=True,parents=True)
    model=Model(OUT/f"votes_{args.physical}.sqlite",args.physical)
    try:
        enc=Chats(model,cache)
        for t in todo:
            predict(t,enc)
    finally:
        model.close()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",required=True,type=int,choices=(0,1))
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    main(p.parse_args())
