"""Frozen 9B activations for preference learning and an independent evidence reading."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from pathlib import Path
from time import monotonic
import gc
import numpy as np
from events import SYSTEM
from inference import Model
from study_config import RUN, SPEC, SEED, REVISION, read, sha, digest, save_npz, publish, utc
from queries import Books, state, base_probability
from trajectories import load
from check_base import receipt


def citation(d,cut):
    when=datetime.fromtimestamp(d["ts"],tz=timezone.utc).strftime("%a %H:%M UTC")
    return f'{d["issuer"]}, {when}, {(cut-d["ts"])/3600:.2f} hours before cutoff'


def followup(s,menu,cmd,head,body):
    return (s+"\nPublic event directory:\n"+menu+"\nFirst search: "+cmd[0]+"\nFirst result: "+head+"\n"+body+
            "\nWhat is the best next action to reduce forecast error? Ignore reports outside the question's "
            "area or horizon. Stop if evidence is sufficient or a second report would be irrelevant. "
            "Otherwise seek a specific detail or a possible challenge to this interpretation. "
            "One more result is allowed.\nA Stop\nB "+cmd[1]+"\nC "+cmd[2]+"\nReturn only A, B or C.")


def initial(s,menu,cmd):
    return (s+"\nPublic event directory:\n"+menu+"\nProposed targeted action: "+cmd[0]+
            "\nChoose one plan before opening any results. Consider the chance that a specific local "
            "event remains unaccounted for, the age of available reports and possible misses. "
            "\nA Stop and keep the prior.\nB Follow the proposed action, then decide whether to verify. "
            "\nC Search broadly for the question and summary and use up to two top distinct reports. "
            "Return only A, B or C.")


def evidence(t,head,body):
    classes=SPEC[t]["classes"]
    menu=" | ".join([chr(j+65)+" "+v for j,v in enumerate(classes)]+
                    [chr(65+len(classes))+" no direct evidence"])
    return (SPEC[t]["question"]+"\nOne public report: "+head+"\n"+body+
            "\nWhich outcome, if any, does this report support for the specified place, variable and future "
            "period? Do not infer a negative outcome from silence. If stale, unrelated or ambiguous, choose "
            "no direct evidence. Distinguish past observations from forecasts and cancellations. "
            "Choose one letter only.\n"+menu)


class Hidden:
    def __init__(self,model,cache):
        self.model=model
        self.cache=cache
        self.codes=[]
        for c in "ABCD":
            code=model.tok.encode(c,add_special_tokens=False)
            assert len(code)==1
            self.codes.append(code[0])
        self.width=model.model.config.hidden_size

    def text(self,prompt):
        tok=self.model.tok
        return tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=prompt)],
                   tokenize=False,add_generation_prompt=True,enable_thinking=False)

    def batch(self,seq,keep):
        import torch
        m=self.model
        inp=m.tok(seq,add_special_tokens=False,padding=True,return_tensors="pt").to("cuda:0")
        assert inp.input_ids.shape[-1]+1<=m.model.config.max_position_embeddings
        with torch.inference_mode():
            last=m.model.model(**inp,use_cache=False).last_hidden_state[:,-1]
            logits=torch.nn.functional.linear(last,m.model.lm_head.weight[self.codes]).float()
            assert torch.isfinite(logits).all()
            x=last.float().cpu().numpy() if keep else np.empty((len(seq),0),dtype=np.float32)
            return x,logits.cpu().numpy()

    def safe(self,seq,keep):
        import torch
        try:
            return self.batch(seq,keep)
        except torch.cuda.OutOfMemoryError:
            if len(seq)==1:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        m=len(seq)//2
        return tuple(np.concatenate([a,b]) for a,b in zip(self.safe(seq[:m],keep),self.safe(seq[m:],keep)))

    def encode(self,label,prompts,keep):
        ordered=list(dict.fromkeys(prompts))
        seq=[self.text(p) for p in ordered]
        lengths=[len(self.model.tok.encode(s,add_special_tokens=False)) for s in seq]
        x=np.zeros((len(seq),self.width if keep else 0),np.float32)
        logit=np.zeros((len(seq),4),np.float32)
        idx=np.argsort(lengths,kind="stable")
        i=0
        while i<len(seq):
            stop=min(len(seq),i+128)
            ix=idx[i:stop]
            piece=[seq[j] for j in ix]
            key=digest([REVISION,keep,piece])
            path=self.cache/(key+".npz")
            if not path.exists():
                h,l=[],[]
                pos=0
                while pos<len(ix):
                    end=min(pos+6,len(ix))
                    while end>pos+1 and (end-pos)*lengths[ix[end-1]]>4200:
                        end-=1
                    a,b=self.safe(piece[pos:end],keep)
                    h.append(a)
                    l.append(b)
                    pos=end
                save_npz(path,x=np.concatenate(h),logit=np.concatenate(l))
            with np.load(path,allow_pickle=False) as z:
                x[ix],logit[ix]=z["x"],z["logit"]
            i=stop
            print(utc(),label,i,"/",len(seq),flush=True)
        mapping={s:i for i,s in enumerate(ordered)}
        idx=np.array([mapping[s] for s in prompts],int)
        return x[idx],logit[idx],dict(requests=len(prompts),distinct=len(seq),tokens=sum(lengths),hash=digest(seq))


def one(stage,t,books,encoder):
    start=monotonic()
    path=RUN/stage/"states"/(t+".npz")
    a=load(stage,t)
    with receipt(stage,t) as z:
        np.testing.assert_array_equal(a["ids"],z["ids"])
        p=base_probability(z)
        h=z["summary"]
    pools=books.pools(t,stage,a["times"])
    follow,readings,origin,pairs=[],[],[],[]
    broad,active=[],[]
    n,k=p.shape
    for i,(slots,cut) in enumerate(zip(a["slots"],a["times"],strict=True)):
        if pools[i]:
            broad.append(initial(state(t,h[i],p[i]),books.menu(pools[i],cut),a["commands"][i]))
            active.append(i)
        if slots[0]>=0:
            d=books.docs[slots[0]]
            for body in (d["text"],"[body withheld]"):
                follow.append(followup(state(t,h[i],p[i]),books.menu(pools[i],cut),a["commands"][i],
                                        citation(d,cut),body))
            origin.append(i)
        for j,pos in enumerate(slots):
            if pos>=0:
                d=books.docs[pos]
                readings.append(evidence(t,citation(d,cut),d["text"]))
                pairs.append((i,j))
    hidden=np.zeros((3,n,encoder.width),np.float32)
    logits=np.zeros((3,n,3),np.float32)
    direct=np.zeros((n,5,k+1),np.float32)
    x,l,info=encoder.encode(stage+" "+t+" actions",follow,True)
    if origin:
        hidden[:2,origin]=x.reshape(-1,2,x.shape[1]).transpose(1,0,2)
        logits[:2,origin]=l[:,:3].reshape(-1,2,3).transpose(1,0,2)
    x,l,early=encoder.encode(stage+" "+t+" initial",broad,True)
    if active:
        hidden[2,active]=x
        logits[2,active]=l[:,:3]
    _,l,second=encoder.encode(stage+" "+t+" read",readings,False)
    if pairs:
        direct[tuple(np.array(pairs).T)]=l[:,:k+1]
    fp=save_npz(path,ids=a["ids"],hidden=hidden,reference=logits,evidence=direct,eligible=a["slots"][:,0]>=0)
    publish(path.with_suffix(".json"),dict(data=fp,revision=REVISION,actions=info,initial=early,readings=second,
       paths=sha(RUN/stage/"paths"/path.with_suffix(".json").name),hardware=encoder.model.device,
       stage=stage,task=t,code=sha(Path(__file__)),seconds=monotonic()-start,utc=utc()))
    print(utc(),"saved",stage,t,len(origin),len(readings),round(monotonic()-start,2),flush=True)


def work(physical,stages,tasks):
    todo=[(s,t) for s in stages for t in tasks if not (RUN/s/"states"/(t+".json")).exists()]
    if not todo:
        print("all states already saved")
        return
    for s,t in todo:
        assert (RUN/s/"paths"/(t+".json")).exists()
    folder=RUN/"forward"
    folder.mkdir(exist_ok=True)
    b=Books()
    model=Model(folder/f"gpu{physical}.sqlite",physical)
    try:
        e=Hidden(model,folder)
        for s,t in todo:
            one(s,t,b,e)
    finally:
        model.close()


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stages",nargs="+",choices=["policy","cal","paper"])
    ap.add_argument("--physical",type=int,choices=(0,1),required=True)
    ap.add_argument("--tasks",nargs="+",choices=list(SPEC),default=list(SPEC))
    a=ap.parse_args()
    work(a.physical,a.stages,a.tasks)
