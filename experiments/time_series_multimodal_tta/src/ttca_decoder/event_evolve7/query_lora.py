"""Rank-eight update to the last MLP projection, used exclusively to generate news requests."""
from retrieval_credit import *
from contextlib import contextmanager
from types import SimpleNamespace
import os,random,torch
from torch import nn
from torch.nn import functional as F
from io import BytesIO
from collect_bodies import save


class LowRank(nn.Module):
    def __init__(self,projection,rank=RANK):
        super().__init__()
        self.a=nn.Linear(projection.in_features,rank,bias=False,dtype=torch.float32)
        self.b=nn.Linear(rank,projection.out_features,bias=False,dtype=torch.float32)
        nn.init.zeros_(self.b.weight)
        self.scale=HYPER["alpha"]/rank

    def forward(self,x):
        return self.b(self.a(x.float()))*self.scale


def apply_update(norm_input,projection_input,adapter):
    if adapter is None:return norm_input
    # Add in the same place during teacher forcing and generation, after the fixed residual summation.
    return norm_input+adapter(projection_input).to(norm_input.dtype)


@contextmanager
def intercept(net,adapter=None,collect=False):
    storage={}
    def store(_,args):storage["x"]=args[0]
    def before(_,args):
        z=args[0]
        x=storage["x"]
        assert x.shape[:-1]==z.shape[:-1]
        if collect:storage["u"]=z
        result=apply_update(z,x,adapter)
        if not collect:storage.clear()
        return (result,)
    a=net.model.layers[-1].mlp.down_proj.register_forward_pre_hook(store)
    b=net.model.norm.register_forward_pre_hook(before)
    try:yield storage
    finally:a.remove();b.remove()


def probability(net,hidden,gold):
    return -F.cross_entropy(net.lm_head(net.model.norm(hidden)).float(),gold,reduction="none")


def ll(net,inputs,adapter):
    sizes=[len(row["y"])for row in inputs]
    def cat(k):return torch.cat([row[k]for row in inputs]).to(net.lm_head.weight.device)
    changed=apply_update(cat("u"),cat("x"),adapter)
    return torch.stack([a.mean()for a in probability(net,changed,cat("y")).split(sizes)])


def representation(model,question,answer):
    # An entire free-form answer is trained, including topic words, search words and the end token.
    tok=model.tok
    msg=tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=question)],
          tokenize=False,add_generation_prompt=True,enable_thinking=False)
    x=tok.encode(msg,add_special_tokens=False)
    y=tok.encode(answer,add_special_tokens=False)+[tok.eos_token_id]
    assert len(y)>=2 and len(y)<=LIMIT+1 and x and not set(tok.all_special_ids)&set(y[:-1])
    return x+y[:-1],y


def capture(model,jobs):
    net=model.model
    xs,ys=zip(*(representation(model,q,y)for q,y in jobs),strict=True)
    batch=model.tok.pad([dict(input_ids=x)for x in xs],padding=True,return_tensors="pt").to(net.lm_head.weight.device)
    assert all(len(x)<=net.config.max_position_embeddings for x in xs)
    results=[]
    with torch.no_grad(),intercept(net,collect=True)as store:
        net.model(**batch,use_cache=False)
        for i,y in enumerate(ys):
            part={tag:value[i,-len(y):].contiguous().cpu().clone() for tag,value in store.items()}
            part["y"]=torch.tensor(y,dtype=torch.long)
            assert len(part["u"])==len(part["x"])==len(y)
            results.append(part)
    return results


def probe(model,job,adapter):
    # Every checkpoint must implement the same function at generation and fitting time.
    net=model.model
    with torch.no_grad():
        records=capture(model,[job])
        x,y=representation(model,*job)
        dev=net.lm_head.weight.device
        inputs=torch.tensor([x],device=dev)
        with intercept(net,adapter):
            logits=net(input_ids=inputs,attention_mask=torch.ones_like(inputs),logits_to_keep=len(y),use_cache=False).logits
        observed=-F.cross_entropy(logits[0].float(),torch.tensor(y,device=dev))
        predicted=ll(net,records,adapter)[0]
        delta=float(abs(observed-predicted))
        torch.testing.assert_close(predicted,observed,atol=2.e-4,rtol=1.e-4)
        return delta


def load_adapter(net,path=None):
    layer=net.model.layers[-1].mlp.down_proj
    a=LowRank(layer)
    if path is not None:
        w=torch.load(path,map_location="cpu",weights_only=True)
        a.load_state_dict(w,strict=True)
    return a.to(layer.weight.device)


def write_tensor(path,content):
    buf=BytesIO()
    torch.save(content,buf)
    save(path,buf.getvalue())
    return sha(path)


def preference(score,reference):
    diff=(score-reference).reshape(-1,2)
    loss=-F.logsigmoid(HYPER["beta"]*(diff[:,0]-diff[:,1]))
    return (loss-HYPER["likelihood"]*score[::2]).mean()


def toy():
    # A small CPU example exercises both forward paths, parameter isolation and the sign of the update.
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    net=nn.Module()
    net.model=nn.Module()
    net.model.layers=nn.ModuleList([nn.Module()])
    net.model.layers[0].mlp=nn.Module()
    proj=net.model.layers[0].mlp.down_proj=nn.Linear(24,12,bias=False)
    net.model.norm=nn.LayerNorm(12)
    net.lm_head=nn.Linear(12,13)
    net.requires_grad_(False)
    adapter=load_adapter(net)
    before=[p.clone()for p in net.parameters()]
    records=[]
    for i in range(2):
        x=torch.randn(9,24)
        y=torch.randint(0,13,(9,))
        records.append(dict(x=x,u=proj(x),y=y))
    ref=ll(net,records,None)
    torch.testing.assert_close(ll(net,records,adapter),ref,rtol=0,atol=0)
    opt=torch.optim.AdamW(adapter.parameters(),lr=LR,weight_decay=HYPER["decay"])
    for _ in range(8):
        opt.zero_grad()
        preference(ll(net,records,adapter),ref).backward()
        opt.step()
    new=ll(net,records,adapter)
    assert new[0]-new[1]>ref[0]-ref[1]
    with intercept(net,adapter):
        v=net.model.norm(proj(records[0]["x"]))
    torch.testing.assert_close(v,net.model.norm(apply_update(records[0]["u"],records[0]["x"],adapter)))
    assert all(torch.equal(a,b) for a,b in zip(before,net.parameters(),strict=True))
    torch.testing.assert_close(ll(net,records,None),ref,rtol=0,atol=0)
    print("verified fixed trunk, signed preference update, consistent inference path and exact unhook")


if __name__=="__main__":toy()
