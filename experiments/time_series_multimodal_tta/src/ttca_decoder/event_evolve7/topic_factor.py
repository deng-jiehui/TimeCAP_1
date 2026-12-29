"""Factor the same learned search policy at the first separator, never shuffle questions across times."""
from retrieval_infer import *
from retrieval_result import configuration
from contextlib import nullcontext
import priority_news as preference_order

FACTOR=RUN/"topic_factor"
CONTRACT_TOPIC=FACTOR/"design.json"
S="later"
TOPIC="topic"
TERMS="terms"
ORDERED=preference_order.PRIORITY
FACTORS=(TOPIC,TERMS)
NEW=(*FACTORS,ORDERED)
FACETS=("regular","auto","historical",BASIC,PRIZE,*NEW)
PRINCIPAL=((PRIZE,TERMS),(TOPIC,BASIC),(PRIZE,TOPIC),(TERMS,BASIC),(ORDERED,PRIZE))
ADDITIONAL=tuple((a,b)for a in NEW for b in ("regular","auto","historical"))+((TOPIC,TERMS),(ORDERED,BASIC))
PAIRED=(*PRINCIPAL,*ADDITIONAL)


def split_at_bar(raw):
    # An absent bar includes an actual STOP and an unparseable first part. Keep both unchanged.
    if "|" not in raw:return ""
    return raw.partition("|")[0]+"|"


def choice(topic,writer):
    before=split_at_bar(topic)
    if not before:return "as_is",topic
    if before==split_at_bar(writer):return "reuse",writer
    return "continue",before


def plan():
    assert PLAN.exists()
    design=dict(canonical=configuration(),phase=S,cases=sum(len(phases(t,S))for t in TASKS),
        code={a:sha(HERE/(a+".py")) for a in ("topic_factor","topic_read","topic_compare","topic_preflight")},
        priority_training=preference_order.register(),
        policy="The four factorial cells share only the untrained and authentic second-round weights. "
          "A separate fifth intervention prioritizes the resolved forecast in the second round only. "
          "Stop or missing bar remains assigned. "
          "Preserve the first part verbatim through the first separator, then let the other model complete "
          "the request conditioned on that prefix at the same origin. Reuse identical prefixes. "
          "No learned reranking, no training, no new sources, no sampling and one hit per arm.",
        parts={BASIC:[BASIC,BASIC],PRIZE:[PRIZE,PRIZE],TOPIC:[PRIZE,BASIC],TERMS:[BASIC,PRIZE]},
        family=list(map(list,PRINCIPAL)),others=list(map(list,ADDITIONAL)),
        statistic="Chronological lossless cases. Conditional contrasts of changing one phase given the other. "
          "A secondary, separately adjusted family. All predictions fixed before the same one-time read.",
        trigger="Invalid second training queries with repeated numerals. No practice or later outcomes used.",
        max_tokens=LIMIT,base=sha(MARK),seed=SEED,seeds=list(SEEDS),temperature=0,top_p=1.)
    if not CONTRACT_TOPIC.exists():
        assert not (SELECTED/S/(PRIZE+"_complete.json")).exists()
        assert not (FACTOR/(TOPIC+".json")).exists() and not preference_order.DECODED.exists()
        assert not SEAL.exists() and not FINAL.exists()
        publish(CONTRACT_TOPIC,dict(spec=design,utc=utc()))
    assert read(CONTRACT_TOPIC)["spec"]==design
    return sha(CONTRACT_TOPIC)


def bindings(arm):
    assert arm in FACTORS
    note=ensure(S,PRIZE)
    return dict(mode=arm,plan=plan(),frozen=sha(LEADS/S/"complete.json"),learned=note["outputs"])


def source_rows(arm,seed):
    ref=cold(S,BASIC)
    tag=new_tag(PRIZE,seed)
    policy=fetch_rows(SELECTED/S/(tag+".json"),S,tag,signature_for(S,PRIZE,seed))
    for a,b in zip(ref,policy,strict=True):
        assert a["id"]==b["id"] and a["task"]==b["task"] and a["i"]==b["i"]
        q=same_prompt(a["task"],a["i"])
        assert a["key"]==Model.key(q,0) and b["key"]==coded(weight_id(seed),q,0)
        first,last=(b,a) if arm==TOPIC else (a,b)
        mode,value=choice(first["raw"],last["raw"])
        yield a,first,last,mode,value


@lru_cache(maxsize=512)
def same_prompt(t,i):
    # Include the verified print supplement in the table of contents, as in both parent branches.
    with updated():return prompt(t,S,i)


@lru_cache(maxsize=3)
def weight_id(seed):return sha(source(S,PRIZE,seed))


def batcher(llm,prefixes):
    # Cache keys contain the prefix and suffix policy. The user prompt itself stays byte-identical.
    from transformers import StoppingCriteria,StoppingCriteriaList
    def infer(items):
        lengths=[]
        inputs=[]
        ids=[]
        for _,key_,n,msg in items:
            assert n==0
            inp=llm.tok.encode(msg,add_special_tokens=False)
            h=llm.tok.encode(prefixes[key_],add_special_tokens=False)
            assert llm.tok.decode(h)==prefixes[key_] and h and len(h)<LIMIT
            inputs.append(dict(input_ids=inp+h))
            lengths.append(len(inp))
            ids.append(len(h))
        encoded=llm.tok.pad(inputs,padding=True,return_tensors="pt").to(llm.model.lm_head.weight.device)
        width=encoded.input_ids.shape[1]
        budget=LIMIT-torch.tensor(ids,device=encoded.input_ids.device)
        class PerRow(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                return (input_ids.shape[1]-width)>=budget
        assert width+LIMIT<=llm.model.config.max_position_embeddings
        with torch.inference_mode():
            seq=llm.model.generate(**encoded,do_sample=False,temperature=None,top_p=1.,top_k=None,
                     num_beams=1,max_new_tokens=LIMIT-min(ids),pad_token_id=llm.tok.pad_token_id,
                     stopping_criteria=StoppingCriteriaList([PerRow()]))[:,width:].cpu()
        out=[]
        for j,(_,k,n,_) in enumerate(items):
            emitted=int((seq[j]!=llm.tok.pad_token_id).sum())
            assert ids[j]+emitted<=LIMIT
            suffix=llm.tok.decode(seq[j],skip_special_tokens=True)
            value=(prefixes[k]+suffix).strip()
            out.append((k,n,json.dumps(value,allow_nan=False),lengths[j],emitted))
        return out
    return infer


def item_key(arm,seed,q,prefix_):
    # The same untrained suffix given the same question and prefix is shared across training seeds.
    state=weight_id(seed) if arm==TERMS else REVISION
    return digest([Model.key(q,0),prefix_,state,LIMIT,sha(CONTRACT_TOPIC)])


def compute(llm,arm,seed):
    rows=list(source_rows(arm,seed))
    prefixes={}
    tasks={}
    override={}
    for r,first,last,mode,x in rows:
        if mode!="continue":continue
        q=same_prompt(r["task"],r["i"])
        assert q not in tasks
        key_=item_key(arm,seed,q,x)
        if len(llm.tok.encode(x,add_special_tokens=False))>=LIMIT:
            override[r["id"]]="budget"
            continue
        prefixes[key_]=x
        tasks[q]=key_
    adapter=load_adapter(llm.model,source(S,PRIZE,seed)).eval() if arm==TERMS else None
    with (intercept(llm.model,adapter)if adapter else nullcontext()), \
            patch.object(llm,"key",lambda q,n:tasks[q]),patch.object(llm,"infer",batcher(llm,prefixes)):
        replies=dict(llm.run(f"{S} {arm} {seed}",[(m,0)for m in tasks]))
    assert not llm.model.model.norm._forward_pre_hooks
    out=[]
    for r,first,last,mode,x in rows:
        k=last["key"] if mode=="reuse"else first["key"]
        reason=override.get(r["id"],mode)
        if reason=="continue":
            k=tasks[same_prompt(r["task"],r["i"])]
            value=replies[k]
        elif reason=="budget":value=first["raw"]
        else:value=x
        assert split_at_bar(value)==split_at_bar(first["raw"])
        normal=newrow(r["task"],S,r["i"],new_tag(arm,seed),k,value)
        out.append(normal|dict(seed=seed,mode=arm,operation=reason,head_from=first["tag"],
                suffix_from=last["tag"],prefix=split_at_bar(value)))
    return out


def validate(arm):
    if arm==ORDERED:return preference_order.verify_decoded()
    note=read(FACTOR/(arm+".json"))
    assert note["binding"]==bindings(arm)
    rows=note["rows"]
    assert len(rows)==len(set((v["id"],v["seed"])for v in rows))==3*read(CONTRACT_TOPIC)["spec"]["cases"]
    for seed in SEEDS:
        part=[a for a in rows if a["seed"]==seed]
        for saved,(r,first,last,mode,x) in zip(part,source_rows(arm,seed),strict=True):
            assert saved["id"]==r["id"] and saved["prefix"]==split_at_bar(first["raw"])
            assert saved["prefix"]==split_at_bar(saved["raw"])
            if mode!="continue":assert saved["raw"]==x and saved["operation"]==mode
            elif saved["operation"]=="budget":assert saved["raw"]==first["raw"]
            else:
                assert saved["operation"]==mode
                assert saved["key"]==item_key(arm,seed,same_prompt(r["task"],r["i"]),x)
            normal=newrow(r["task"],S,r["i"],new_tag(arm,seed),saved["key"],saved["raw"])
            assert all(saved[k]==v for k,v in normal.items())
    return rows


def execute(arm,physical):
    target=FACTOR/(arm+".json")
    if not target.exists():
        started=monotonic()
        binding=bindings(arm)
        assert not SEAL.exists() and not FINAL.exists() and physical in (0,1)
        hardware(physical)  # ustc physical 0/1 -> logical 2/3, only an idle verified RTX 3090.
        path=FACTOR/(arm+".sqlite")
        model=Model(path,physical)
        model.model.requires_grad_(False)
        result=[]
        try:
            for seed in SEEDS:result.extend(compute(model,arm,seed))
        finally:model.close()
        with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)as c:
            costs=c.execute("select count(*),sum(tokens),sum(generated) from replies").fetchone()
        publish(target,dict(binding=binding,device=model.device,rows=result,utc=utc(),work=costs,
                  seconds=monotonic()-started))
    return Counter((r["operation"],r["status"])for r in validate(arm))


def test():
    assert choice("STOP","new | any")==("as_is","STOP")
    assert choice("wrong","same")==("as_is","wrong")
    assert choice("A | old","A | new")==("reuse","A | new")
    assert choice("A | old | more","B | new")==("continue","A |")
    assert choice("A | q","STOP")==("continue","A |")
    assert len(set(PRINCIPAL))==5 and not set(PRINCIPAL)&set(ADDITIONAL)
    print("Verified prefix routing, no query repairs, non-overlapping contrasts.")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("job",choices=("design","test",*FACTORS))
    cli.add_argument("--physical",type=int,choices=(0,1))
    opt=cli.parse_args()
    FACTOR.mkdir(exist_ok=True,parents=True)
    with (FACTOR/(opt.job+".lock")).open("a+")as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if opt.job=="test":test()
        elif opt.job=="design":print(plan())
        else:print(execute(opt.job,opt.physical))
