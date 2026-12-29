"""One retrieval per conditional question. Reuse all identical 9B prediction requests from the main study."""
from topic_factor import *
from retrieval_eval import effect

EXTRA_ID="factor"
SCANS=FACTOR/"inputs.json"
REPLIES=FACTOR/"replies.json"
CLOSED=FACTOR/"frozen.json"


def extra_requests(*_):
    for arm in NEW:
        for r in validate(arm):
            q=text_of(r)
            if q:yield formatted(q)


def extra_vectors(physical=None):
    attach()
    target=manifest(EXTRA_ID)
    if not target.exists():
        assert physical in (0,1) and not SEAL.exists() and not SCANS.exists()
        with patch.object(embed,"items",extra_requests):
            # Only verified ustc physical 0 or 1 (logical 2 or 3, RTX 3090).
            embed.ingest(EXTRA_ID,"dev",physical)
    spec=read(target)
    hashed=list(dict.fromkeys(code(x) for x in extra_requests()))
    assert spec["spec"]["ids"]==digest(hashed) and spec["spec"]["model"]==EMB.name
    check_=sha256()
    for key_ in hashed:check_.update(vector_table()[key_].tobytes())
    assert check_.hexdigest()==spec["hash"]
    return sha(target)


def assignment():
    checked("archive")
    checked(S)
    verify_appendix()
    spec=dict(inputs={a:sha(preference_order.DECODED if a==ORDERED else FACTOR/(a+".json"))for a in NEW},extra=extra_vectors(),
              primary=sha(rawfile(S)),plan=plan())
    requests=[]
    for arm in NEW:
        for a in validate(arm):
            row=rowmeta(a["task"],S,a["i"],a["tag"],text_of(a),a["topic"],a["status"])
            keys={}
            for role,(message,count)in unit_jobs(row):
                if role in ("base","read"):keys[role]=Model.key(message,count)
            assert (set(keys)=={"base","read"})==bool(row["uid"])
            assert not row["uid"] or (row["published"]<=row["cut"] and row["uid"] in all_keys(a["task"],S,a["i"]))
            requests.append(row|dict(seed=a["seed"],mode=arm,operation=a["operation"],keys=keys))
    assert len(requests)==len(NEW)*len(SEEDS)*len({r["id"]for r in requests})
    value=dict(spec=spec,rows=requests)
    if not SCANS.exists():
        assert not SEAL.exists()
        publish(SCANS,value)
    assert read(SCANS)==value
    return requests


def predict_requests():
    initial=results(S,"score")
    needed={}
    reused=0
    covered=set()
    records=read(SCANS)["rows"]
    for row in records:
        assert row["keys"]["base"] in initial
        for role,(msg,count)in unit_jobs(row):
            if role!="read":continue
            key_=Model.key(msg,count)
            assert key_==row["keys"]["read"]
            if key_ in initial:
                reused+=1
                covered.add(key_)
            else:needed[key_]=(msg,count)
    return initial,needed,dict(assigned=len(records),read=sum(bool(x["uid"])for x in records),
        borrowed_instances=reused,borrowed_prompts=len(covered),new_prompts=len(needed))


def collect(physical=None):
    initial,pending,audit=predict_requests()
    key_=dict(requests=sha(SCANS),reused=sha(jobfile(S,"score")),plan=plan())
    if not REPLIES.exists():
        assert not SEAL.exists()
        t0=monotonic()
        acquired={};card_=None;costs=(0,0,0)
        if pending:
            assert physical in (0,1)
            db=FACTOR/"forecast.sqlite"
            hardware(physical)  # physical 0/1 -> logical 2/3, RTX 3090 only
            model=Model(db,physical)
            try:
                acquired=dict(model.run("new factor passages",list(pending.values())))
                card_=model.device
            finally:model.close()
            with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as c:
                costs=c.execute("select count(*),sum(tokens),sum(generated) from replies").fetchone()
        assert set(acquired)==set(pending) and costs[0]==len(acquired)
        publish(REPLIES,dict(spec=key_,values=acquired,audit=audit,device=card_,work=costs,
                seconds=monotonic()-t0,utc=utc()))
    v=read(REPLIES)
    assert key_==v["spec"] and v["audit"]==audit
    acquired=v["values"]
    assert set(acquired)==set(pending) and not set(initial)&set(pending)
    assert all(len(arr)==pending[k][1] and min(arr)>0 and abs(sum(arr)-1.)<1.e-7 for k,arr in acquired.items())
    return initial|acquired


def freeze_extra():
    assert SEAL.exists()
    assert not FINAL.exists() or CLOSED.exists()
    if not CLOSED.exists():
        t0=monotonic()
        rows=assignment()
        values=collect()
        mapping={(r["task"],r["i"],r["mode"],r["seed"]):r for r in rows}
        assert len(mapping)==len(rows)
        files={}
        for t in TASKS:
            z=data(t,S)
            p=np.stack([z["p"].copy()for _ in NEW])
            shape=p.shape[:-1]
            docs=np.full(shape,"",dtype="U30")
            slot=np.full(shape,-1,dtype=int)
            reason=np.full(shape,"",dtype="U20")
            for a,arm in enumerate(NEW):
                for j,seed in enumerate(SEEDS):
                    for i,item in enumerate(z["ids"]):
                        r=mapping[t,i,arm,seed]
                        assert item==r["id"] and len(r["uid"])<=30
                        docs[a,j,i]=r["uid"];slot[a,j,i]=r["slot"]
                        p[a,j,i],reason[a,j,i]=effect(z["p"][j,i],r,values,"raw",None)
                        assert (reason[a,j,i]=="updated")==bool(np.any(p[a,j,i]!=z["p"][j,i]))
            assert np.isfinite(p).all()and np.min(p)>0
            np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-10)
            assert np.ptp(np.log(p/z["p"][None]),axis=-1).max()<=LOSS_CAP+1.e-9
            files[t]=save_npz(FACTOR/(t+".npz"),ids=z["ids"],dates=z["dates"],p=p,pred=p.argmax(-1),
                     docs=docs,slot=slot,replies=reason,arms=NEW,seeds=SEEDS)
        publish(CLOSED,dict(files=files,parent=sha(SEAL),commands=sha(CONTRACT_TOPIC),
                requests=sha(SCANS),values=sha(REPLIES),seconds=monotonic()-t0,utc=utc()))
    doc=read(CLOSED)
    assert doc["parent"]==sha(SEAL) and doc["commands"]==plan()
    assert doc["requests"]==sha(SCANS) and doc["values"]==sha(REPLIES)
    for t in TASKS:assert sha(FACTOR/(t+".npz"))==doc["files"][t]
    return doc


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("job",choices=("vectors","prepare","preview","forecast","freeze"))
    parser.add_argument("--physical",type=int,choices=(0,1))
    opt=parser.parse_args()
    with (FACTOR/(opt.job+".lock")).open("a+") as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if opt.job=="vectors":print(extra_vectors(opt.physical))
        if opt.job=="prepare":print(len(assignment()))
        if opt.job=="preview":print(predict_requests()[2])
        if opt.job=="forecast":collect(opt.physical);print(read(REPLIES)["audit"])
        if opt.job=="freeze":print(freeze_extra()["utc"])
