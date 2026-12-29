"""Build a frozen, early source history. No prior online decisions or gains from the forward slice."""
from early_base import *
from earlier_news import compile_news,BULLETINS,EXT,CURVE,NOTICE
from window_routes import pool,all_doc
from window_model import answers,DONE,binding
from first_request import verify_extra
from evidence_response import readout
from claim_text import excerpt
from meters import METER,measure,hours,default
from embed import clean
from opening import context
from window_routes import reads
from hashlib import sha256

CREDIT=DEST/"screen/feedback.json"
WORKSHOP=DEST/"archive.json"
TYPE=("future release with a matching validity window","trailing measured window",
      "other observation or published figures","news or report")


def kind(d):
    if d["begin"] is not None and d["until"] is not None:return TYPE[0]
    if d["kind"]=="observed_interval":return TYPE[1]
    if d["level"]:return TYPE[2]
    return TYPE[3]


def exposure():
    verify_extra()
    data=answers()
    return {t:{(i,k):v for (i,role,k),v in data[t,"practice"].items()
             if i in index(t,"learn") and role=="read"} for t in TASKS}


def credit():
    negative_controls=screen()
    if not CREDIT.exists():
        start=monotonic()
        assert not PACKAGE.exists()
        cache=exposure()
        output={}
        for t in TASKS:
            z=clock(t)
            dates=index(t,"learn")
            usage=[]
            scoped=t in negative_controls["both"]
            if scoped:
                known=learning_labels(t)
            for j,i in enumerate(dates):
                pool_=cache[t]
                scores={(i,"read",k):r for (x,k),r in pool_.items() if x==i}
                observed=z["p"][:,i]
                for _,_,k in sorted(scores):
                    if not k:continue
                    d=all_doc(k)
                    assert valid(d,PLACES[t],z["times"][i],z["end"][i])
                    assert int(z["end"][i])<min(z["times"][index(t,"forward")])
                    report=readout(observed,scores,i,k,"accepted","read")
                    benefit=None
                    if scoped:
                        y=np.eye(observed.shape[-1])[known[j]]
                        benefit=float((((observed-y)**2-(report-y)**2).sum(-1)*.5).mean())
                    usage.append(dict(i=i,type=kind(d),source=d["source"],key=k,learned=benefit,
                           up=report.argmax(-1).tolist(),base=observed.argmax(-1).tolist()))
            output[t]=usage
        publish(CREDIT,dict(rows=output,source=sha(DONE),base=sha(PREFLIGHT),producer=sha(Path(__file__)),
                utc=utc(),seconds=monotonic()-start))
    v=read(CREDIT)
    assert v["producer"]==sha(Path(__file__)) and v["base"]==sha(PREFLIGHT) and v["source"]==sha(DONE)
    assert all(x["i"] in index(t,"learn") for t,items in v["rows"].items() for x in items)
    return v["rows"]


@lru_cache(maxsize=1)
def feedback():
    # Each resolved time contributes at most one number per generic evidence class or publisher.
    by_t={}
    classes=defaultdict(list)
    for t,cases in credit().items():
        dates=defaultdict(list)
        for item in cases:
            if item["learned"] is None:continue
            for label in (item["type"],item["source"]):
                dates[label,item["i"]].append(item["learned"])
        learned=defaultdict(list)
        for (name,_),benefit in dates.items():
            learned[name].append(float(np.mean(benefit)))
            if name in TYPE:classes[name].append(float(np.mean(benefit)))
        by_t[t]=dict(learned)
    return by_t,dict(classes)


def history_score(seq):
    if not seq:return 0.
    # Signed signal, normalized by the scale of historic utility.
    a=np.array(seq)
    return float(a.sum()/np.sqrt(max(float(a@a+np.mean(a*a)),1.e-12)))


def skill(t,d):
    subject,shared=feedback()
    s=subject[t].get(d["source"])
    return history_score(s or shared.get(kind(d),[]))


@lru_cache(maxsize=1)
def additional():return {x["uid"]:x for x in compile_news()}


def additions(t,i):
    z=clock(t)
    cut=int(z["times"][i])
    docs=[d for d in additional().values() if 0<=cut-d["ts"]<14*DAY]
    # These adapters map coverage, and do not decide how forecasts respond to evidence.
    if t.startswith("finance"):return [v for v in docs if v["source"]!=CURVE]
    if t.startswith("health"):
        clinical=[d for d in docs if d["source"]==CURVE]
        if clinical:return [max(clinical,key=lambda d:(d["ts"],d["evidence"][0]))]
    return []


@lru_cache(maxsize=None)
def collection(t,i):
    assert i in index(t,"forward") or i in index(t,"learn")
    new=additions(t,i)
    replaced={item["evidence"][0] for item in new if item["source"]==NOTICE}
    old=[all_doc(k) for k in pool(t,i,"practice","fixed") if all_doc(k)["url"] not in replaced]
    items=sorted(old+new,key=lambda d:(d["ts"],d["uid"]),reverse=True)
    assert len({x["uid"] for x in items})==len(items)
    z=clock(t)
    for d in items:
        assert valid(d,PLACES[t],z["times"][i],z["end"][i])
        assert sha256(d["body"].encode()).hexdigest()==d["content"]
    return items


def inventory():
    start=monotonic()
    credit()
    pairs={t:{str(i):[d["uid"]for d in collection(t,i)]for i in index(t,"learn")+index(t,"forward")} for t in TASKS}
    counts={p:dict(Counter(d["source"] for t in TASKS for i in index(t,p)
                     for d in collection(t,i) if d["source"] in EXT)) for p in PERIODS}
    info=dict(source=sha(BULLETINS),parent=sha(CREDIT),code=sha(Path(__file__)),catalog=digest(pairs),counts=counts)
    if not WORKSHOP.exists():
        assert not PACKAGE.exists()
        publish(WORKSHOP,dict(version=info,utc=utc(),seconds=monotonic()-start))
    assert read(WORKSHOP)["version"]==info
    return info


if __name__=="__main__":
    print(inventory()["counts"])
    for label,seq in feedback()[1].items():
        print(label,len(seq),np.mean(seq),sum(v>0 for v in seq))
