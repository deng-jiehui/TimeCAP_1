"""Matched retrieval diagnostics for retrospective question supervision. No forecast outcomes."""
from lesson_fit import *
from scores import time_blocks
from study_config import CLOCK as CALENDAR
from scipy.stats import binomtest

AUDIT=LESSONS/"diagnosis.json"
FIELDS=("accepted","agrees","quoted","hit","stop","invalid","empty","different","novel")
POOLS=(*TASKS,"equal7","pooled")
PRIMARY=REFORM[-1]


def unchanged():
    return all(arm==PRIZE for arm in confirm_fit().values())


def assigned(groups):
    if not unchanged():
        yield from review(TRANSFER)
        return
    # An identical training set has no intervention to evaluate. Verify key, wording, action and
    # receipt for each seed before copying existing support decisions. No embeddings or 9B calls.
    old={(a["id"],a["tag"]):a for v in adapt_rows(TRANSFER)for a in v}
    for row in transfers():
        tag=row["tag"]
        seed=int(tag.rsplit("_",1)[1])
        origin=new_tag(PRIZE,seed)
        assert row==dict(old[row["id"],origin],tag=tag)
        base=groups[row["id"]][origin]
        assert base["query"]==text_of(row) and base["status"]==row["status"]
        yield dict(base,route=tag)


def cohort():
    existing=all_replies(TRANSFER)
    groups=defaultdict(dict)
    for a in confirm(TRANSFER)["rows"]:
        groups[a["id"]][a["route"]]=dict(a,**info(a,existing))
    for a in assigned(groups):
        assert a["route"]not in groups[a["id"]]
        groups[a["id"]][a["route"]]=a
    rows=[]
    for t,i in queries(TRANSFER):
        uid=str(data(t,TRANSFER)["ids"][i])
        item=groups[uid]
        for arm in TESTS:
            for seed in SEEDS:
                tag=new_tag(arm,seed) if arm in (*REFORM,PRIZE)else arm
                a=item[tag]
                source=item[new_tag(PRIZE,seed)]
                assert a["task"]==t and a["i"]==i and a["stage"]==TRANSFER
                assert a["cut"]==source["cut"] and a["end"]==source["end"]
                assert a["status"]in ("stop","invalid","search")
                hit=bool(a["uid"])
                if hit:assert a["published"]<=a["cut"] and a["status"]=="search"
                if a["accepted"]:assert hit and a["quoted"] and a["agrees"]
                rows.append(dict(arm=arm,task=t,id=uid,i=i,seed=seed,accepted=a["accepted"],agrees=a["agrees"],
                    quoted=a["quoted"],stop=a["status"]=="stop",invalid=a["status"]=="invalid",
                    empty=not hit and a["status"]=="search",hit=hit,
                    different=hit and source["checksum"]!=a["checksum"],
                    novel=hit and a["checksum"]!=item["auto"]["checksum"]))
    assert len(rows)==107*len(SEEDS)*len(TESTS)
    return rows


def arrays(rows):
    store_={(s["task"],s["arm"],s["seed"],s["i"]):s for s in rows}
    assert len(store_)==len(rows)
    values={}
    for t in TASKS:
        n=len(phases(t,TRANSFER))
        for arm in TESTS:
            values[t,arm]={k:np.array([[int(store_[t,arm,b,i][k])for b in SEEDS]for i in range(n)])
                           for k in FIELDS}
            a=values[t,arm]
            assert (a["stop"]+a["invalid"]+a["empty"]+a["hit"]==1).all()
            if arm in ("cold","auto"):assert np.ptp(a["accepted"],axis=1).max()==0
    return values


def parts(task):return [task] if task in TASKS else TASKS


def combine(a,task):
    if task=="pooled":return np.concatenate([a[t]for t in TASKS]).mean(0)
    return np.mean([a[t].mean(0)for t in parts(task)],axis=0)


def rates(z):
    items=[]
    for t in POOLS:
        for arm in TESTS:
            den=sum(len(z[u,arm]["hit"])for u in parts(t))
            out=dict(task=t,arm=arm,n=den)
            for field in FIELDS:
                a={u:z[u,arm][field]for u in parts(t)}
                rate=combine(a,t)
                out.update({field:float(rate.mean()),field+"_sd":float(rate.std(ddof=1))})
                for j,seed in enumerate(SEEDS):
                    out[field+"_"+str(seed)]=sum(int(a[u][:,j].sum())for u in parts(t))
            items.append(out)
    return items


def exact(a,b):
    win=int(((a==1)&(b==0)).sum())
    lose=int(((a==0)&(b==1)).sum())
    prob=float(binomtest(win,win+lose,p=.5).pvalue)if win+lose else 1.
    return dict(gained=win,lost=lose,exact=prob)


def compare(z,draws,block):
    out=[]
    for control in TESTS:
        if control==PRIMARY:continue
        left={t:z[t,PRIMARY]["accepted"]for t in TASKS}
        right={t:z[t,control]["accepted"]for t in TASKS}
        delta={t:left[t]-right[t]for t in TASKS}
        num={t:draws[t]@delta[t].mean(1)for t in TASKS}
        for task in POOLS:
            den=sum(len(left[t])for t in parts(task))
            dif=combine(delta,task)
            if task=="pooled":values=sum(num.values())/den
            else:values=np.mean([num[t]/len(left[t])for t in parts(task)],axis=0)
            np.testing.assert_allclose(values[0],dif.mean(),atol=1.e-12)
            lo,hi=np.quantile(values[1:],[.025,.975])
            a,b=(np.concatenate([v[t]for t in parts(task)])for v in (left,right))
            result=exact(a.sum(1)>=2,b.sum(1)>=2)
            rec=dict(task=task,arm=PRIMARY,against=control,block=block,n=den,delta=float(dif.mean()),
                     sd=float(dif.std(ddof=1)),lo=float(lo),hi=float(hi),**result)
            for j,seed in enumerate(SEEDS):
                rec.update({k+"_"+str(seed):v for k,v in exact(a[:,j],b[:,j]).items()})
            out.append(rec)
    return out


def report_(verify=False):
    inputs=[RULE,CORRECTIONS,REGIME,FITS,OUTPUT,rawfile(TRANSFER),*[jobfile(TRANSFER,m)for m in JOBS]]
    if not unchanged():inputs.extend([assign_path(TRANSFER),*[result_path(TRANSFER,m)for m in JOBS]])
    spec=dict(code=sha(Path(__file__)),inputs={x.name:sha(x)for x in inputs},phase=TRANSFER,unchanged=unchanged(),
         metric="Answer directly supported by a verified verbatim passage. All assigned origins; not forecast skill.",
         exact="Matched discordance by training seed and per-origin majority; pooled counts, not an equal-task test.",
         intervals="Descriptive, shared circular time blocks, no multiplicity correction.")
    if verify:assert AUDIT.exists()
    if not AUDIT.exists():
        start=monotonic()
        protocol=read(RULE)["spec"]
        rows=cohort()
        z=arrays(rows)
        dates={t:data(t,TRANSFER)["dates"].tolist()for t in TASKS}
        estimates=[]
        for k in protocol["blocks"]:
            estimates.extend(compare(z,time_blocks(dates,CALENDAR,k,protocol["bootstrap"]),k))
        manifests={path:table(LESSONS/(path+".csv"),tab) for path,tab in [
            ("all_transfer",rows),("rates",rates(z)),("pairs",estimates)]}
        publish(AUDIT,dict(spec=spec,files=manifests,utc=utc(),seconds=monotonic()-start))
    record=read(AUDIT)
    assert record["spec"]==spec
    for k,h in record["files"].items():assert sha(LESSONS/(k+".csv"))==h
    return record["files"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    with enter("audit"):print(report_(args.verify))
