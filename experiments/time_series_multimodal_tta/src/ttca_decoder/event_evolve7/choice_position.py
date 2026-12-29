"""Training diagnostic. Hold the questions and candidate contents fixed and move every heading."""
import open_reports as op
from choice_train import *

ROT=SEARCH/"position"
TERMS=ROT/"plan.json"
COMPLETED=ROT/"summary.json"
VARIANTS=(None,*SEEDS)


def rotate(menu):
    # Deterministic half rotation is a derangement for every non-empty candidate list, including skip.
    n=len(menu)
    assert n==0 or n>=2
    i=n//2
    values=menu[i:]+menu[:i]
    assert not any(a["uid"]==b["uid"]for a,b in zip(menu,values,strict=True))
    return values


def align(menu,other,prob):
    assert len(menu)==len(other)==len(prob)
    p={x["uid"]:q for x,q in zip(other,prob,strict=True)}
    assert len(p)==len(menu)
    return np.array([p[x["uid"]]for x in menu])


def shifted_page(s,policy):
    assert s==B
    return ROT/(s+"_"+policy+".json")


def move(s,seed=None):
    assert s==B
    result=[]
    for old in offered(s,seed):
        menu=rotate(old["menu"])
        a=dict(old,menu=menu)
        a["message"]=digest(act_context(a))if menu else ""
        assert not menu or a["message"]!=old["message"]
        result.append(a)
    return result


@lru_cache(maxsize=2)
def agreement(create=False):
    registered()
    for b in SEEDS:weights_for(b)
    dest=page_file(B,COLD_CHOICE)
    settings=dict(plan=sha(LAW),code=sha(Path(__file__)),source=sha(QUERIES),stage=B,trained=sha(READY),
         reference=sha(dest),seeds=list(SEEDS),actions=list(MODEL_NAMES),model=REVISION,limit=LIMIT,
         controls="Same question, shuffled headings, publication times, one possible opening. Shift all options "
          "by floor(n/2) places to the left, including skip. Keep letter labels in place. No reading or outcomes.",
         evaluation="Agreement of first choices by document ID (including skip), vs repeated position letter "
          "and identical metadata. Report missing menus separately. All assigned training origins. "
          "Collapse by training origin before paired time resampling. Do not select a policy from the results.")
    if not TERMS.exists():
        assert create
        ROT.mkdir(parents=True,exist_ok=True)
        publish(TERMS,dict(spec=settings,utc=utc()))
    assert read(TERMS)["spec"]==settings
    return settings


def run_shift(seed,physical=None):
    agreement()
    assert seed in VARIANTS
    # Use the same Qwen reader and launcher. On ustc physical RTX 3090 0/1 correspond to visible 2/3.
    tag=COLD_CHOICE if seed is None else identifier(TRAINED_CHOICE,seed)
    assert page_file(B,tag).exists()
    if not shifted_page(B,tag).exists():
        assert physical in (0,1)
    with patch.multiple(op,offered=move,page_file=shifted_page):
        return op.open_results(B,seed,physical)


def dry_():
    n=0
    for original,shift in zip(offered(B),move(B),strict=True):
        if not original["menu"]:continue
        menu=original["menu"]
        old=np.arange(len(menu),dtype=float)
        new=align(shift["menu"],menu,old)
        assert np.array_equal(align(menu,shift["menu"],new),old)
        assert (old!=new).all()
        assert all(original[k]==shift[k]for k in original if k not in ("menu","message"))
        n+=1
    return n


def summarize_rows(seed):
    base=open_results(B,seed)
    later=run_shift(seed)
    tag=COLD_CHOICE if seed is None else identifier(TRAINED_CHOICE,seed)
    p=read(page_file(B,tag))["scores"]
    q=read(shifted_page(B,tag))["scores"]
    rows=[]
    for a,c in zip(base,later,strict=True):
        assert all(a[k]==c[k]for k in ("task","i","id","query","route"))
        assert c["menu"]==rotate(a["menu"])
        row=dict(task=a["task"],id=a["id"],i=a["i"],route=a["route"],seed=seed,
             n=len(a["menu"]),first=a["letter"],second=c["letter"],duplicate=False,
             same_id=None,same_position=None,same_name=None,both_skipped=None,skip_flip=None,total_variation=None)
        if a["menu"]:
            x,y=a["chosen"],c["chosen"]
            pa=np.asarray(p[a["key"]])
            pc=align(a["menu"],c["menu"],q[c["key"]])
            assert np.isclose(pc.sum(),1.)
            row.update(duplicate=len({m["name"]for m in a["menu"]})<len(a["menu"]),same_id=x["uid"]==y["uid"],
                     same_name=x["name"]==y["name"],same_position=a["letter"]==c["letter"],
                     both_skipped=not x["uid"]and not y["uid"],skip_flip=bool(x["uid"])!=bool(y["uid"]),
                     total_variation=float(np.abs(pa-pc).sum()/2))
            assert not (row["same_id"]and row["same_position"])
        else:assert a["decision"]==c["decision"]==NA
        rows.append(row)
    return rows


def contrasts(rows,reps=20000):
    from scores import time_blocks
    from study_config import CLOCK as CALENDAR
    from scipy.stats import binomtest
    index_={(r["seed"],r["id"],r["route"]):r for r in rows}
    assert len(index_)==len(rows)
    dates={t:data(t,B)["dates"].tolist()for t in TASKS}
    # One value for each component, training seed, query author, task and time. Retain empty assignments.
    source={}
    for t in TASKS:
        for m in MODEL_NAMES:
            mat=np.zeros((len(dates[t]),len(SEEDS),5))
            for j,b in enumerate(SEEDS):
                route=m if m in ("auto",BASIC)else new_tag(m,b)
                for i,u in enumerate(data(t,B)["ids"]):
                    orig=index_[None,str(u),route]
                    alt=index_[b,str(u),route]
                    assert orig["n"]==alt["n"]and i==alt["i"]==orig["i"]
                    if orig["n"]:
                        mat[i,j]=[1,orig["same_id"],alt["same_id"],orig["same_position"],alt["same_position"]]
            source[t,m]=mat
    output=[]
    for block in (8,4,16):
        ww=time_blocks(dates,CALENDAR,block,reps)
        for m in MODEL_NAMES:
            by_seed=np.concatenate([source[t,m]for t in TASKS])
            sample=sum(ww[t]@source[t,m].mean(1)for t in TASKS)
            np.testing.assert_allclose(sample[0],by_seed.mean(1).sum(0))
            assert np.all(sample[:,0]>0)
            relative=sample[:,1:5]/sample[:,:1]
            delta=relative[:,1]-relative[:,0]
            lower,upper=np.quantile(delta[1:],[.025,.975])
            each=by_seed.sum(0)
            row=dict(query=m,block=block,n=len(by_seed),menus=float(sample[0,0]),preview=float(relative[0,0]),
                  trained=float(relative[0,1]),preview_position=float(relative[0,2]),trained_position=float(relative[0,3]),
                  difference=float(delta[0]),low=float(lower),high=float(upper),
                  sd=float(((each[:,2]-each[:,1])/each[:,0]).std(ddof=1)))
            for j,b in enumerate(SEEDS):
                d=by_seed[:,j,2]-by_seed[:,j,1]
                up,down=int((d>0).sum()),int((d<0).sum())
                row.update({f"n_{b}":int(each[j,0]),f"gain_{b}":up,f"loss_{b}":down,
                            f"p_{b}":float(binomtest(up,up+down).pvalue)if up+down else 1.})
            output.append(row)
    return output


def source_sigs():
    agreement()
    tags=[COLD_CHOICE]+[identifier(TRAINED_CHOICE,b)for b in SEEDS]
    return dict(terms=sha(TERMS),pages={k:[sha(fn(B,k))for fn in (page_file,shifted_page)]for k in tags})


def report_shift(verify=False):
    if verify:assert COMPLETED.exists()
    spec=source_sigs()
    if not COMPLETED.exists():
        start=monotonic()
        rows=[r for b in VARIANTS for r in summarize_rows(b)]
        stats_=contrasts(rows)
        files={k:table(ROT/(k+".csv"),v)for k,v in (("positions",rows),("paired",stats_))}
        publish(COMPLETED,dict(spec=spec,files=files,seconds=monotonic()-start,utc=utc(),
             units="All 107 training origins, 3 seeds and 4 query authors. Conditional agreement among displayed "
                "menus. Include no decision as missing by design only when the query is unavailable. Same "
                "article includes skipping twice. No labels and no claim about forecasting quality."))
    z=read(COMPLETED)
    assert z["spec"]==spec
    for k,h in z["files"].items():assert sha(ROT/(k+".csv"))==h
    return z["utc"]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("dry","register","shift","report","verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    p.add_argument("--seed",type=int,choices=SEEDS)
    args=p.parse_args()
    with lock_("position_"+(str(args.seed)if args.mode=="shift"else "register")):
        if args.mode=="dry":print(dry_())
        elif args.mode=="register":print(agreement(True)["seeds"])
        elif args.mode=="shift":print(Counter(r["decision"]for r in run_shift(args.seed,args.physical)))
        else:print(report_shift(args.mode=="verify"))
