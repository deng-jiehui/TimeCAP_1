"""A verification benchmark, not a classification or causal estimate for TimeCAP."""
from citation import *
from scores import correct_test,time_blocks
from study_config import CLOCK as PERIODS
from check_free import BLOCKS,REPS

DETAILS=RUN_DIR/"pairs.csv"
SUMMARY=RUN_DIR/"summary.csv"


def uncertainty(results):
    # Resample full practice calendars, then project onto eligible pairs. Shared dates remain paired.
    dates={t:[str(view(t)["dates"][i]) for i in points(t,"practice")] for t in TASKS}
    positions={(t,str(view(t)["ids"][i])):j for t in TASKS for j,i in enumerate(points(t,"practice"))}
    output=[]
    for b in BLOCKS:
        calendar=time_blocks(dates,PERIODS,b,REPS)
        weights=np.stack([calendar[r["task"]][:,positions[r["task"],r["id"]]] for r in results],axis=-1)
        for task in (*TASKS,"pooled"):
            mask=[j for j,r in enumerate(results) if task=="pooled" or r["task"]==task]
            local=weights[:,mask].astype(float)
            local=local[local.sum(-1)>0]
            local/=local.sum(-1,keepdims=True)
            for method in ("verified","offered","both"):
                def decisions(k):
                    return np.array([float(results[j][k+"_full"] and not results[j][k+"_single"]) for j in mask])
                gaps=local@(decisions(method)-decisions("direct"))
                lo,hi=np.quantile(gaps[1:],[.025,.975])
                output.append(dict(task=task,method=method,block=b,delta=gaps[0],lo=lo,hi=hi,valid=len(gaps)-1))
    return output


def verify_claim(reply,field,visible_text):
    span=reply.strip(" \n\"'\x60“”")
    if not span or span=="MISSING":return False,"abstained"
    if span not in visible_text:return False,"not_verbatim"
    if field not in span:return False,"field_absent"
    # Inspect only the quoted clause. Do not use the hidden answer pair or its numerical values.
    values=span.partition(field)[2]
    first=re.split(r"(?:[,;\n]|\.(?:\s|$))",values,maxsplit=1)[0]
    digits=re.findall(r"(?<![A-Za-z0-9_])"+NUMBER,first)
    if len(digits)<2:return False,"not_two_values"
    return True,"present"


def check():
    v=read(EVALUATED)
    assert v["calls"]==sha(RECEIPT) and v["summary"]==sha(SUMMARY) and v["details"]==sha(DETAILS)
    assert v["uncertainty"]==sha(RUN_DIR/"paired.csv")
    assert read(RECEIPT)["plan"]==sha(PLAN)
    for name,h in read(RECEIPT)["files"].items():assert sha(DB.parent/name)==h
    return v


def report():
    rows=register()
    if EVALUATED.is_file():return check()
    start=monotonic()
    docs=read(RECEIPT)
    assert docs["plan"]==sha(PLAN)
    replies={}
    for name,h in docs["files"].items():
        assert sha(DB.parent/name)==h
        t,mode=Path(name).stem.rsplit("_",1)
        for r in read(DB.parent/name)["rows"]:
            replies[t,r["id"],r["flag"],mode]=r["answer"]
    results=[]
    for v in rows:
        entry={k:v[k] for k in ("task","id","source","uid","field","quote")}
        for flag in FLAGS:
            prob=replies[v["task"],v["id"],flag,"verdict"]
            text=replies[v["task"],v["id"],flag,"citation"]
            seen=visible(v,flag)
            entry["direct_"+flag]=int(np.argmax(prob)==0)
            entry["belief_"+flag]=float(prob[0])
            entry["quote_"+flag]=text
            entry["offered_"+flag]=int(text.strip().strip(".").upper()!="MISSING")
            passed,why=verify_claim(text,v["field"],seen)
            entry["verified_"+flag]=int(passed)
            entry["reason_"+flag]=why
            entry["exact_"+flag]=int(v["quote"] in text)
            entry["both_"+flag]=int(passed and np.argmax(prob)==0)
        results.append(entry)
    summary=[]
    for task in (*TASKS,"pooled"):
        group=[r for r in results if task=="pooled" or task==r["task"]]
        for k in ("direct","offered","verified","both"):
            full=np.array([bool(r[k+"_full"]) for r in group])
            partial=np.array([bool(r[k+"_single"]) for r in group])
            ref=np.array([bool(r["direct_full"] and not r["direct_single"]) for r in group])
            ok=full&~partial
            summary.append(dict(task=task,method=k,n=len(group),complete_accepted=int(full.sum()),
               incomplete_accepted=int(partial.sum()),complete_missed=int((~full).sum()),
               correct_both=int(ok.sum()),same_answer=int((full==partial).sum()),
               complete_rate=float(full.mean()),false_accept_rate=float(partial.mean()),
               paired_accuracy=float(ok.mean()),**correct_test(ok,ref)))
    output=next(r for r in summary if r["task"]=="pooled" and r["method"]=="verified")
    invalid=sum(r["verified_full"] and not r["exact_full"] for r in results)
    diagnostic=dict(Counter(r["reason_single"] for r in results))
    publish(EVALUATED,dict(calls=sha(RECEIPT),summary=table(SUMMARY,summary),details=table(DETAILS,results),
        uncertainty=table(RUN_DIR/"paired.csv",uncertainty(results)),replicates=REPS,blocks=BLOCKS,
        seconds=monotonic()-start,n=len(rows),verified=output,partial=diagnostic,utc=utc(),
        accepted_without_exact_pair=invalid,claim="Controlled earlier-value deletion. No forecast labels or F1."))
    return check()


def test():
    good="temp value -1.23 to 4.52, other 15.2 to 17.9"
    cut="temp value 4.52, other 15.2 to 17.9"
    assert verify_claim("temp value -1.23 to 4.52","temp value",good)[0]
    assert not verify_claim("temp value -1.23 to 4.52","temp value",cut)[0]
    assert not verify_claim(cut,"temp value",cut)[0]
    assert not verify_claim("MISSING","temp value",good)[0]
    assert not verify_claim("other 15.2 to 17.9","temp value",good)[0]
    assert verify_claim("mark 1.1% to 7.6%","mark","mark 1.1% to 7.6%.")[0]
    rows=records()
    for v in rows:
        assert verify_claim(v["quote"],v["field"],visible(v,"full"))[0]
        assert not verify_claim(v["quote"],v["field"],visible(v,"single"))[0]
    print("checks",len(rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action",choices=("test","report","verify"))
    a=p.parse_args()
    if a.action=="test":test()
    elif a.action=="report":print(report())
    else:print(check())
