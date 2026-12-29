"""Check only existing training artifacts. Pure standard library, no torch, labels, or model calls."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from argparse import ArgumentParser
import csv
import json
import math

DEFAULT=Path(__file__).resolve().parents[3]/"runs_timecap_ttca"/(
    "timecap_event_evolve7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26")
TASKS=("weather_ny","weather_sf","weather_hs","finance_sp500","finance_nikkei",
       "healthcare_mortality","healthcare_positive")
SEEDS=(2022,2024,2026)
SECTIONS=("search_attribution/complete","search_attribution/text_audit/complete",
          "training_editions/results","search_result_choice/summary","search_result_choice/position/summary",
          "question_stability/complete","fresh_requests/result","fresh_requests/prediction_diagnostics/complete")
NEXT=("search_result_choice/position/reading/complete","dated_questions/report","shared_question/evaluation_done")
SOURCES={"training_editions/results":("inputs","second_bound.json"),
         "search_result_choice/summary":("inputs","second_frozen.json"),
         "question_stability/complete":("source","second_frozen.json"),
         "fresh_requests/result":("spec","assignments.json"),
         "fresh_requests/prediction_diagnostics/complete":("source","bound.json"),
         NEXT[0]:("spec","locked.json"),NEXT[1]:("frozen","fixed.json"),NEXT[2]:("source","predictions.json")}


def ensure(condition,context):
    if not condition:raise ValueError(str(context))


class ReadOnly:
    def __init__(self,root):
        self.root=root.resolve(strict=True)
        self.checked=set()

    def path(self,name):
        p=self.root/name
        ensure(p.resolve(strict=True)==p and self.root in p.parents and p.is_file(),name)
        return p

    def note(self,name):
        return json.loads(self.path(name+".json").read_text(encoding="utf-8"))

    def compare(self,name,expected):
        state=sha256()
        with self.path(name).open("rb")as f:
            for block in iter(lambda:f.read(1024*1024),b""):state.update(block)
        ensure(state.hexdigest()==expected,name)
        self.checked.add(str(name))

    def rows(self,name):
        ensure(name in self.checked,name)
        with self.path(name).open(encoding="utf-8")as f:return list(csv.DictReader(f))

    def tables(self,folder,files):
        ensure(files,folder)
        for key,checksum in files.items():
            ensure(Path(key).name==key,key)
            file=key if key.endswith(".csv")else key+".csv"
            self.compare(folder+"/"+file,checksum)


def means(files,folder,n):
    out={}
    rows=files.rows(folder+"/metrics.csv")
    for r in rows:
        key=r["task"],r["arm"]
        ensure(key not in out,key)
        out[key]=r
    equal={arm:row for (t,arm),row in out.items()if t=="equal7"}
    ensure(equal,folder)
    for arm,row in equal.items():
        sources=[out[t,arm]for t in TASKS]
        ensure(sum(int(x["n"])for x in sources)==n==int(row["n"]),arm)
        for k in ("f1","kappa","ba"):
            value=sum(float(x[k])for x in sources)/len(sources)
            ensure(math.isclose(value,float(row[k]),abs_tol=1.e-12),(folder,arm,k))
    return equal


def main_comparison(files):
    current=files.note("comparison/complete")
    frozen=files.note("frozen/complete")
    files.compare("protocol.json",current["design"])
    files.compare("frozen/complete.json",current["predictions"])
    ensure(not current["endpoint_answers"]and not frozen["paper_labels"]and not frozen["comparison_labels"],"labels")
    ensure(current["prior_training_only"]and not current["independent_replication"],"scope")
    ensure(current["missing"]==0 and current["reps"]==20000 and current["blocks"]==[8,4,16],"configuration")
    ensure(current["counts"]==dict(practice=107,later=114)and tuple(current["training_seeds"])==SEEDS,"sample")
    scores={}
    for phase,n in current["counts"].items():
        folder="comparison/"+phase
        receipt=files.note(folder+"/receipt")
        manifest=dict(current["files"][phase])
        files.compare(folder+"/receipt.json",manifest.pop("receipt.json"))
        ensure(manifest==receipt["files"]and current["predictions"]==receipt["frozen"],phase)
        files.tables(folder,receipt["files"])
        for t in TASKS:files.compare(f"frozen/{phase}_{t}.npz",frozen["outputs"][phase][t])
        scores[phase]=means(files,folder,n)
    factor=files.note("topic_factor/analysis/complete")
    files.compare("topic_factor/frozen.json",factor["predictions"])
    for t in TASKS:files.compare("topic_factor/"+t+".npz",files.note("topic_factor/frozen")["files"][t])
    files.tables("topic_factor/analysis",factor["files"])
    other=means(files,"topic_factor/analysis",114)
    all_=scores["later"]
    for arm,r in other.items():
        if arm in all_:
            for k in ("f1","kappa","ba","f1_sd"):
                ensure(math.isclose(float(all_[arm][k]),float(r[k]),abs_tol=1.e-12),(arm,k))
    combined={**all_,**other}
    ensure(len(combined)==54,len(combined))
    return {k:round(100*float(combined[k]["f1"]),4)for k in ("regular","auto","historical","cold","topic","terms","impact")}

def lineage(files):
    book=files.note("dated_questions/data")
    files.compare("dated_questions/plan.json",book["contract"])
    files.compare("dated_questions/preflight.json",files.note("dated_questions/plan")["spec"]["check"])
    files.compare("dated_questions/availability.csv",book["proof"])
    cases=files.rows("dated_questions/availability.csv")
    seen=set()
    for r in cases:
        value=book["slots"][r["id"]]
        ensure(value["last"]<value["cut"]and value["history"]==r["history"],r["id"])
        kept=book["sets"][r["history"]]
        ensure(len(kept["durable"])==len(kept["random"])==int(r["consistent"]),r["id"])
        ensure(set(kept["durable"]+kept["random"])<=set(kept["all"]),r["id"])
        ensure(int(r["complete"])==len(kept["all"])and int(r["retrospective_impact_excluded"])==22,r["id"])
        seen.add(r["id"])
    ensure(len(cases)==len(seen)==107,"chronology")
    files.compare("dated_questions/preflight.csv",files.note("dated_questions/preflight")["report"])
    pre=files.rows("dated_questions/preflight.csv")
    ensure(len(pre)==7 and {r["task"]for r in pre}==set(TASKS),"preflight coverage")
    ensure(all(row["use_outcome"]=="False"for row in pre),"outcome supervision")
    return dict(Counter(r["complete"]for r in cases))


def check_panel(files,name,n_arms):
    rows=files.rows(name+"/outcomes.csv")
    seen={(x["task"],x["id"],int(x["seed"]),x["arm"])for x in rows}
    ensure(len(rows)==len(seen)==107*len(SEEDS)*n_arms,(name,len(rows),len(seen)))
    ensure({t for t,_,_,_ in seen}==set(TASKS),name)
    controls={(t,i,s)for t,i,s,_ in seen}
    ensure(len(controls)==107*len(SEEDS)and {s for _,_,s in controls}==set(SEEDS),name)
    ensure(len({(t,i)for t,i,_ in controls})==107,name)
    buckets=Counter(g for _,_,_,g in seen)
    ensure(len(buckets)==n_arms and min(buckets.values())==len(controls),name)
    for r in rows:
        ensure(bool(r["value"])==(r["task"]=="weather_ny"),(name,"scope"))
        ensure((r["fallback"]=="True")== (not r["article"]),name)
        if r["fallback"]=="True":ensure(r["accepted"]=="False",name)


def check_backstop(files):
    folder="shared_question/fallback"
    record=files.note(folder+"/report")
    ensure(record["labels"] is False,folder)
    files.compare(folder+"/design.json",record["spec"]["plan"])
    files.compare("shared_question/evaluation_done.json",record["spec"]["source"])
    files.tables(folder,record["files"])
    cases=files.rows(folder+"/outcomes.csv")
    rows={(v["id"],v["seed"],v["arm"],v["mode"]):v for v in cases}
    ensure(len(rows)==len(cases)==107*len(SEEDS)*9,folder)
    rescued=0
    for (uid,b,g,m),v in rows.items():
        if m=="assigned":continue
        ensure(m=="retry" and g!="auto",folder)
        actual=rows[uid,b,g,"assigned"]
        bad=actual["malformed"]=="True"
        expected=rows[uid,b,"auto","assigned"]if bad else actual
        ensure((v["rescued"]=="True")==bad,(g,m))
        for field in ("article","passage","source","value","gated","accepted","fallback"):
            ensure(v[field]==expected[field],(uid,b,g,field))
        rescued+=int(bad)
    return rescued


def validate(root,stage):
    files=ReadOnly(root)
    f1=main_comparison(files)
    counts=lineage(files)
    for item in SECTIONS+NEXT[:stage]:
        folder=item.rsplit("/",1)[0]
        receipt=files.note(item)
        files.tables(folder,receipt["files"])
        if item in SOURCES:
            key,payload=SOURCES[item]
            files.compare(folder+"/"+payload,receipt[key])
    files.compare("comparison/complete.json",files.note("search_attribution/complete")["signed"])
    check_panel(files,"fresh_requests",18)
    for item,n in zip(NEXT[:stage],(28,5,5)):check_panel(files,item.rsplit("/",1)[0],n)
    if stage>=3:
        meta=files.note("shared_question/credit")
        files.compare("shared_question/directions.csv",meta["details"])
        tasks={int(x["position"]):x["task"]for x in files.rows("shared_question/directions.csv")}
        ensure(len(tasks)==73,"shared verification")
        for h,removed in meta["exchange"].items():
            available=files.note("dated_questions/data")["sets"][h]["all"]
            ensure(set(removed["target"]+removed["sham"])<=set(available),h)
            ensure(Counter(tasks[i]for i in removed["target"])==Counter(tasks[i]for i in removed["sham"]),h)
    rescued=check_backstop(files)if stage>=4 else None
    return dict(verified_files=len(files.checked),training_f1_percent=f1,chronology=counts,rescued=rescued,
                supplements=stage,scope="Existing training records only. No label lookup or scoring.")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--root",type=Path,default=DEFAULT)
    options=("timing","ordering","calendar","shared","fallback")
    cli.add_argument("--through",choices=options,default="fallback")
    arg=cli.parse_args()
    print(json.dumps(validate(arg.root,options.index(arg.through))))
