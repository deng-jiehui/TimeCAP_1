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
    quality="shared_question/format"
    summary=files.note(quality+"/manifest")
    files.tables(quality,summary["files"])
    labels=files.rows(quality+"/markers.csv")
    ensure(summary["labels"] is False and len(labels)==107*3*5,quality)
    ensure(Counter(v["status"]for v in labels)==summary["totals"],quality)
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


def check_decisions(files):
    folder="shared_question/initiative"
    note=files.note(folder+"/results")
    ensure(note["forecast_labels"] is False,folder)
    for key,payload in (("actions","actions.json"),("weights","feedback.json"),("contract","evaluation.json")):
        files.compare(folder+"/"+payload,note["spec"][key])
    files.compare("shared_question/fallback/report.json",note["spec"]["support"])
    files.compare("shared_question/second/matched.json",note["spec"]["primary"])
    inputs=files.note("shared_question/second/matched")
    actions=files.note(folder+"/actions")
    evidence=files.note(folder+"/feedback")
    ensure(actions["utc"]<=inputs["utc"],"decision time")
    files.compare(folder+"/feedback.csv",evidence["table"])
    files.compare(folder+"/decisions.csv",actions["table"])
    files.tables(folder,note["files"])
    first=files.rows(folder+"/feedback.csv")
    ensure(len(first)==107 and all(sum(int(v[k])for k in ("tied","positive","negative"))==3 for v in first),folder)
    history={v["id"]:int(v["resolved"])for v in first}
    choices={(q["id"],q["seed"],q["arm"],q["policy"]):q for q in actions["actions"]}
    ensure(len(choices)==len(actions["actions"])==107*3*4*2,folder)
    audit=files.rows(folder+"/outcomes.csv")
    applied={(q["id"],int(q["seed"]),q["arm"],q["mode"]):q for q in audit}
    ensure(len(applied)==len(audit)==107*3*13,folder)
    counts=Counter()
    for (uid,b,g,m),r in choices.items():
        ensure(r["latest"]<r["cut"],(uid,"leakage"))
        ensure(r["visible"]==sum(t<r["cut"]for t in history.values()),(uid,"history"))
        if r["neighbor"]:
            ensure(history[r["neighbor"]]==r["resolved"]<r["cut"],(uid,"neighbor"))
        ensure((r["action"]=="author")== (r["credit"]>0),uid)
        chosen=applied[uid,b,g,m]
        ensure(chosen["action"]==r["action"],(uid,"logged choice"))
        if r["action"]=="stop":
            ensure(not chosen["article"],(uid,"stop"))
        else:
            source=applied[uid,b,"auto","automatic"]if r["action"]=="auto"else applied[uid,b,g,"always"]
            for field in ("accepted","article","passage","value","gated","source"):
                ensure(chosen[field]==source[field],(uid,b,g,m,field))
        counts[r["action"]]+=1
    return dict(counts)


def check_omission(files):
    root="shared_question/initiative"
    folder=root+"/concentration"
    final=files.note(folder+"/observed")
    setup=files.note(folder+"/design_check")
    files.compare(folder+"/design_check.json",final["spec"]["check"])
    files.compare(root+"/results.json",final["spec"]["results"])
    files.compare(root+"/actions.json",setup["spec"]["decisions"])
    files.compare(root+"/feedback.json",setup["spec"]["credit"])
    files.compare("shared_question/second/matched.json",setup["spec"]["documents"])
    files.tables(folder,setup["files"])
    files.compare(folder+"/observed.csv",final["file"])
    all_rows=files.rows(folder+"/assignments.csv")
    counted=files.rows(folder+"/observed.csv")
    deployed={(q["mode"],q["arm"],q["id"],q["seed"]):q for q in files.rows(root+"/outcomes.csv")}
    ensure(len(all_rows)==107*3*4*2 and len(counted)==40,folder)
    for r in all_rows:
        key=(r["mode"],r["arm"],r["id"],r["seed"])
        x=deployed[key]
        ensure((x["action"]=="author")==(r["adopted"]=="True"),key)
        ensure((x["article"],x["passage"])==(r["article"],r["passage"]),key)
        if r["neighbor"]:
            ensure(r["neighbor"]!=r["alternative"] and float(r["similarity_gap"])>=0,key)
    checks=files.rows(folder+"/totals.csv")
    ensure(len(checks)==10,folder)
    for v in checks:
        group=[r for r in all_rows if r["mode"]==v["mode"] and v["arm"]in(r["arm"],"pooled")]
        used=[r for r in group if r["adopted"]=="True"]
        ensure(len(group)==int(v["rows"])and len(used)==int(v["adopted"]),folder)
        ensure(len(set(r["id"]for r in used))==int(v["origins"]),folder)
        ensure(sum(r["alternative_positive"]=="True"for r in used)==int(v["supported_again"]),folder)
        for part in ("repeat_article","next_positive"):
            sub=[x for x in counted if (x["mode"],x["arm"],x["grouping"])==(v["mode"],v["arm"],part)]
            ensure(len(sub)==2 and sum(int(x["decisions"])for x in sub)==len(used),folder)
    return len(all_rows)


def check_delegation(files):
    folder="shared_question/delegation"
    completion=files.note(folder+"/complete")
    ensure(completion["labels"] is False,folder)
    spec=completion["spec"]
    for field,name in (("protocol","evaluation"),("actions","actions"),("inputs","read/need")):
        files.compare(folder+"/"+name+".json",spec[field])
    files.compare("shared_question/fallback/report.json",spec["anchors"])
    for k,v in spec["answers"].items():
        files.compare(folder+"/read/"+k+".json",v)
    files.tables(folder,completion["files"])
    plan=files.note(folder+"/evaluation")["spec"]
    files.compare(folder+"/credited.json",plan["pairs"])
    files.compare(folder+"/protocol.json",plan["inputs"])
    files.compare("shared_question/initiative/feedback.json",files.note(folder+"/protocol")["spec"]["feedback"])
    design=files.note(folder+"/credited")
    files.compare(folder+"/schedule.csv",design["table"])
    times=design["spec"]["slots"]
    experience=files.note("shared_question/initiative/feedback")["observations"]
    ensure(len(times)==107 and len(experience)==107,folder)
    for uid, x in times.items():
        eligible=[r for r in experience if r["end"]<x["cut"]]
        pool=design["spec"]["groups"][x["history"]]
        ensure(len(eligible)==x["available"] and x["latest"]<x["cut"],uid)
        ensure(set(pool["ids"])=={r["id"] for r in eligible if any(r["credit"])},uid)
        signs={(r["id"],key):v for r in eligible for key,v in
                zip(("cold","alternative","explore"),r["credit"])if v}
        pairs=pool["comparisons"]
        ensure(len(pairs)==len(signs) and signs=={(r["id"],r["lead"]):r["paired"] for r in pairs},uid)
        ensure(Counter((r["task"],r["paired"])for r in pairs)==
               Counter((r["task"],r["shuffled"])for r in pairs),uid)
    actions=files.note(folder+"/actions")
    files.compare(folder+"/written.json",actions["spec"]["proposals"])
    files.compare(folder+"/trained.json",files.note(folder+"/written")["spec"]["training"])
    ensure(actions["utc"]<=files.note(folder+"/read/need")["utc"],folder)
    ensure(not actions["spec"]["label_use"] and len(actions["records"])==749,folder)
    assignments={(r["id"],r["route"]):r for r in actions["records"]}
    rows=files.rows(folder+"/outcomes.csv")
    panel={(r["id"],r["seed"],r["arm"]):r for r in rows}
    ensure(len(rows)==len(panel)==107*len(SEEDS)*len(plan["planned"]),folder)
    modes=Counter()
    for (uid,b,g),r in panel.items():
        a=panel[uid,b,"auto"]
        ensure(uid in times and int(b)in SEEDS and g in plan["planned"],folder)
        ensure((r["fallback"]=="True")== (not r["article"]),uid)
        ensure(int(r["accepted"]=="True")-int(a["accepted"]=="True")==
               int(r["agent_only"]=="True")-int(r["automatic_only"]=="True"),uid)
        if g in ("auto","target"):continue
        v=assignments[uid,g if g=="initial" else g+"_"+b]
        ensure((r["requested"],r["article"],r["passage"])==(v["requested"],v["uid"],v["checksum"]),uid)
        ensure(v["cut"]==times[uid]["cut"] and (not v["uid"] or v["published"]<=v["cut"]),uid)
        if r["requested"]in ("invalid","delegate"):
            ensure(all(r[k]==a[k]for k in ("article","passage","accepted")),uid)
        if r["requested"]=="stop":ensure(not r["article"],uid)
        if g=="paired":modes[r["requested"]]+=1
    checks=files.rows(folder+"/metrics.csv")
    for v in checks:
        if v["task"]!="equal7":continue
        same=[q for q in checks if q["arm"]==v["arm"] and q["task"] in TASKS]
        ensure(len(same)==7 and sum(int(x["n"])for x in same)==107,folder)
        for k in ("custom","accepted","automatic_only","agent_only"):
            ensure(math.isclose(sum(float(x[k])for x in same)/7,float(v[k]),abs_tol=1.e-12),k)
    return dict(modes)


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
    choices=check_decisions(files)if stage>=5 else None
    omission=check_omission(files)if stage>=6 else None
    direct=check_delegation(files)if stage>=7 else None
    return dict(actions=choices,verified_files=len(files.checked),training_f1_percent=f1,chronology=counts,
                rescued=rescued,inspected=omission,paired_choices=direct,
                supplements=stage,scope="Existing training records only. No label lookup or scoring.")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--root",type=Path,default=DEFAULT)
    options=("timing","ordering","calendar","shared","fallback","initiative","omission","delegation")
    cli.add_argument("--through",choices=options,default="initiative")
    arg=cli.parse_args()
    print(json.dumps(validate(arg.root,options.index(arg.through))))
