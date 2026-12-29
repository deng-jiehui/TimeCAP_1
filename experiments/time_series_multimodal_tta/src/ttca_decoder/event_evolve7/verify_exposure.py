"""Validate the historical text-exposure audit and the correction experiment offline."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import math
import re
from verify_package import DEFAULT, ReadOnly, ensure, SEEDS, TASKS, validate

QUOTE = "shared_question/quotation_history"
TRAIN = QUOTE+"/training"
PATCH = QUOTE+"/repeated_credit"


def records(files, folder, stamp):
    info = files.note(folder+"/"+stamp)
    files.tables(folder,info["files"])
    return info


def panel(files,folder):
    rows = files.rows(folder+"/outcomes.csv")
    by = {(r["arm"],r["mode"],r["id"],int(r["seed"])):r for r in rows}
    ensure(len(by)==len(rows)==16*len(SEEDS)*107,folder)
    auto = {(uid,b):x for (g,m,uid,b),x in by.items() if g=="auto" and m=="automatic"}
    arms = set((g,m) for g,m,_,_ in by)
    ensure(len(arms)==16 and len(auto)==321,folder)
    ensure({t["task"] for t in auto.values()}==set(TASKS),folder)
    for (g,m,uid,b),r in by.items():
        ensure(b in SEEDS and (uid,b) in auto,uid)
        ref = auto[uid,b]
        ensure(r["task"]==ref["task"] and r["cut"]==ref["cut"],uid)
        supported = r["raw_support"]=="True"
        prior = r["previously_read"]=="True"
        fresh = r["accepted"]=="True"
        ensure(supported==bool(r["excerpt"]) and int(supported)==int(prior)+int(fresh),uid)
        ensure(r["previously_cited"]!="True" or prior,uid)
        ensure((r["new_only"]=="True")== (fresh and ref["accepted"]!="True"),uid)
        ensure((r["auto_only"]=="True")== (not fresh and ref["accepted"]=="True"),uid)
    metrics = files.rows(folder+"/metrics.csv")
    for g,m in arms:
        subset = [r for r in metrics if r["arm"]==g and r["mode"]==m]
        data = {t["task"]:t for t in subset}
        ensure(len(data)==len(subset)==9 and int(data["equal7"]["n"])==107,(g,m))
        for k in ("raw_support","previously_read","accepted"):
            for t in TASKS:
                selected = [by[g,m,i,b][k]=="True" for (i,b),a in auto.items() if a["task"]==t]
                ensure(len(selected)==int(data[t]["n"])*len(SEEDS),t)
                ensure(math.isclose(sum(selected)/len(selected),float(data[t][k]),abs_tol=1e-12),t)
            average = sum(float(data[t][k]) for t in TASKS)/len(TASKS)
            ensure(math.isclose(average,float(data["equal7"][k]),abs_tol=1e-12),(g,m,k))
    return by


def exposure(files):
    current = records(files,QUOTE,"complete")
    for target,k in (("shared_question/initiative/results","memory"),("shared_question/delegation/complete","direct"),
                  ("shared_question/second/matched","first"),("shared_question/delegation/read/need","second")):
        files.compare(target+".json",current["spec"][k])
    ensure(not current["spec"]["outcomes"] and not current["spec"]["tuning"],QUOTE)
    base = panel(files,QUOTE)
    audit = records(files,TRAIN,"inventory")
    ensure(not audit["spec"]["outcomes"],TRAIN)
    files.compare("shared_question/initiative/feedback.json",audit["spec"]["credit"])
    files.compare("shared_question/initiative/first/need.json",audit["spec"]["first"])
    comparisons = files.rows(TRAIN+"/comparisons.csv")
    before = {(x["id"],x["route"]):x for x in comparisons}
    ensure(len(before)==len(comparisons)==321,TRAIN)
    for r in before.values():
        for left,right,k in (("raw_query","raw_auto","raw"),("fresh_query","fresh_auto","exploration")):
            ensure(int(r[k])==int(r[left]=="True")-int(r[right]=="True"),r["id"])
    return base,before


def forecast_identity(files,panel_rows):
    """Join the correction panel to existing prediction inputs only. No outcomes or new forecasts."""
    results = files.note("shared_question/evaluation_done")
    files.compare("shared_question/predictions.json",results["source"])
    predictions = files.note("shared_question/predictions")["rows"]
    permitted = {x["task"] for x in predictions if x["p"]}
    ensure(permitted=={"weather_ny"},"scope of prior forecasts")
    saved = {}
    for x in predictions:
        if not x["p"]:
            continue
        key = (x["id"],x["seed"],x["article"],x["passage"])
        p = tuple(x["p"])
        ensure(len(p)==2 and math.isclose(sum(p),1.) and min(p)>=0,key)
        ensure(saved.setdefault(key,p)==p,("inconsistent duplicate",key))
    stored = {}
    for (g,m,i,b),r in panel_rows.items():
        if r["task"] not in permitted:
            continue
        key = i,b,r["article"],r["passage"]
        ensure(key in saved,("missing forecast",key))
        stored.setdefault((g,m),{})[i,b] = saved[key]
    auto = ("auto","automatic")
    positions = sorted({i for i,b in stored[auto]})
    ensure(len(stored)==16 and len(positions)==24 and len(stored[auto])==72,"matched forecasts")
    def compare(left,right):
        a,c = stored[left],stored[right]
        ensure(set(a)==set(c)==set(stored[auto]),(left,right))
        def classes(x):
            return {k:int(p[1]>p[0]) for k,p in x.items()}
        def majority(z,i):
            return sum(z[i,b] for b in SEEDS)>1
        x,y = classes(a),classes(c)
        return dict(probabilities=sum(a[k]!=c[k] for k in a),individual=sum(x[k]!=y[k] for k in a),
              votes=sum(majority(x,i)!=majority(y,i) for i in positions))
    arms = (("unused","actual"),("matched","actual"),("paired","actual"))
    changes = {g:compare((g,m),auto) for g,m in arms}
    previous = [compare(k,auto) for k in stored if k not in (*arms,auto)]
    return dict(positions=len(positions),assigned=len(stored[auto]),versus_auto=changes,
        corrected_vs_random=compare(arms[0],arms[1]),memory_groups=len(previous),
        max_memory_class_changes=max(z["individual"] for z in previous))


def amended(files,base,training):
    results = records(files,PATCH,"complete")
    ensure(results["outcomes_used"] is False,PATCH)
    files.compare(QUOTE+"/complete.json",results["spec"]["archive"])
    for k,name in (("definition","evaluation"),("actions","locked"),("setup","read/need")):
        files.compare(PATCH+"/"+name+".json",results["spec"][k])
    for j,h in zip(("score","quote"),results["spec"]["verification"]):
        files.compare(PATCH+"/read/"+j+".json",h)
    design = files.note(PATCH+"/evaluation")["spec"]
    for k,name in (("proposals","assigned_memory"),("training","setup"),("algorithm","protocol")):
        files.compare(PATCH+"/"+name+".json",design[k])
    files.compare(TRAIN+"/inventory.json",files.note(PATCH+"/protocol")["spec"]["historical"])
    fixed = files.note(PATCH+"/locked")
    files.compare(PATCH+"/queries.json",fixed["spec"]["proposals"])
    files.compare(PATCH+"/weights.json",files.note(PATCH+"/queries")["spec"]["weights"])
    ensure(fixed["utc"]<=files.note(PATCH+"/read/need")["utc"],PATCH)
    setup = records(files,PATCH,"setup")
    changes = files.rows(PATCH+"/amendments.csv")
    index = {(r["id"],r["route"]):r for r in changes}
    ensure(len(index)==len(changes)==len(training) and set(index)==set(training),PATCH)
    for k,row in index.items():
        ensure(row["unused"]==training[k]["exploration"] and row["raw"]==training[k]["raw"],k)
    for g in ("unused","matched"):
        data = setup["spec"]["data"][g]
        for uid,slot in setup["spec"]["available"][g].items():
            t = slot["cut"]
            expected = {k:int(r[g]) for k,r in index.items() if int(r["end"])<t and int(r[g])}
            trained = data[slot["history"]]["comparisons"]
            ensure(slot["latest"]<t and len(trained)==len(expected),uid)
            ensure({(x["id"],x["lead"]):x["paired"] for x in trained}==expected,uid)
            def by_stratum(v):
                return Counter((r["task"],r["route"],r["raw_query"],r["raw_auto"],r[v])
                               for r in changes if int(r["end"])<t)
            ensure(by_stratum("unused")==by_stratum("matched"),uid)
    records_by_key = panel(files,PATCH)
    for k,r in records_by_key.items():
        if k in base:
            ensure(all(r[n]==v for n,v in base[k].items()),k)
    actions = files.note(PATCH+"/assigned_memory")["choices"]
    ensure(len(actions)==107*len(SEEDS)*12,"memory")
    for a in actions:
        uid = a["id"]
        t = records_by_key[a["arm"],a["mode"],uid,a["seed"]]
        ensure((t["custom"]=="True")== (a["action"]=="author"),uid)
        ensure((a["action"]=="author")== (a["credit"]>0),uid)
    choices = Counter()
    ensure(len(fixed["records"])==642,"direct")
    for r in fixed["records"]:
        g,b = r["route"].rsplit("_",1)
        x = records_by_key[g,"actual",r["id"],int(b)]
        ensure((x["article"],x["passage"])==(r["uid"],r["checksum"]),r["id"])
        ensure((x["custom"]=="True")== (r["requested"]=="search"),r["id"])
        ensure(not r["uid"] or r["published"]<=r["cut"],r["id"])
        if r["selected"]=="auto":
            a = records_by_key["auto","automatic",r["id"],int(b)]
            # Prior histories can differ, so raw, but not necessarily previously unseen, support must agree.
            ensure(all(x[k]==a[k] for k in ("article","passage","raw_support","excerpt")),r["id"])
        choices[g+"/"+r["requested"]] += 1
    return dict(changed=sum(r["raw"]!=r["unused"] for r in changes),decisions=dict(choices),
                cached_changes=forecast_identity(files,records_by_key))


def training_checks(files,folder,registration,controls,models,requests):
    """Match every recorded query to the checkpoint and the pre-search routing ledger."""
    distribution = files.note(folder+"/"+registration)["spec"]
    weights = files.note(folder+"/"+models)["metadata"]
    hashes = {}
    ensure(len(weights)==12,folder)
    for name,h in weights.items():
        ensure(Path(name).name==name and name.endswith(".pt"),name)
        path = folder+"/models/"+name
        note = path[:-3]
        files.compare(note+".json",h)
        meta = files.note(note)
        files.compare(path,meta["weights"])
        ensure(meta["spec"]["seed"] in SEEDS,name)
        hashes[meta["spec"]["policy"],meta["spec"]["seed"]] = meta["weights"]
    ensure(len(hashes)==12,folder)
    records = {}
    checks = {}
    for arm,h in distribution[controls].items():
        files.compare(folder+"/"+arm+"_leads.json",h)
        manifest = files.note(folder+"/"+arm+"_leads")["spec"]
        status = Counter()
        mentions, limits, repeated = 0,0,0
        for fname,v in manifest["files"].items():
            ensure(Path(fname).name==fname and fname.endswith(".json"),fname)
            files.compare(folder+"/"+fname,v)
            chunk = files.note(folder+"/"+fname[:-5])
            tag = chunk["spec"]["tag"]
            if arm=="initial":
                ensure(tag==arm and chunk["spec"]["adapter"]=="unaltered",fname)
            else:
                policy,seed = tag.rsplit("_",1)
                ensure(policy==arm and int(seed) in SEEDS,tag)
                code = hashes[arm+"_"+chunk["spec"]["prefix"],int(seed)]
                ensure(code==chunk["spec"]["adapter"],tag)
            for r in chunk["rows"]:
                key = r["id"],r["tag"]
                ensure(r["tag"]==tag and key not in records and r["stage"]=="second",key)
                records[key] = r
                status[r["status"]] += 1
                if r["status"]!="search":
                    continue
                mentions += int(bool(re.search(r"\b(?:19|20)\d{2}\b",r["raw"])))
                limits += int(not (2<=len(r["topic"].split())<=6 and 6<=len(r["q"].split())<=14))
                tokens = r["raw"].lower().split()
                grams = list(zip(*(tokens[j:] for j in range(4))))
                repeated += int(len(grams)!=len(set(grams)))
        ensure(status==manifest["statuses"] and sum(status.values())==(107 if arm=="initial" else 321),arm)
        checks[arm] = dict(custom=status["search"],year=mentions,word_count_violation=limits,
                           repeated_four_words=repeated)
    deployed = files.note(folder+"/"+requests)["records"]
    ensure(len(deployed)==len(records),requests)
    for row in deployed:
        key = row["id"],row["route"]
        proposal = records.pop(key)
        ensure(row["generated"]==proposal["key"] and row["cut"]==proposal["cut"],key)
        ensure(row["requested"]==proposal["status"],key)
        if row["uid"]:
            ensure(row["published"]<=row["cut"]<row["end"],key)
        if row["requested"]=="search":
            ensure(row["query"]==(proposal["topic"]+" "+proposal["q"]).strip(),key)
    ensure(not records,folder)
    return checks


def check(root,initial_only=False):
    previous = validate(root,7)
    files = ReadOnly(root)
    base,training = exposure(files)
    direct = None if initial_only else amended(files,base,training)
    recorded = training_checks(files,"shared_question/delegation","written","groups","trained","actions")
    if not initial_only:
        recorded.update(training_checks(files,PATCH,"queries","sources","weights","locked"))
    return dict(requests=recorded,older_checks=previous["verified_files"],additional_checks=len(files.checked),
                records=len(base),correction=direct,labels=False)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--root",type=Path,default=DEFAULT)
    cli.add_argument("--initial-only",action="store_true")
    arg = cli.parse_args()
    print(json.dumps(check(arg.root,arg.initial_only)))
