"""Frozen matched panel. Calibrate on the eligible inner calibration only. One review, no paper test."""
from stream_config import *
from expanded import verify,record,retrieved,ranked
from search import actions,query_for
from one_read import choose,prior,classify,change
from robust_auto import EXTRA,COMPARATORS,auxiliary
from analogs import MODES,guarded
from reader import apply
from replay import LOSS_CAP
from stream_base import load,labels
from calibrate import CAL
from check_free import BLOCKS,REPS
from scores import table
from collections import Counter
from act import target,cached
from embed import INDEX
from evidence_gate import GATE
from skill_rank import LEARN
from opening import parse
import csv

from passages import MANIFEST,readable
from experience import PAST

QUERIES=("first","adapt","counter","cold","branch","refine")
PRIMARY=(("agent","regular"),("agent","auto_best"),("agent","auto_same"),
         ("combined","regular"),("combined","combined_auto"),("combined","combined_best"))
SECONDARY=(("agent","auto_f1"),("agent","auto_value"),("agent","delayed"),("agent","cold"),
    ("agent","early"),("agent","lessons"),("agent","blind"),("agent","old"),("agent","joint"),
    ("agent","strict"),("agent","double"),("agent","branch"),("agent","regular_balanced"),
    ("auto_best","regular"),("old","old_auto"),("old","regular"),("strict","strict_auto"),
    ("news","news_auto"),("news","regular"),("joint","joint_auto"),("branch","auto_equal"),
    ("branch","double"),("double","auto_two"),("agent_balanced","regular_balanced"),
    ("agent","auto_prevbest"),("agent","skip"),("regular","regular_balanced"),
    ("agent","prior_same"),("prior_same","prior_same_auto"),("auto_same","prior_same_auto"),
    ("level","level_auto"),("level","regular"),("joint","regular"),("agent","stripped"),
    ("branch","regular"),("auto_same","regular"),("agent","question"),("agent","simple"),
    ("combined","agent"),("combined","combined_blind"),("combined","combined_value"),
    ("article","article_auto"),("article","regular"),("article","article_title"),
    ("refined","regular"),("refined","combined"),("refined","combined_auto"),
    ("refined","combined_best"),("refined","combined_value"),("refined","refined_cold"),
    ("refined_level","agent"),("refined_level","auto_best"),("refined_level","regular"),
    ("combined_auto","regular"),("combined_best","regular"),("combined_value","regular"))
PAIRS=PRIMARY+SECONDARY
COHORT="Original seven tasks, nested training support only. No 382 review or 1782 test answers."


def grid(scope):
    allrows=[]
    for group in ("one","extra","cold"):
        path=CAL/(group+"_"+scope)
        info=read(path/"complete.json")
        assert set(info["tasks"])==set(qualified())
        assert all(sha(path/k)==v for k,v in info["tables"].items())
        for r in csv.DictReader((path/"mean.csv").open()):
            how,scale,balance=r["mode"].split("/")
            row=dict(method=r["method"],axis=how,beta=float(scale),decide=float(balance),
                     f1=float(r["macro_f1"]),auc=float(r["auroc"]),brier=float(r["brier"]),scope=scope)
            row["utility"]=(row["f1"]+row["auc"])/2
            allrows.append(row)
    return allrows


def choose_model(rows,options,decision=None,objective="utility"):
    admissible=[r for r in rows if r["method"] in options and (decision is None or r["decide"]==decision)]
    return max(admissible,key=lambda r:(r[objective],r["f1"],r["auc"],-r["brier"],-r["beta"]))


def choices():
    new,old=grid("fresh"),grid("previous")
    reg=choose_model(new,["regular"])
    def select(keys,archive=new,objective="utility"):
        return choose_model(archive,keys,reg["decide"],objective)
    agent=select(["counter"])
    return dict(regular=reg,agent=agent,auto_best=select(COMPARATORS),auto_f1=select(COMPARATORS,objective="f1"),
           auto_prevbest=select(COMPARATORS,old),old=select(["counter"],old),
           old_auto=select(COMPARATORS,old),skip=select(["skip_joint","skip_level"]))


def make_arms(after):
    a=after["agent"]
    def matched(method,scope="fresh",axis=None,decision=None):
        return dict(method=method,scope=scope,axis=axis or a["axis"],beta=a["beta"],
                    decide=a["decide"] if decision is None else decision)
    result={name:{key:v[key] for key in ("method","scope","axis","beta","decide")}
              for name,v in after.items()}
    result.update(regular_balanced=matched("regular",decision="balanced"),
          agent_balanced=matched("counter",decision="balanced"),auto_same=matched("auto"),
          auto_value=matched("past_"+a["axis"]),cold=matched("cold"),
          early=matched("first"),lessons=matched("adapt"),delayed=matched("delayed"),
          blind=matched("counter",axis="header"),joint=matched("counter",axis="joint"),
          joint_auto=matched("auto",axis="joint"),strict=matched("counter","incidents","joint"),
          strict_auto=matched("auto","incidents","joint"),news=matched("counter","publications","meaning"),
          news_auto=matched("auto","publications","meaning"),double=matched("counter2"),
          auto_two=matched("auto2"),branch=matched("branch"),auto_equal=matched("equal"),
          prior_same=matched("counter","previous"),prior_same_auto=matched("auto","previous"),
          level=matched("counter",axis="level"),level_auto=matched("auto",axis="level"),
          stripped=matched("counter",axis="none"),question=matched("question"),simple=matched("plain"),
          combined=matched("counter",axis="full"),combined_auto=matched("auto",axis="full"),
          combined_best=matched(after["auto_best"]["method"],axis="full"),
          combined_value=matched("credit",axis="full"),combined_blind=matched("counter",axis="redact"),
          article=matched("text_counter","publications","full"),article_title=matched("text_counter","publications","redact"),
          article_auto=matched("text_auto","publications","full"),refined=matched("refine",axis="full"),
          refined_cold=matched("cold",axis="full"),refined_level=matched("refine",axis="level"))
    assert {x for p in PAIRS for x in p}<=result.keys()
    return result


def provenance():
    directory=CAL/"matched"
    note=read(directory/"complete.json")
    assert not note["review"] and note["source"]==sha(HERE/"freeze_panel.py")
    assert all(sha(directory/k)==v for k,v in note["files"].items())
    return dict(source=verify(),base=sha(SCREEN),partition=sha(PARTITION),review_labels=False,
        matched=sha(directory/"complete.json"),
        prior=previous(),gate=sha(GATE/"complete.json"),code={p.name:sha(p) for p in sorted(HERE.glob("*.py"))},
        runtime=sha(HERE/"run.sh"),work_scripts=sha(HERE/"run_review.sh"),environment=sha(HERE/"requirements.txt"),
        calibration={s:sha(CAL/s/"complete.json") for scope in ("fresh","previous")
                    for s in ("one_"+scope,"extra_"+scope,"cold_"+scope)},
        credits={s:{t:sha(LEARN/s/(t+".json")) for t in TASKS} for s in ("previous","fresh")},
        bodies=sha(MANIFEST),experience={t:sha(PAST/(t+".json")) for t in TASKS},
        dev_actions={k:{t:sha(target(k,"dev",t)) for t in TASKS} for k in ("rule","lesson",*QUERIES)})


def register():
    values=provenance()
    if LOCK.exists():
        assert read(LOCK)["provenance"]==values
        return read(LOCK)
    assert not SEAL.exists() and not SCORE.exists()
    selected=choices()
    arms=make_arms(selected)
    assert arms==read(CAL/"matched/complete.json")["arms"]
    plan=dict(provenance=values,cohort=COHORT,utc=utc(),selected=selected,arms=arms,budget=1,additional_budget=2,
           seed=SEED,seeds=SEEDS,eligible=qualified(),temperature=0.,top_p=1.,max_new_tokens=48,
           review_count=TOTAL["review"],block_sizes=BLOCKS,bootstrap_repetitions=REPS,
           highest_odds_ratio=float(np.exp(LOSS_CAP)),first_primary=PRIMARY,pairs=PAIRS,
           selection="Previous trials exploratory. Choose shared decision using no events. For the chosen "
           "counter-query architecture, and independently for the complete automated menu, maximize equal "
           "mean of F1 and AUROC. Calibrate only on informative tasks. Report the additional F1-best automatic "
           "comparator. A second prespecified main panel also reads full prose in the absence of measurements, "
           "with the same budget and coefficients. The second action and new lessons are secondary.",
           masking="Reuse same chosen ID. Concentration and timing only select the eligible pool. Header "
           "analogues see headline text but no numeric vector, explanatory excerpt or document body. "
           "The retrieval index including full-text search is identical. Stripped removes all payloads.")
    publish(LOCK,plan)
    return plan


def follow(t,i,split):
    first=choose(t,i,split,"counter","fresh")
    ask=actions("branch",t,split).get(i)
    if ask is None:
        assert len(retrieved(t,i,"fresh"))<2 or not first
        return first
    assert ask["first"]==first[0]
    return first+ranked(t,i,query_for(t,i,"branch",split),"fresh","hybrid",first[0])[:1]


def path_for(t,i,split,config):
    name,scope=config["method"],config["scope"]
    if name.startswith("text_"):
        q=query_for(t,i,name[5:],split)
        return tuple(uid for uid in ranked(t,i,q,scope) if readable(record(uid)))[:1]
    if name=="credit":
        from direct_credit import prefer
        return prefer(t,i,split)
    if name=="branch":return follow(t,i,split)
    if name=="equal":
        return choose(t,i,split,"auto2","fresh")[:len(follow(t,i,split))]
    if name in EXTRA:return auxiliary(t,i,split,scope,name)
    if name in ("cold","refine"):return ranked(t,i,query_for(t,i,name,split),scope)[:1]
    return choose(t,i,split,name,scope)


def routing(t,phase,arms):
    split="dev" if phase=="cal" else "review"
    plan={}
    for j in rows(t,phase):
        i=int(j)
        choices={name:path_for(t,i,split,spec) for name,spec in arms.items()}
        for name,ids in choices.items():
            budget=2 if name in {"branch","auto_equal","double","auto_two"} else 1
            assert len(ids)==len(set(ids))<=budget
            assert set(ids)<={x["uid"] for x in retrieved(t,i,arms[name]["scope"])}
        assert len(choices["auto_equal"])==len(choices["branch"])
        assert choices["agent"]==choices["blind"]==choices["joint"]==choices["stripped"]==choices["level"]
        assert choices["agent"]==choices["branch"][:1]
        assert choices["combined"]==choices["agent"]==choices["combined_blind"]
        assert choices["combined_best"]==choices["auto_best"] and choices["combined_auto"]==choices["auto_same"]
        assert choices["refined"]==choices["refined_level"] and choices["article"]==choices["article_title"]
        plan[i]=choices
    return plan
