"""Freeze all trainable parts before running the unlabelled endpoint or opening calibration outcomes."""
from time import monotonic
from pathlib import Path
import numpy as np
from delta_config import (HOME,OUT,HISTORY,PLAN,LOCK,TASKS,SEEDS,sha,read,utc,check,publish,matrix,receipt)
import delta_protocol as design
import delta_trial as trial
import tune_delta as tuning
import choose_credit as cc
import decision_credit as credit
import replace_second as exchange
import conditional_news as news
import budgeted_search as budget
from prior_adjust import confirmed
from select_base import verified

FAMILIES=("background","controlled","impact","rules","final_heads","final_credit","final_exchange",
          "final_norms","final_stopping")
PINS=("setup.json","controlled_design.json","screen.json","choice.json","prior.json","strategy.json",
      "utility.json","exchange.json","conditional.json","budget.json")
CODE=("delta_config.py","background_bank.py","select_base.py","delta_protocol.py","follow_search.py",
      "controlled_search.py","impact.py","timecap_encoder.py","timecap_votes.py","prior_adjust.py",
      "response_model.py","delta_trial.py","tune_delta.py","decision_credit.py","choose_credit.py",
      "replace_second.py","conditional_news.py","budgeted_search.py","lock_delta.py","run.sh","requirements.txt")
EXTRA=(("budget_autostop","base"),("budget_autostop","surprise_auto"),("budget_autostop","budget_first"),
       ("budget_autostop","stop_masked"),("budget_autostop","stop_equal"),("budget_autostop","timecap_9b"),
       ("budget_first","base"),("budget_first","surprise_auto"),("deployment","timecap_half"),
       ("deployment","semantic"),("deployment","history_only"),("deployment","surprise_auto"),
       ("timecap_9b","bert"),("timecap_9b","five_examples"),("timecap_9b","zero_example"))
PAIRS=tuple(dict.fromkeys(trial.PRIMARY+trial.EXTRA+cc.COMP+exchange.TESTS+news.PAIRS+budget.COMPARE+EXTRA))
METHODS=trial.ARMS+cc.MORE+exchange.ARMS+news.ARMS+news.INSTANT+("final",)+budget.ARMS+("stop_masked","stop_equal")
assert len(set(METHODS))==len(METHODS)
assert set(x for pair in PAIRS for x in pair)<=set(METHODS+("bert","zero_example","five_examples",
                                                       "timecap_half","timecap_9b"))


def verify():
    q=read(LOCK)
    for k,v in q["code"].items():
        assert sha(HOME/k)==v,k
    for k,v in q["artifacts"].items():
        assert sha(OUT/k)==v,k
    for t,h in q["pilot"].items():
        assert sha(HISTORY/"pilot/reader"/(t+".json"))==h
    assert q["methods"]==list(METHODS) and q["pairs"]==[list(x) for x in PAIRS]
    return q


def lock():
    if LOCK.exists():
        return verify()
    now=monotonic()
    cfg=check()
    design.ensure()
    verified()
    confirmed()
    options=tuning.verify_tuning()
    credit_choice=cc.review()
    exchange.verify_exchange()
    centered=news.verify_condition()
    last=budget.verify_budget()
    plans={}
    files=list(PINS)
    for t in TASKS:
        trial.train(t,"all")
        for package in (credit,exchange,news,budget):
            package.learn(t,"all")
        key=options["groups"][t]
        setting=options["release"][key]
        assert key==",".join(setting["eligible"])
        stamp=max(cfg["stages"]["policy"][k]["mature"] for k in (t,*setting["eligible"]))
        assert all(stamp<cfg["stages"][s][t]["first"] for s in ("cal","paper"))
        with receipt("policy",t) as anchor:
            for folder in FAMILIES:
                path=OUT/"policy"/folder/(t+".json")
                assert path.is_file()
                files.append(str(path.relative_to(OUT)))
                if folder!="rules":
                    z=matrix("policy",t,folder)
                    np.testing.assert_array_equal(z["ids"],anchor["ids"])
                    script={
                        "background":"background_bank","controlled":"controlled_search","impact":"impact",
                        "final_heads":"delta_trial","final_credit":"decision_credit","final_exchange":"replace_second",
                        "final_norms":"conditional_news","final_stopping":"budgeted_search"}[folder]
                    assert read(path)["code"]==sha(HOME/(script+".py"))
                else:
                    assert read(path)["code"]==sha(HOME/"impact.py")
        plans[t]=dict(key=key,mature=stamp,prior=setting["adjustment"],settings=setting["settings"],
             credit=credit_choice["release"][key],centered=centered["release"][key],
             last=last["release"][key],rule=read(OUT/"policy/rules"/(t+".json"))["rule"])
        print(t,"dispatch",plans[t]["last"]["selected"],"release",key,flush=True)
    publish(LOCK,dict(protocol="Only original training. No endpoint scoring. No old select evaluation.",
        train=5339,fit=3194,pilot_count=1906,feedback=1281,assessment=1067,blind=1782,
        blocks=cfg["blocks"],draws=cfg["bootstrap"],seeds=SEEDS,plans=plans,methods=METHODS,
        primary=trial.PRIMARY,pairs=PAIRS,code={name:sha(HOME/name) for name in CODE},
        artifacts={name:sha(OUT/name) for name in files},
        pilot={t:sha(HISTORY/"pilot/reader"/(t+".json")) for t in TASKS},
        seconds=monotonic()-now,utc=utc()))
    return verify()


if __name__=="__main__":
    x=lock()
    print("locked",x["utc"],len(METHODS),"methods",len(PAIRS),"comparisons",sha(LOCK))
