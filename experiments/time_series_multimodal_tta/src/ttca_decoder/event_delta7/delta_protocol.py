"""Public decision record before opening any new calibration outcomes."""
from delta_config import HOME,OUT,PLAN,check,sha,read,publish,utc
from select_base import verified,BASES

DESIGN=OUT/"controlled_design.json"
CODES=("delta_protocol.py","controlled_search.py","follow_search.py","impact.py","timecap_encoder.py","timecap_votes.py")


def ensure():
    check()
    verified()
    d=read(DESIGN)
    assert d["setup"]==sha(PLAN) and d["background"]==sha(BASES)
    for name in CODES:
        assert sha(HOME/name)==d["code"][name]
    return d


if __name__=="__main__":
    if not DESIGN.exists():
        publish(DESIGN,dict(utc=utc(),setup=sha(PLAN),background=sha(BASES),
            code={k:sha(HOME/k) for k in CODES},
            excluded="Free continuation uses the legacy query prior. Count commands only, no effect claim.",
            intervention="9B picks a query from its own two intents, newest and broad. It can stop before either read.",
            invariant="semantic: first two 9B nominations, identical posterior available before all actions",
            fit="first policy block for decisions, check block for hyperparameters on eligible releases only",
            hypotheses="9B proposes a program from paired past gains. Test its contribution as a separate ablation.",
            reference="TimeCAP: BERT released model, d64, 5 examples, same summaries and 9B. "
            "Equal 0.5 vote/logit and eligible inner macro F1 grid 0..1 step .1 (others fixed .5).",
            primary=["agent-base","agent-automatic","agent-masked","agent-timecap_9b"],
            error="paired circular date blocks 8 (4/16 sensitivity), exact McNemar on majority predictions",
            labels="Only historical training; never open select/endpoint. No calibration score before both seals."))
    print(ensure()["utc"])
