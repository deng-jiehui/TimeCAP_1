"""Ask for falsifiable, decision-relevant counterevidence, including when the probability mode disagrees."""
from stream_config import *
from stream_base import load,vote
from replay import memory,neighbors
from search import text
from ask import summary
from inputs import clean
from opening import stamp


def feedback(t,z,i,pred,mode):
    history=neighbors(t,z,i)
    # Every example is resolved before the current decision, including the whole outcome interval.
    matching=[(dist,r) for dist,r in history if int(pred[r["i"]])==pred[i] and
             (pred[r["i"]]!=mode[r["i"]])==(pred[i]!=mode[i])]
    if not matching:matching=history
    labels=SPEC[t]["classes"]
    failed=sum(int(pred[r["i"]])!=r["truth"] for _,r in matching)
    info=[f"{failed} errors among {len(matching)} earlier resolved training cases with related decisions."]
    for wrong in (True,False):
        prior=next((r for _,r in matching if (pred[r["i"]]!=r["truth"])==wrong and r["outcomes"]),None)
        if not prior:continue
        outcome=labels[prior["truth"]]
        informative=max(prior["outcomes"],key=lambda x:abs(x["reward"]))
        src=text(informative["uid"])
        sign="helped" if informative["reward"]>0 else "hurt" if informative["reward"]<0 else "had no impact on"
        info.append(f'One past outcome was {outcome}. Evidence that {sign} its probability score: '
                    +clean(src["display"])[:180]+".")
    return " ".join(info)


def actions(t,split):
    z=load(t)
    indices=rows(t,"cal" if split=="dev" else "review")
    p=z["p"].mean(0)
    mode=p.argmax(-1)
    labels=SPEC[t]["classes"]
    pred=vote(z["pred"].clip(0),len(labels))
    msgs=[]
    for index in indices:
        i=int(index)
        data=feedback(t,z,i,pred,mode)
        msg=(SPEC[t]["question"]+"\nHistory: "+clean(str(z["summary"][i]))+
            f'\nDecision cutoff {stamp(z["times"][i])}. Estimated probabilities: {summary(t,p[i])}. '
            f'The class-balanced classifier outputs {labels[pred[i]]}; the highest probability is {labels[mode[i]]}. '
            "Do not confuse the decision with its probability."
            "\nTraining experience (past, not current): "+data+
            "\nYou have a limited search budget. Think of the most dangerous plausible mistake in the actual decision. "
            "Which independent observable fact would best distinguish it from the alternative? Search for that fact "
            "in public news, measurements or updated forecasts available at the cutoff. Describe the specific "
            "mechanism, timing or intensity and location or entity. Do not copy the old report. No source or model "
            "names, URLs, specific past incidents, hindsight, dates or reasoning. Only a 6-15 word English query.")
        msgs.append(dict(id=str(z["ids"][i]),i=i,prompt=msg,balanced=int(pred[i]),modal=int(mode[i])))
    return msgs
