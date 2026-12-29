"""Ablate ONLY historical feedback from the decision-aware search prompt."""
from stream_config import *
from action_counter import actions as guided


def actions(t,split):
    out=[]
    for r in guided(t,split):
        before,experience=r["prompt"].split("\nTraining experience (past, not current): ",1)
        _,after=experience.split("\nYou have a limited search budget.",1)
        prompt=before+"\nYou have a limited search budget."+after
        assert len(prompt)<len(r["prompt"])
        out.append(dict(r,prompt=prompt))
    return out
