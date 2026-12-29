"""Equal-document and first-body-withheld controls for a binary continuation decision."""
import numpy as np
from budgeted_search import BANK,decide,correct
from conditional_news import BANK as EXPECTED,ordinary
from delta_config import matrix
from decision_credit import conservative_effect,coefficients
from replace_second import settings


def add(trial,z):
    c=trial.c
    t=trial.task
    m=matrix("policy",t,BANK["all"])
    expected=matrix("policy",t,EXPECTED["all"])
    e=conservative_effect(c,t)
    alpha=settings(t)
    off,slope=coefficients(trial.engine,trial.p)
    names=("stop_masked","stop_equal")
    i=list(z["plans"]).index("budget_autostop")
    cols=[]
    prob=[]
    for s,pre in enumerate(c.p):
        b=decide(c,s,m,blind=True,automatic=True)
        n=z["columns"][i,s,:,1]>=0
        plan=np.stack([c.pair(0,b),c.pair(3,np.where(n,4,-1))])
        np.testing.assert_array_equal(plan[1]>=0,z["columns"][i,s]>=0)
        ref=ordinary(pre,expected,s)
        p=np.stack([correct(c,trial.p[s],ref,e,a,alpha) for a in plan])
        cols.append(plan)
        prob.append(p)
    v=np.stack(prob,axis=1)
    a=(off+slope*v).argmax(-1)
    for k,x in (("arms",names),("plans",names),("columns",np.stack(cols,axis=1)),("pred",a),("p",v)):
        z[k]=np.concatenate([z[k],x])
    return z
