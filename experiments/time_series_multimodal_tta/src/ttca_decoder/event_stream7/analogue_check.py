"""Calibration-only comparison of conditional analogue readouts and the common predictor."""
from calibrate import *
from analogs import guarded,MODES,compare
from counter_eval import counters
from decision_test import direct
from novel import fresh
from reader import apply
from replay import LOSS_CAP
from strategy import Study


def main():
    path=CAL/"analogs"
    if (path/"complete.json").exists():return
    assert not LOCK.exists() and not SEAL.exists()
    start=monotonic()
    r=[]
    for t in qualified():
        st=Study(t,"dev",[fresh,counters,direct])
        y=labels(t,"cal")
        scores=guarded(t,"cal",list(st.scores))
        print(utc(),t,len(scores))
        for name in st.keys:
            for m,mode in enumerate(MODES):
                u=np.zeros_like(st.base)
                for j,(i,a) in enumerate(st.plan.items()):
                    for uid in a[name]:u[:,j]+=scores[i,uid][m]
                p=apply(st.base,u,1.,LOSS_CAP)
                for key,pred,ref in (("balanced",st.classify(p),st.ref),("mode",p.argmax(-1),st.base.argmax(-1))):
                    r.append(line(t,name,key+"_"+mode,y,p,pred,ref))
    table(path/"by_task.csv",r)
    table(path/"mean.csv",aggregate(r))
    publish(path/"complete.json",dict(code=sha(Path(__file__)),model=sha(HERE/"analogs.py"),
               tasks=qualified(),summary=sha(path/"mean.csv"),seconds=monotonic()-start,review=False,utc=utc()))


if __name__=="__main__":main()
