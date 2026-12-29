"""Finish one finite experiment. Joins the current two jobs, does not schedule future runs."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import fcntl
import os
import subprocess
from delta_config import HOME,OUT,TASKS,utc,checkpoint
from lock_delta import verify

LOG=OUT/"logs"
# On ustc, physical 0 -> CUDA_VISIBLE_DEVICES=2 and physical 1 -> 3. run.sh is the only launcher.
PARTS={0:("weather_hs","weather_sf"),
       1:("weather_ny","finance_nikkei","healthcare_mortality","healthcare_positive","finance_sp500")}
assert sorted(sum(PARTS.values(),()))==sorted(TASKS)


def join_job(name,pid,script,card):
    if not pid:
        return
    import psutil
    rc=LOG/(name+".exit")
    if not rc.exists():
        try:
            p=psutil.Process(pid)
            cmd=" ".join(p.cmdline())
            assert p.username()==os.environ["USER"] and script in cmd and f"--physical={card}" in cmd
            assert "event_delta7/run.sh" in cmd and name+".exit" in cmd
            print(utc(),"join current job",name,pid,flush=True)
            p.wait()
        except psutil.NoSuchProcess:
            pass
    if not rc.exists() or rc.read_text().splitlines()[-1]!="0":
        raise RuntimeError(f"dependent job failed: {name}. Inspect its log before resuming.")


def run(log,*args,card=None):
    path=LOG/(log+".log")
    start=monotonic()
    command=["bash",str(HOME/"run.sh"),*args]
    if card is not None:
        assert card in PARTS
        command.append(f"--physical={card}")
    print(utc(),"start",log,command[2:],flush=True)
    with path.open("a") as f:
        print(utc(),command,file=f,flush=True)
        if card is not None:
            subprocess.run(["nvidia-smi","-i",str(card),
                  "--query-gpu=index,name,uuid,memory.free,utilization.gpu","--format=csv"],stdout=f,check=True)
            subprocess.run(["nvidia-smi","-i",str(card),"--query-compute-apps=pid,used_gpu_memory",
                  "--format=csv"],stdout=f,check=True)
        # The GPU scripts themselves enforce the free-memory, idle, model and visible UUID checks.
        status=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,cwd=HOME).returncode
    with path.with_suffix(".exit").open("a") as f:
        print(status,file=f)
    print(utc(),"end",log,status,"seconds",round(monotonic()-start,1),flush=True)
    if status:
        raise RuntimeError(f"failed {log}, see {path}")


def pending(stage,folder,rows):
    return [t for t in rows if not checkpoint(stage,t,folder)[1]]


def lane(card,parent):
    name,script=("bert0","timecap_encoder.py") if card==0 else ("dev_strict1","controlled_search.py")
    join_job(name,parent,script,card)
    group=PARTS[card]
    if card==0:
        todo=pending("cal","encoder",TASKS)
        if todo:
            run("bert_finish0","timecap_encoder.py","--tasks",*todo,card=0)
    else:
        todo=pending("cal","impact",TASKS)
        if todo:
            run("dev_finish1","controlled_search.py","cal","--tasks",*todo,card=1)
    todo=pending("paper","impact",group)
    if todo:
        run("blind_strict"+str(card),"controlled_search.py","paper","--tasks",*todo,card=card)


def vote_lane(card):
    todo=pending("cal","timecap",PARTS[card])
    if todo:
        run("comp_votes"+str(card),"timecap_votes.py","--tasks",*todo,card=card)


def finish(args):
    verify()
    if not (OUT/"assessment/complete.json").exists():
        with ThreadPoolExecutor(max_workers=2) as pool:
            active=[pool.submit(lane,i,p) for i,p in enumerate((args.join0,args.join1))]
            for future in active:
                future.result()
            readers=[pool.submit(vote_lane,i) for i in PARTS]
            # The only CPU prediction job runs in one thread, alongside the two 3090 readers.
            run("issue_paper","issue_delta.py","paper","--seal")
            run("issue_cal","issue_delta.py","cal")
            for future in readers:
                future.result()
        run("seal_cal","issue_delta.py","cal","--seal")
    run("eval_train","assess_train.py")
    run("eval_note","render_review.py")
    print(utc(),"complete, no endpoint scoring",flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--join0",type=int)
    parser.add_argument("--join1",type=int)
    args=parser.parse_args()
    with (LOG/"chain.lock").open("a") as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        finish(args)
