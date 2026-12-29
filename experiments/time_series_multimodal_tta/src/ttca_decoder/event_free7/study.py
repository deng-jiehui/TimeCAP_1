"""Exclusive stages or two disjoint task partitions, each on a verified single 3090."""
from argparse import ArgumentParser
from free_config import OUT
from fcntl import flock, LOCK_EX, LOCK_SH, LOCK_NB

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("command",choices=("open","encode","retrieve"))
    p.add_argument("--part",type=int,choices=(0,1))
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    a=p.parse_args()
    with (OUT/".gpu_stage").open("a") as f:
        if a.part is not None:
            assert a.command=="retrieve"
            flock(f,LOCK_SH|LOCK_NB)
        else:
            flock(f,LOCK_EX|LOCK_NB)
        if a.command=="open":
            from opening import start
            start(a.physical)
        else:
            from execute_free import run
            run(a.command,a.physical,a.part)
