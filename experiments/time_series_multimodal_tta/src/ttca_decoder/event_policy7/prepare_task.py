"""Materialize finished official tasks while the other RTX 3090 is performing inference."""
from argparse import ArgumentParser
from effects import Reader
from policy_eval import export
from tune_policy import check_lock
from supplement import one,verify
from study_config import SPEC,RUN,read,sha,utc


def prepare(tasks):
    base=check_lock()
    extension=verify()
    need=[t for t in tasks if not (RUN/"paper/branches"/(t+".json")).is_file()]
    if need:
        reader=Reader()
        for t in need:
            assert (RUN/"paper/states"/(t+".json")).is_file()
            reader.run("paper",t)
        del reader
    for t in tasks:
        export("paper",t,base["params"][t])
        one("paper",t,extension["params"][t])
        print(utc(),"staged, not scored",t,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("tasks",nargs="+",choices=list(SPEC))
    prepare(parser.parse_args().tasks)
