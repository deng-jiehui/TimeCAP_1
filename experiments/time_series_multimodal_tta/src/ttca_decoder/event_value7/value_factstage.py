"""One process per proposal step. Release the GPU before any new model is loaded."""
from value_factbrief import (prepare,PHASES_,OBSERVE,answers,write,ticket,jobs,config,Counter,utc,ArgumentParser)


def run(phase,physical):
    prepare()
    if phase!=OBSERVE:answers(OBSERVE)
    write(ticket(phase),config(phase),jobs(phase),physical)
    checked=answers(phase)
    print(utc(),phase,dict(Counter(v[0]for rows in checked.values()for row in rows.values()
        for v in row.values())),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=PHASES_)
    # The inherited writer verifies physical RTX 3090 0/1, mapped to CUDA 2/3 on ustc.
    p.add_argument('--physical',type=int,choices=(0,1),required=True)
    a=p.parse_args();run(a.phase,a.physical)
