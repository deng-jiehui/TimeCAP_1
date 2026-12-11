"""Run the frozen station baseline with the original, anchor-checked Qwen embedding implementation."""
import argparse
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('part',choices=['cal','test'])
    p.add_argument('--physical-gpu',type=int,required=True,choices=range(4))
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    mapping={0:2,1:3,2:0,3:1}
    os.environ['CUDA_VISIBLE_DEVICES']=str(mapping[a.physical_gpu])
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from city_transfer_reader import embeddings
    from timecap_agent_station_data import OUT,TASKS
    import timecap_agent_station_base as base
    out=a.out or OUT
    def embedded(folder,task,keys,summaries):
        return embeddings(folder,keys,summaries,base.SOURCE,[task],a.physical_gpu)
    base.vectors=embedded
    for task in TASKS:base.base(out,a.part,task)


if __name__=='__main__':main()
