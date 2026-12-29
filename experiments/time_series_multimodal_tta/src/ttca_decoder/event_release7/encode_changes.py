"""Shared additional vectors on an approved RTX 3090. ustc physical 0/1 map to CUDA 2/3."""
from release_vec import *
from argparse import ArgumentParser
from unittest.mock import patch
QUERIES=RUN/"requests"


def texts(name,split):
    assert split=="dev"
    if name=="state":
        for t in TASKS:
            z=state(t)
            for i in late(t):yield formatted(auto(t,z,i))
    elif name in ("initial_events","later_events"):
        from release_index import item_texts
        yield from item_texts(name)
    else:
        for t in TASKS:
            note=read(QUERIES/name/"dev"/(t+".json"))
            for row in note["rows"]:
                if row["status"]=="search":yield formatted(row["query"])


def encode(name,card):
    if name in ("later","later_events"):assert FROZEN.exists() and not SUMMARY.exists()
    activate()
    with patch.object(embed,"items",texts):
        embed.ingest(name,"dev",card)
    indexed(name)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("what",choices=("practice","state","later","initial_events","later_events"))
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    a=p.parse_args()
    encode(a.what,a.physical)
