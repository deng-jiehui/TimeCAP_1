"""Append only previously unseen reports, leaving the original archive and embeddings intact."""
from stream_config import *
from observed import documents,SOURCES,PLUS
from embed import semantic,clean,ingest
from argparse import ArgumentParser
from unittest.mock import patch
import embed


def items(action,split):
    assert split=="dev" and action in SOURCES
    for v in documents(action).values():
        for docs in v:
            for d in docs:
                yield semantic(d)
                yield clean(d["headline"])


def encode(source,physical):
    # ustc: restrict physical 0/1 to logical 2/3. Reuse the verified single-card loader.
    assert source in SOURCES
    with patch.object(embed,"items",items):
        ingest(source,"dev",physical)
    publish(PLUS/(source+"_vectors.json"),dict(code=sha(Path(__file__)),
            source=sha(PLUS/(source+".json")),vectors=sha(embed.INDEX/(source+"_dev.json"))))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("source",choices=SOURCES)
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    args=p.parse_args()
    encode(args.source,args.physical)
