"""Full-length, overlapping body index for actual newspaper and public bulletin records."""
from stream_config import *
from expanded import verify,archive
from argparse import ArgumentParser
from unittest.mock import patch
import embed
from embed import LIMIT,EMB,code,ingest,INDEX,vector_table
import hashlib

MANIFEST=INDEX/"body_passages.json"
WINDOW=384
OVERLAP=48
NAME="article_passages"


def readable(d):
    return d["kind"] in {"news","bulletin"} and not d["level"]


def sections(tokenizer,body):
    encoded=tokenizer(body,add_special_tokens=False,truncation=False,return_offsets_mapping=True)
    offsets=encoded["offset_mapping"]
    n=len(offsets)
    assert n>0
    last=0
    for i in range(0,n,WINDOW-OVERLAP):
        start=offsets[i][0] if i else 0
        end=offsets[i+WINDOW-1][1] if i+WINDOW<n else len(body)
        assert 0<=start<=last<end<=len(body)
        part=body[start:end]
        assert len(tokenizer(part,truncation=False)["input_ids"])<=LIMIT
        yield start,end,part
        last=end
        if end==len(body):break
    assert last==len(body)


def build(physical):
    assert not LOCK.exists()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
    assert tokenizer.is_fast
    passages,seen={},{}
    for uid,d in sorted(archive()[0].items()):
        if not readable(d):continue
        if d["content"] not in seen:
            rows=[]
            for a,b,s in sections(tokenizer,d["body"]):
                k=code(s)
                passages[k]=s
                rows.append((a,b,k))
            seen[d["content"]]=rows
    print(utc(),len(seen),"complete bodies",len(passages),"unique chunks",flush=True)
    # All texts go through the standard physical 0/1 -> CUDA 2/3 and verified RTX 3090 loader.
    with patch.object(embed,"items",lambda *_:passages.values()):
        ingest(NAME,"dev",physical)
    publish(MANIFEST,dict(code=sha(Path(__file__)),bank=verify(),vectors=sha(INDEX/(NAME+"_dev.json")),
              window=WINDOW,overlap=OVERLAP,bodies=seen,unique=len(passages)))


def checked():
    f=INDEX/(NAME+"_dev.json")
    idx=read(MANIFEST)
    assert idx["code"]==sha(Path(__file__)) and idx["bank"]==verify() and idx["vectors"]==sha(f)
    signature=hashlib.sha256()
    keys={}
    for uid,d in sorted(archive()[0].items()):
        if not readable(d):continue
        body=d["body"]
        last=0
        for a,b,k in idx["bodies"][d["content"]]:
            assert a<=last<b and code(body[a:b])==k
            last=b
            keys[k]=None
        assert last==len(body)
    assert len(keys)==idx["unique"]
    for k in keys:signature.update(vector_table()[k].tobytes())
    assert signature.hexdigest()==read(f)["hash"]
    return idx


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    args=p.parse_args()
    build(args.physical)
    checked()
