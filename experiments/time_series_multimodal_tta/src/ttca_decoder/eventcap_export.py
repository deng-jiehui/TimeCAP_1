"""Validate and export the label-free full-length corpus, with per-record provenance."""
import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import ground_data as gd
from eventcap_inputs import RAW,OLD,ORDER,LIMIT
from eventllm_export import retained
from eventllm_api import MODEL,OPTIONS,digest
from ground_reader import metadata,publish


def receipts(folder):
    totals=Counter()
    for path in sorted((folder/"cache").glob("*.json")):
        r=gd.read(path)
        assert r["key"]==path.stem
        payload=dict(model=MODEL,messages=[dict(role="user",content=r["prompt"])],
                     max_tokens=r["max_tokens"],thinking={"type":"disabled"},**OPTIONS)
        assert digest(json.dumps(payload,sort_keys=True))==r["key"]
        assert r["model"]=="deepseek-v4-1-flash-261017"
        u=r["usage"]
        totals.update(requests=1,attempts=r["attempts"],input=u["prompt_tokens"],
                      output=u["completion_tokens"],cached=u.get("prompt_tokens_details",{}).get("cached_tokens",0),
                      total=u["total_tokens"])
    return dict(totals)


def sources(out):
    provenance={}
    for root in (OLD,out):
        for f in sorted((root/"mos").glob("*.csv.json")):
            r=gd.read(f)
            if root==OLD and ((out/"mos"/f.name).exists() or
                f.name[5:12] in ("2013-05","2013-11")):
                continue
            path=f.with_suffix(".gz")
            assert gd.sha(path)==r["sha"]
            provenance[f.name]=dict(path=str(path.resolve().relative_to(gd.ROOT)),**r)
    assert len(provenance)==3*62
    for f in ["VIX9D.csv","VIX3M.csv","ili.json"]:
        r=gd.read(RAW/(f+".source.json"))
        assert gd.sha(RAW/f)==r["digest"]
        provenance[f]=r
    provenance["later_ili"]=gd.read(out/"ili.source.json")
    assert gd.sha(out/"ili.json")==provenance["later_ili"]["sha"]
    return provenance


def corpus(out):
    store=out/"corpus"
    store.mkdir(exist_ok=True)
    info={}
    used=set()
    all_ids=set()
    for ds in gd.DS:
        src=out/"texts"/(ds+".json")
        archive=gd.read(src)
        rows=archive["rows"]
        assert archive["inputs"]==gd.sha(out/"inputs"/(ds+".json"))
        vec=out/"vectors"/(ds+".npz")
        meta=gd.read(vec.with_suffix(".json"))
        assert gd.sha(vec)==meta["arrays"] and gd.sha(src)==meta["inputs"]
        with np.load(vec) as data:
            np.testing.assert_array_equal(data["ids"],[r["id"] for r in rows])
            for k in ("history","direct","summary"):
                assert data[k].shape==(len(rows),1024)
                np.testing.assert_allclose(np.linalg.norm(data[k],axis=1),1.,atol=2e-6)
        literal=Counter()
        lines=[]
        for r in rows:
            assert r["id"] not in all_ids
            all_ids.add(r["id"])
            receipt=gd.read(out/"summaries/cache"/(r["key"]+".json"))
            assert r["summary"]==receipt["text"] and receipt["finish"]=="stop"
            assert r["history"] in receipt["prompt"] and receipt["max_tokens"]==LIMIT
            used.add(r["key"])
            if r.get("repair_key"):
                old=gd.read(out/"summaries/cache"/(r["repair_key"]+".json"))
                assert old["text"]==r["history"] and old["finish"]=="stop"
                used.add(r["repair_key"])
            check=retained(ds,r["evidence"],r["summary"])
            if r["evidence"]:
                assert r["evidence"]["text"] in receipt["prompt"]
                assert r["evidence"]["asof"]<r["origin"]
            else:
                assert "No eligible external release" in receipt["prompt"]
            literal.update(check)
            lines.append(json.dumps(dict(r,literal=check),ensure_ascii=False)+"\n")
        path=store/(ds+".jsonl")
        raw="".join(lines).encode()
        if not path.exists():
            publish(path,lambda f:f.write(raw))
        assert path.read_bytes()==raw
        info[ds]=dict(n=len(rows),first=rows[0]["date"],last=rows[-1]["date"],
             missing=[r["id"] for r in rows if not r["evidence"]],repairs=archive["repairs"],
             literal=dict(literal),sha=gd.sha(path),vectors=meta["arrays"])
    usage=receipts(out/"summaries")
    assert len(used)==usage["requests"] and len(all_ids)==8927
    metadata(store/"manifest.json",dict(info=info,usage=usage,sources=sources(out),
        fields=dict(history="DeepSeek historical text",direct="history plus evidence, if eligible",
                    summary="new DeepSeek rewrite",key="generation receipt SHA256"),
        time_split="original and strict tags for reference only. See models/<dataset>/scores.npz for replay indices."))
    for name,folder in [("texts",store),("vectors",out/"vectors")]:
        archive=out/f"timecap_event_{name}.zip"
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for f in sorted(folder.iterdir()):
                z.write(f,f.relative_to(out))
        with zipfile.ZipFile(archive) as z:
            assert not z.testzip()
        print(name,archive.stat().st_size,gd.sha(archive))
    print(usage)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    corpus(p.parse_args().out)

