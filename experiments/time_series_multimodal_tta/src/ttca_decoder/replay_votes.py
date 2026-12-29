"""Rebuild only five-shot prompts with the shared, newly trained neighbors."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import monotonic, sleep
import argparse
import numpy as np
import paper_api as api
from paper_readers import jobs
from ground_reader import TASKS, sha, publish, metadata
from paper_tools_cache import read


def collect(out, ds, workers, client):
    start = monotonic()
    name = ds+'.npz'
    ids, requests, hashes, src = jobs(out, ds, 'bert', 'votes')
    with np.load(out/'encoder'/name) as z:
        off = len(z['val'])
        np.testing.assert_array_equal(z['ids'][z['test']], ids[off:])
        np.testing.assert_array_equal(z['test'], np.r_[z['cal'],z['holdout']])
    ids, hashes = ids[off:], hashes[1:,off:]
    assert hashes.shape == (3,len(ids))
    keys = list(dict.fromkeys(hashes.ravel().tolist()))
    file = out/'votes'/name
    if file.exists():
        with np.load(file) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['hashes'],hashes)
        assert sha(file)==read(file.with_suffix('.json'))['sha256']
        return
    print(ds,len(keys),'unique',hashes.size,'votes',flush=True)
    legal = 'ABC' if ds.startswith('finance') else 'AB'
    replies = {}
    with ThreadPoolExecutor(workers) as pool:
        tasks = {pool.submit(client.ask,h,requests[h],list(legal)):h for h in keys}
        for job in as_completed(tasks):
            r = job.result()
            if r is None:
                continue
            assert r['sha256']==tasks[job] and r['returned']==api.MODEL
            replies[tasks[job]]=legal.index(r['answer'])
            if len(replies)%100==0 or len(replies)==1:
                print(ds,len(replies),round(monotonic()-start,2),flush=True)
    assert len(replies)==len(keys)
    p4 = np.array([[replies[h] for h in row] for row in hashes])
    publish(file, lambda f:np.savez_compressed(f,ids=ids,hashes=hashes,p4=p4))
    metadata(file.with_suffix('.json'),dict(sha256=sha(file),params=api.PARAM,source=src['encoder'],
             endpoint=api.URL,n=len(ids),unique=len(keys),workers=workers,seconds=monotonic()-start,
             code={p.name:sha(p) for p in [Path(__file__),Path(api.__file__),api.PROMPTS,
                   *[Path(__file__).with_name(k+'.py') for k in ('paper_readers','paper_local')]]}))
    print(ds,'done',round(monotonic()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=16,choices=range(1,25))
    p.add_argument('--datasets',nargs='+',choices=TASKS,default=TASKS[::-1])
    args=p.parse_args()
    client=api.Client(args.out/'votes')
    pending=list(args.datasets)
    start=monotonic()
    while pending:
        for ds in pending.copy():
            if (args.out/'bert'/(ds+'.npz')).exists():
                collect(args.out,ds,args.workers,client)
                pending.remove(ds)
        if monotonic()-start>7200:
            raise TimeoutError(pending)
        if pending:
            sleep(3)
