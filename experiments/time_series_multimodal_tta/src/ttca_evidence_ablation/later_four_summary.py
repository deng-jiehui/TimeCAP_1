"""Generate one frozen summary per unique context; the two finance tasks share it."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from a0_llm_hint import MODEL
from city_transfer_inputs import client
from generate_timecap_deepseek_summaries import finance_messages, healthcare_messages
from harness import hash_obj,jsonl
from later_four_inputs import DOMAINS,OUT

PIN='deepseek-v4-1-flash-261017'


def summaries(domain,workers):
    dest=OUT/domain
    dest.mkdir(exist_ok=True)
    path=dest/'summaries.jsonl'
    with np.load(OUT/(domain+'_inputs.npz')) as q:
        ids=q['ids'];windows=q['windows']
    api=client(MODEL,.7,2048)
    jobs=[]
    cached={r['id']:r for r in jsonl(path)}
    for i,w in zip(ids,windows):
        fields=[['']+[str(int(v)) if domain!='finance' and j<3 else str(float(v)) for j,v in enumerate(row)] for row in w]
        messages=finance_messages(np.array(fields)) if domain=='finance' else healthcare_messages(np.array(fields),domain.split('_')[1])
        digest=hash_obj(messages)
        if i in cached:
            assert cached[i]['prompt_hash']==digest and cached[i]['served']==PIN
        else:jobs.append((str(i),digest,messages))
    def one(job):
        sid,digest,msg=job
        for attempt in range(4):
            try:
                res=api.chat(msg,seed=2022);c=res['choices'][0]
                assert res['model']==PIN and c['finish_reason']=='stop' and c['message']['content'].strip()
                return dict(id=sid,prompt_hash=digest,served=PIN,summary=c['message']['content'].strip(),usage=res['usage'])
            except Exception:
                if attempt==3:raise
                time.sleep(2**attempt)
    with path.open('a',buffering=1) as log,ThreadPoolExecutor(workers) as ex:
        for n,row in enumerate(ex.map(one,jobs),1):
            log.write(json.dumps(row,ensure_ascii=False)+'\n')
            if n%40==0:print(domain,n,flush=True)
    print(domain,len(ids),'summaries ready',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain',choices=DOMAINS);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();summaries(a.domain,a.workers)
