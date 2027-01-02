"""A second reading of the 41 unique excerpts from one legacy search. Audit only; never a feature."""
from value_claimcheck import (TASKS,SEED,Path,sha,read,publish,utc,digest,Counter,AUDIT,MARK,
  MAP,material,table,monotonic,defaultdict,assess,done_path,FOLDER,MODE,settings)
from value_articletrial import new_prior,CLOSE,MAIN_ARM,assigned,TRIAL,mark
import value_claimcheck

FILE=AUDIT/'inspection.json'
# Only short digests leave the local archive. The groups describe the sentence, not a verified
# actual earnings release. An explicit earnings beat can be unnamed or unrelated to the US index.
REVIEW={
 'reported': '6d0ce17877 c1aca88361 66ea00d04d 80d44dd32c 7bfb266e09 c2541d897a 3f24b63e5b 16e442a4c6 '
             '0adb05cac3 fbb68e2e6a 0958bbebd9 03ed4cc8cf 1092d49ba1 271cacaa60',
 'miss': '199ab5e26c',
 'preview': 'f2959881ea 058e59046f 3648377782 0f4845b0da 08237899c3 ddc12bc4f1 3f69e6b761 '
            'e913ee6cad d497656797 1a7e7362df',
 'cross_headlines': 'a9e960626e',
 'other': '6c5163b730 444769289c 9b7f0c2682 4dc51e0d16 4e8349f373 09acf2112d 986e30aafd c3243ae5f2 '
          '6f3402dee2 c9935118ce 05c6ccaa0a 2cb1026c4e 68598e0b14 ddea94234a f5549b9095'}
# Includes an interleaved list with another earnings beat but no correct support for the 9B span.
assert len({s for a in REVIEW.values()for s in a.split()})==41


def annotate(a,b,book):
    tags={j:v for v,seq in REVIEW.items()for j in seq.split()}
    assert len(a['evidence'])==41 and {j[:10]for j in a['evidence']}==set(tags)
    assert set(book)>=set(a['decisions'])
    out=[];cross=Counter()
    for key,text in a['evidence'].items():
        x=b['selected'][key]
        assert (x['status'],x['proposed'])==assess(x['raw'],text)
        k=tags[key[:10]]
        cross[k+'_'+x['status']]+=1
    ix=defaultdict(list)
    for v in a['matches']:ix[v['uid']].append(v)
    for j in book:
        part=ix.get(j,[])
        def is_beat(v):return tags[v['text'][:10]]=='reported'
        def fresh(v):return is_beat(v)and v['unique']
        news={v['text']for v in part if fresh(v)}
        out.append(dict(id=j,flip=int(a['decisions'].get(j,0)),legacy=int(j in a['decisions']),
            joined=int(bool(part)),actor=int(any(b['selected'][v['text']]['status']=='BEAT'for v in part)),
            reading=int(any(is_beat(v)for v in part)),distinct=int(bool(news)),
            preview=int(any(tags[v['text'][:10]]=='preview'for v in part)),
            own=int(any(fresh(v)and v['part']=='main'for v in part))))
    return out,dict(cross)


def run():
    tic=monotonic();a=material();b=read(MARK)
    assert b['cfg']==settings()and b['answers']==sha(done_path(FOLDER,MODE))
    cfg=dict(extract=sha(MAP),answers=sha(MARK),trial=sha(mark(TRIAL,CLOSE)),
        script=sha(Path(__file__)),reader=sha(Path(value_claimcheck.__file__)),seed=SEED)
    if not FILE.exists():
        t=a['task'];z=new_prior(t,CLOSE);q=assigned(t,CLOSE,z)[MAIN_ARM]
        ids=[str(i)for i,j in zip(z['ids'],q,strict=True)if j==a['query']]
        rows,pairs=annotate(a,b,ids)
        assert len(set(ids))==len(ids)
        def counts(flag):
            return {k:sum(x[k]for x in rows if x['flip']==flag)for k in rows[0]if k!='id'}
        publish(FILE,dict(config=cfg,table=table(AUDIT/'inspection.csv',rows),by_class=pairs,
               changed=counts(1),other=counts(0),seconds=monotonic()-tic,utc=utc()))
    r=read(FILE)
    assert r['config']==cfg and r['table']==sha(AUDIT/'inspection.csv')
    print(r['changed'],r['other'],r['by_class'])


if __name__=='__main__':run()
