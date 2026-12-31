"""Fitting-period token audit. Diagnostics only, never a source allow-list or a forecast."""
from value_data import (OUT,SETUP,TASKS,DAY,positions,data,read,table,sha,Path,publish,monotonic,utc,
                        training,np,defaultdict,limits)
from value_archive import MARK,archive
from collections import Counter
import re
from scipy.sparse import csr_matrix

DIAG=OUT/'diagnosis/words'
TOKEN=re.compile(r"[^\W_]{2,24}",re.I)


def eligible_text(view,d):
    # The generic as-of reader sees no validity outside the requested horizon.
    spans=d.get('spans',())
    if spans:
        selected=[a['text'] for a in spans if a['start']<view['end'] and
                  (a.get('end') or a['start']+1)>view['start']]
        return ' '.join(selected)
    return d['body'][:1500]


def residual(y,p):
    k=p.shape[1]
    e=np.eye(k)[y]-p
    # Descriptive partial correlation after accounting for base probability and curvature.
    u=np.column_stack([np.ones(len(p)),p,p**2])
    return e-u@np.linalg.lstsq(u,e,rcond=1e-7)[0]


def audit(t,db,dest):
    a=limits(t)[0]
    z=data(t)
    ix=positions(t,'fit')
    ix=ix[z['end'][ix]<z['times'][a]]
    mid=len(ix)*3//5
    first=z['end'][ix]<z['times'][ix[mid]]
    later=(np.arange(len(ix))>=mid)
    assert not np.any(first & later)
    y=training(t)[ix]
    p=z['p'][:,ix].mean(0)
    k=p.shape[1]
    by_type=defaultdict(dict)
    for j,i in enumerate(ix):
        r=db['views'][str(z['ids'][i])]
        for key in r['items']:
            d=db['docs'][key]
            book=by_type[d['stream']]
            if j in book:continue
            text=eligible_text(r,d)
            if text:book[j]=text
    for source,book in by_type.items():
        which=np.array(sorted(book))
        mask=first[which]
        test=later[which]
        if min(mask.sum(),test.sum())<20:continue
        tokens=[set(TOKEN.findall(book[j].lower())) for j in which]
        df=Counter(k for j in np.flatnonzero(mask) for k in tokens[j])
        terms=sorted(k for k,n in df.items()if 8<=n<=mask.sum()-8)
        if not terms:continue
        vocab={k:i for i,k in enumerate(terms)}
        coo=[(j,vocab[k])for j,s in enumerate(tokens)for k in s if k in vocab]
        vv=csr_matrix((np.ones(len(coo)),tuple(zip(*coo))),shape=(len(which),len(terms)))
        def stats(select):
            local=which[select]
            e=residual(y[local],p[local])
            totals=np.asarray(vv[select].sum(0)).ravel()
            denom=np.maximum(1.,totals*(1-totals/len(e)))
            return (vv[select].T @ e)/denom[:,None],totals,denom
        coef,n,denom=stats(mask)
        follow,m,_=stats(test)
        order=np.argsort(-(np.linalg.norm(coef,axis=1)*np.sqrt(denom)),kind='stable')
        for j in order[:5]:
            c=int(np.argmax(abs(coef[j])))
            dest.append(dict(task=t,source=source,term=terms[j],label=c,before_n=int(mask.sum()),
              later_n=int(test.sum()),hits_before=int(n[j]),hits_later=int(m[j]),
              residual_gap_before=float(coef[j,c]),residual_gap_later=float(follow[j,c])))


def main():
    path=DIAG/'complete.json'
    if path.is_file():return
    start=monotonic()
    db=archive()
    dest=[]
    for t in read(SETUP)['eligible']:audit(t,db,dest)
    publish(path,dict(table=table(DIAG/'partial.csv',dest),base=sha(MARK),source=sha(Path(__file__)),
                utc=utc(),seconds=monotonic()-start,training_only=True,used_as_rules=False))
    seen=set()
    for r in dest:
        k=(r['task'],r['source'])
        if k in seen:continue
        seen.add(k)
        print(k,r['term'],r['label'],round(r['residual_gap_before'],3),round(r['residual_gap_later'],3))


if __name__=='__main__':main()
