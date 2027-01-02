"""Separate linked stories from the page which carried them; their earliest evidence is capture time."""
from value_pagecopy import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,np,monotonic,
    utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,archive,signature,PRESS,MANIFEST,
    SUBJECT,originals,STORE,LOG,stream,write)
import value_pagecopy
import re,unicodedata
BRAND=re.compile(r"[^\W\d_][\w.&+’' /-]{0,55}",re.UNICODE)


def norm(s):
    return ' '.join(re.findall('[a-z0-9]+',unicodedata.normalize('NFKC',s).lower()))


def triple(a):
    if len(a)!=3:return False
    publisher,title,body=a
    return bool(BRAND.fullmatch(publisher)and len(publisher.split())<=8 and
                len(publisher)>1 and 9<=len(title)<=300 and len(title.split())>=3 and len(body)>=64 and
                len(body.split())>=9 and not publisher.lower().startswith('by '))


def same_page(doc,text):
    raw=' '.join(text)
    if not raw:return 'none'
    sample=norm(raw)
    for label,k in [('lead','desc'),('headline','title')]:
        seed=norm(doc[k]).split()[:12]
        clue=' '.join(seed)
        if len(clue)>=32 and len(seed)>=6 and ' '+clue+' 'in ' '+sample+' ':return label
    return 'unconfirmed'


def block(a):
    if len(a)<3:return 0
    i=len(a)
    while i>=3 and triple(a[i-3:i]):i-=3
    size=(len(a)-i)//3
    if size<2:return 0
    if i==0:return size
    if i in (1,2,3) and a[0].lower()=='in this article:':return size
    # Earlier releases can have a long lead first, followed by a list of cards.
    if size>=3 and i<=3:return size
    return 0


def classify(doc):
    a=doc['lines']
    n=block(a)
    offset=len(a)-3*n
    if offset and a[0].lower()=='in this article:':head=a[1:offset]
    else:head=a[:offset]
    verified=same_page(doc,head)
    if n:typ='mixed'if head else 'bundle'
    else:typ='single'
    return typ,verified,head,[tuple(a[i:i+3])for i in range(offset,len(a),3)]

PAGES=STORE/'normalized.jsonl.gz'
BILL=LOG/'items.json'
ABSTRACT='summary'
LEAD='verified_main'
RELATED='linked_item'
UNKNOWN='unverified_main'


def configuration():
    return dict(module=sha(Path(__file__)),raw=sha(MANIFEST),seed=SEED,
        code=sha(Path(value_pagecopy.__file__)),require_rows=2,check='12 tokens, at least six and 32 characters')


def split(doc):
    which,proof,head,entries=classify(doc)
    linked=[dict(source=k,heading=t,text=v,heading_key=signature(norm(k)+' '+norm(t)),
                key=signature(norm(v)),item=i)for i,(k,t,v)in enumerate(entries)]
    parent=dict(uid=doc['uid'],source=doc['source'],row=doc['row'],signature=doc['signature'],
                url=doc['url'],heading=doc['title'],desc=doc['desc'],stamp=doc['when'],times=doc['times'],
                shape=which,support=proof,text=' '.join(head),verified=proof in ('headline','lead'))
    return parent|dict(items=linked)


def distinct(records):
    titles={};content={}
    for row in sorted(records,key=lambda v:(v['stamp'],v['uid'])):
        for child in row['items']:
            code=digest((row['uid'],child['item']))
            body=child['key'];head=child['heading_key']
            earlier=titles.get(head)or content.get(body)
            child.update(ref=code,first=not earlier,prior=earlier or '')
            # A recapture never moves a later version to the time of an earlier copy.
            if not earlier:
                titles[head]=code;content[body]=code
        yield row


def run():
    tic=monotonic();cfg=configuration()
    if not BILL.exists():
        stat=Counter();sources=Counter();sizes=Counter();counts=Counter()
        def output():
            for d in distinct([split(v)for v in originals()]):
                counts['pages']+=1
                stat[d['shape']+'_'+d['support']]+=1
                counts['lead_verified']+=int(d['verified'])
                counts['lead_missing']+=int(not d['text'])
                counts['headline_exact_within_card']+=int(any(norm(d['heading'])==norm(v['heading'])for v in d['items']))
                sizes[str(len(d['items']))]+=1
                for v in d['items']:
                    counts['appearances']+=1;counts['new']+=int(v['first'])
                    if v['first']:sources[v['source']]+=1
                yield d
        h=write(PAGES,output())
        assert counts['pages']==read(MANIFEST)['count']
        publish(BILL,dict(cfg=cfg,digest=h,counts=dict(counts),shape=dict(stat),card_frequency=dict(sizes),
                 sources=dict(sources),seconds=monotonic()-tic,utc=utc()))
    v=read(BILL)
    assert v['cfg']==cfg and v['digest']==sha(PAGES)
    print(v['counts'],v['shape'])


def items():
    v=read(BILL)
    assert v['cfg']==configuration()and v['digest']==sha(PAGES)
    previous=0
    for d in stream(PAGES):
        assert previous<=d['stamp']
        previous=d['stamp']
        yield d


if __name__=='__main__':run()
