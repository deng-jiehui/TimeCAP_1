"""Retain only complete, attributed bullets from a frozen historical news page, without following links."""
from value_wikiclock import (TASKS,SEED,Path,sha,digest,read,publish,table,utc,monotonic,ArgumentParser,
    Counter,lru_cache,BASE,ROOT,DONE,PLAN,config,validate,path,page,DELAY,ATTRIBUTION)
import value_wikiclock
from html import unescape
from urllib.parse import urlsplit
import re

STORED=ROOT/'items.json'
READY=BASE/'items.json'
LINK=re.compile(r'\[((?:https?:)?//[^\s\[\]<>]+)(?:[ \t]+[^\[\]]*)?\]',re.IGNORECASE)
ALIAS=re.compile(r'\[\[([^\[\]]+)\]\]')
COMMENTS=re.compile(r'<!--.*?-->',re.S)
TAGS=re.compile(r'</?(?:small|strong|i|b|sup|sub|span|em|u|s|br)(?:\s+[^<>]*)?/?>',re.I)
ROW=re.compile(r'^(\*+)\s*(.+)$')
HEAD=re.compile(r"^(?:;|'{3}|={2,})\s*(.*?)(?:'{3}|={2,})?\s*$")
UNCLEAN=re.compile(r'\{|\}|\[|\]|<|>|https?://|//|___|\|',re.I)
TOKENS=re.compile(r'\w+',re.UNICODE)
MAX_LEN=880
MINIMUM=5


def space(s):return ' '.join(s.split())


def clean(s):
    def plain(m):
        k=m.group(1)
        return k.split('|')[-1].strip()
    t=unescape(TAGS.sub('',s))
    t=ALIAS.sub(plain,t)
    return space(re.sub("'{2,5}",'',t))


def url(v):
    if v.startswith('//'):v='https:'+v
    v=unescape(v)
    try:e=urlsplit(v)
    except ValueError:return ''
    if e.scheme not in ('http','https')or not e.hostname or e.username or '.'not in e.hostname:return ''
    return v


def line(raw):
    links=tuple(dict.fromkeys(v for x in LINK.findall(raw)if(v:=url(x))))
    body=clean(LINK.sub('',raw))
    if UNCLEAN.search(body):return '',links
    return body,links


def parse(cut,snapshot):
    counts=Counter();rows=[]
    if snapshot['status']!='ok':return rows,dict(missing=1)
    assert snapshot['timestamp']+DELAY==snapshot['ready']<cut
    v=COMMENTS.sub('',snapshot['content'])
    parents={};section='';seen=set()
    for no,source in enumerate(v.splitlines()):
        source=source.strip()
        h=HEAD.match(source)
        if h:
            text=clean(h.group(1));section=text if not UNCLEAN.search(text)else ''
            parents={}
            continue
        p=ROW.match(source)
        if not p:continue
        level=len(p.group(1));body,links=line(p.group(2))
        parents={i:a for i,a in parents.items()if i<level}
        counts['bullets']+=1
        if not body:
            counts['unclean']+=1
            continue
        if not links:
            counts['no_reference']+=1
            if len(body)<=180:parents[level]=body
            continue
        if len(TOKENS.findall(body))<MINIMUM:
            counts['too_short']+=1
            continue
        fields=list(dict.fromkeys(x for x in [section,*parents.values()]if x))
        subject=' / '.join(fields)
        if len(body)>MAX_LEN or len(subject)>MAX_LEN:
            counts['long']+=1
            continue
        identity=digest(body.casefold())
        if identity in seen:
            counts['duplicate']+=1
            continue
        seen.add(identity)
        rows.append(dict(cut=cut,revision=snapshot['revision'],source=snapshot['source'],line=no,
               news_clock=snapshot['timestamp'],ready=snapshot['ready'],credits=snapshot['credits'],
               subject=subject,section=section,body=body,links=list(links),key=identity))
    counts['retained']=len(rows)
    assert counts['bullets']==sum(counts.values())-counts['bullets']
    return rows,dict(counts)


def setup():
    d=config()
    assert read(DONE)['scope']['plan']==sha(PLAN)
    return dict(collector=sha(Path(value_wikiclock.__file__)),parser=sha(Path(__file__)),
         snapshots=sha(DONE),minimum=MINIMUM,maximum=MAX_LEN,seed=SEED,cutoffs=len(d['clocks']),
         attribution=ATTRIBUTION,kind='complete cited community summaries, not publisher articles')


def build():
    tic=monotonic();cfg=setup()
    if READY.exists():load();return
    files=read(DONE)['scope']['files']
    report=[];all_={};tally=Counter()
    for t in config()['clocks']:
        assert sha(path(t))==files[str(t)]
        d=validate(t)
        rows,counts=parse(t,d)
        all_[str(t)]=rows
        tally.update(counts)
        report.append(dict(cut=t,revision=d.get('revision',0),ready=d.get('ready',0),
            bullets=counts.get('bullets',0),units=len(rows),links=sum(len(a['links'])for a in rows)))
    if not STORED.exists():publish(STORED,dict(cfg=cfg,rows=all_,hash=digest(all_)))
    g=read(STORED);assert g['cfg']==cfg and g['hash']==digest(all_)==digest(g['rows'])
    publish(READY,dict(cfg=cfg,file=sha(STORED),tally=dict(tally),table=table(READY.with_suffix('.csv'),report),
                  seconds=monotonic()-tic,utc=utc()))
    print(utc(),dict(tally),round(monotonic()-tic,2))


@lru_cache(1)
def load():
    h=read(READY)
    assert h['cfg']==setup()and h['file']==sha(STORED)and h['table']==sha(READY.with_suffix('.csv'))
    d=read(STORED)
    assert d['cfg']==h['cfg']and digest(d['rows'])==d['hash']
    return {int(k):v for k,v in d['rows'].items()}


def sample():
    counts=Counter();cases=Counter()
    for t in config()['clocks']:
        if not path(t).exists():continue
        rows,c=parse(t,validate(t))
        counts.update(c)
        cases.update(x['section']for x in rows)
    print(dict(counts),cases.most_common(8))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('sample','parse','verify'))
    {'parse':build,'sample':sample,'verify':load}[parser.parse_args().action]()
