"""One lexical pass over a public catalogue. The training explorer logs a representative of every available genre."""
from value_data import (OUT,CACHE,PARTS,TASKS,SEEDS,SEED,np,Path,read,publish,digest,sha,utc,
                     monotonic,DAY,ArgumentParser,defaultdict,lru_cache,table,Counter)
from value_books import catalogue,check,RECORD
from value_index import queries,section,signature,PROMPTS
from value_writer import spec
from value_sources import save
from archive_search import words
from math import log
import gzip,json,re

ROOT=OUT/'catalogue/exposure'
STORE=CACHE/'offers'
ANCHOR='target'
AUTOMATIC='public'
REMEMBER=('quote','headline','source','issuer','when','article','passage','body','published')


def prompt(args):
    return args[ANCHOR][1]+' Latest published forecast or advance notice, exact local time and probability.'


def search_requests(args):
    return {**args,AUTOMATIC:('search',prompt(args))}


def terms(s):return [v for v in words(s)if len(v)>2 and not v.isdigit()]


class Lexical:
    """BM25 computed on each as-of collection. Other submitted queries cannot influence a ranking."""
    def __init__(self,docs):self.docs=docs

    @lru_cache(3000)
    def bags(self,key):
        d=self.docs[key]
        return [Counter(terms(d['title']+' '+section(d,k)))for k in range(len(d['ranges']))]

    def rank(self,r,requests):
        items=[];bags=[];recency=[]
        for uid in r['items']:
            age=(r['cut']-self.docs[uid]['ts'])/DAY
            assert age>0
            tokens=self.bags(uid)
            items.extend((uid,j)for j in range(len(tokens)))
            bags.extend(tokens)
            recency.extend([log(1.+age)]*len(tokens))
        sizes=np.array([sum(b.values())for b in bags])
        norm=1.2*(.25+.75*sizes/max(1.,sizes.mean()))
        lookup=defaultdict(list)
        for q,(status,text) in requests.items():
            if status=='search':
                for word in set(terms(text)):lookup[word].append(q)
        valid=set(lookup)
        scores={q:np.zeros(len(items)) for q in requests}
        inverted=defaultdict(list)
        for j,b in enumerate(bags):
            for term in valid.intersection(b):inverted[term].append((j,b[term]))
        for token in sorted(inverted):
            j,c=np.asarray(inverted[token],dtype=int).T
            idf=log((len(bags)+1)/(.5+len(j)))
            addition=idf*2.2*c/(c+norm[j])
            for q in lookup[token]:scores[q][j]+=addition
        for q in scores:
            scores[q]=scores[q]/max(1.,scores[q].max())-.04*np.asarray(recency)
        return items,scores

    def hit(self,items,index,score):
        key,j=items[index]
        d=self.docs[key]
        return dict(article=key,passage=j,body=signature(section(d,j)),published=d['ts'],
                    status='search',issuer=d['issuer'],score=float(score))

    def search(self,r,requests,explore):
        items,ranks=self.rank(r,requests)
        hits={}
        for q,score in ranks.items():
            status=requests[q][0]
            if status!='search':
                hits[q]=dict(article='',passage=-1,body='',published=0,status=status)
                continue
            order=np.argsort(-score,kind='stable')
            hits[q]=self.hit(items,order[0],score[order[0]])
            if explore and q==ANCHOR:
                for i in order:
                    key,j=items[i]
                    genre='genre/'+self.docs[key]['stream']
                    if genre not in hits:hits[genre]=self.hit(items,i,score[i])
        return hits


def path(stage):return STORE/(stage+'.json.gz')


def mark(stage):return ROOT/stage/'complete.json'


def source(stage):
    return dict(stage=stage,catalogue=sha(RECORD),finder=sha(Path(__file__)),
                requests=digest(list(queries(stage))),seed=SEED,limit=1500,
                outside='all available genres during training exploration and audit only')


def brief(r,d,j):
    check(r,d)
    text=section(d,j)
    assert len(text)<=1500 and d['ts']<r['cut']
    return dict(quote=text,headline=d['title'],source=d['stream'],issuer=d['issuer'],
              when=d.get('origin')=='validity',article=d['uid'],passage=j,body=signature(text),
              published=d['ts'])


def run(stage):
    tic=monotonic()
    spec_=source(stage)
    if mark(stage).exists():
        assert read(mark(stage))['spec']==spec_ and read(mark(stage))['data']==sha(path(stage))
        return
    assert not (OUT/'frozen.json').exists()
    db=catalogue()
    docs=db['docs']
    engine=Lexical(docs)
    seen={};rows=[]
    counts=defaultdict(Counter)
    for i,(uid,args) in enumerate(queries(stage)):
        r=db['views'][uid]
        assert r['part']==stage
        queries_=search_requests(args)
        outcomes=engine.search(r,queries_,True)
        pointers={}
        for q,hit in outcomes.items():
            if not hit['article']:continue
            k=hit['article']
            key=digest([k,hit['passage']])
            if key not in seen:seen[key]=brief(r,docs[k],hit['passage'])
            assert hit['body']==seen[key]['body'] and k in r['items']
            pointers[q]=key
            if q in queries_:counts[r['task'],q][seen[key]['source']]+=1
        assert len([a for a in pointers if a.startswith('genre/')])>0
        rows.append(dict(id=uid,task=r['task'],time=r['cut'],options=pointers,queries=queries_))
        if i%256==0:print(utc(),stage,i,len(seen),round(monotonic()-tic,1))
    items=[dict(task=t,query=q,genre=g,hits=n)for (t,q),vals in counts.items()for g,n in vals.items()]
    pack=dict(records=rows,choices=seen)
    save(path(stage),gzip.compress(json.dumps(pack,sort_keys=True).encode(),mtime=0))
    publish(mark(stage),dict(spec=spec_,data=sha(path(stage)),n=len(rows),unique=len(seen),utc=utc(),
          table=table(mark(stage).parent/'distribution.csv',items),seconds=monotonic()-tic))


@lru_cache(3)
def offers(stage):
    rec=read(mark(stage))
    assert rec['data']==sha(path(stage)) and rec['spec']==source(stage)
    data=json.loads(gzip.decompress(path(stage).read_bytes()))
    return {r['id']:r for r in data['records']},data['choices']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    run(p.parse_args().stage)
