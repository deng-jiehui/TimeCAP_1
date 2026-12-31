"""One common search and one contiguous passage for each action, with an immutable routing ledger."""
from replay_data import (OUT, PARTS, SEEDS, SEED, SPEC, each, data, sha, utc, digest, publish, read, ready, np,
                         FROZEN, monotonic, Counter, ArgumentParser, Path, clean, table, lru_cache)
from replay_index import query, auto, ingest, check_vectors, BOOK, META, documents, section, vector_text
from replay_archive import signature, archive, MANIFEST, file_at
from replay_writer import INIT, ALT, filename, rows, decode
from replay_plan import PLAN, contract, AUTOMATIC, TARGET, MAIN, SHUFFLE
from archive_search import words
from source_scope import allowed, locations, scope
import math

LOOKUPS=OUT/'search'
RAW=(AUTOMATIC,TARGET,INIT,ALT)


def choice_path(s):
    return OUT/'choices'/(s+'.json')


def query_mark(s):
    return META/('query_'+s+'.json')


def actions_path(s):
    return LOOKUPS/s/'actions.json'


def requests_path(s):
    return LOOKUPS/s/'returned.json'


def flavors(s):
    return (INIT,ALT)


def queries(s):
    before=[rows(s,tag) for tag in flavors(s)]
    for idx,(t,i) in enumerate(each(s)):
        z=data(t,s)
        uid=str(z['ids'][i])
        args={AUTOMATIC:('search',auto(t,s,i)),TARGET:('search',SPEC[t]['question'])}
        for tag,group in zip(flavors(s),before,strict=True):
            row=group[idx]
            assert (row['id'],row['i'],row['t'],row['cut'])==(uid,i,t,z['times'][i])
            args[tag]=decode(row['raw'])
            assert args[tag]==(row['status'],row['query'])
        yield uid,args


def query_text(s):
    for uid,requests in queries(s):
        for tag in flavors(s):
            _,q=requests[tag]
            if q:
                yield query(q)


def before(s):
    return {tag:sha(filename(s,tag)) for tag in flavors(s)}


def route(s):
    contract()
    assignment=None
    groups=None
    if s!='fit':
        assignment=sha(choice_path(s))
        choices=read(choice_path(s))
        assert choices['spec']['plan']==sha(PLAN) and choices['spec']['requests']==before(s)
        groups=choices['rows']
    spec=dict(query=before(s),choice=assignment,plan=sha(PLAN),search=sha(Path(__file__)),part=s)
    path=actions_path(s)
    if ready(path,spec):
        return read(path)['rows']
    assert not FROZEN.exists() and not requests_path(s).exists()
    records=[]
    for j,(uid,args) in enumerate(queries(s)):
        choices={}
        if groups is not None:
            src=groups[j]
            assert src['id']==uid
            choices=src['choices']
            for arm in (MAIN,SHUFFLE,'other'):
                assert len(choices[arm])==len(SEEDS) and set(choices[arm])<=set(flavors(s))
        records.append(dict(id=uid,choices=choices,requests=args))
    publish(path,dict(spec=spec,rows=records,utc=utc()))
    return records


class Retriever:
    """Passage cosine + lexical match. Compute document frequencies within the current as-of pool."""
    def __init__(self,docs,embeddings):
        self.docs=docs
        self.embeddings=embeddings

    @lru_cache(7000)
    def details(self,u):
        d=self.docs[u]
        text=[vector_text(d,j) for j in range(len(d['ranges']))]
        vectors=np.stack([self.embeddings[signature(s)] for s in text])
        bags=[Counter(words(s)) for s in text]
        sizes=[sum(b.values()) for b in bags]
        return vectors,bags,sizes

    def find(self,r,args):
        usable=[(tag,q) for tag,(status,q) in args.items() if status=='search']
        result={k:dict(status=st,article='',passage=-1,body='',published=0) for k,(st,q) in args.items()}
        ids=r['items']
        if not ids or not usable:
            for tag,_ in usable:
                result[tag]['status']='empty'
            return result
        tags,texts=zip(*usable,strict=True)
        y=np.array([self.embeddings[signature(query(q))] for q in texts])
        terms=[set(x for x in words(q) if len(x)>2) for q in texts]
        all_terms=set().union(*terms)
        # Neither the eligible items, nor document frequency nor the score of a fixed query
        # depends on what other policies are being evaluated alongside that query.
        ids_p,age,emb,counts,lengths=[],[],[],[],[]
        for uid in ids:
            vec,bags,sizes=self.details(uid)
            ids_p.extend((uid,j) for j in range(len(bags)))
            age.extend([math.log1p((r['cut']-self.docs[uid]['ts'])/86400)]*len(bags))
            emb.append(vec)
            counts.extend(bags)
            lengths.extend(sizes)
        vectors=np.concatenate(emb)
        normal=1.2*(.25+.75*np.array(lengths)/max(1.,np.mean(lengths)))
        lex=np.zeros((len(tags),len(counts)))
        hits={w:[] for w in all_terms}
        for m,b in enumerate(counts):
            for word in all_terms.intersection(b):
                hits[word].append((m,b[word]))
        for w,items in sorted(hits.items()):
            if not items:
                continue
            m,c=np.array(items).T
            idf=math.log((len(counts)+1)/(.5+len(c)))
            sc=idf*2.2*c/(c+normal[m])
            for j,ts in enumerate(terms):
                if w in ts:
                    lex[j,m]+=sc
        lex/=np.maximum(1.,lex.max(axis=1,keepdims=True))
        for j,tag in enumerate(tags):
            score=vectors@y[j]+.2*lex[j]-.04*np.array(age)
            best=int(np.argmax(np.round(score,7)))
            u,idx=ids_p[best]
            d=self.docs[u]
            assert 0<r['cut']-d['ts']<=file_at(d) and allowed(locations(r['task']),scope(d))
            result[tag].update(article=u,passage=idx,body=signature(section(d,idx)),published=d['ts'],
                               issuer=d['issuer'],score=float(score[best]))
        return result


def retrieve(part):
    start=monotonic()
    actions=route(part)
    path=requests_path(part)
    spec=dict(actions=sha(actions_path(part)),archive=sha(MANIFEST),reader_index=sha(BOOK),
        query_index=sha(query_mark(part)),code=sha(Path(__file__)),seed=SEED,
        rank='Qwen3-Embedding-0.6B passage cosine + .20 local normalized BM25 - .04 log(1+age_days)')
    if ready(path,spec):
        print('checked frozen lookups',part)
        return
    assert not FROZEN.exists()
    db=archive()
    print(utc(),'verifying shared embeddings',flush=True)
    index=check_vectors(documents(),BOOK)
    incoming=check_vectors(query_text(part),query_mark(part))
    assert read(query_mark(part))['spec']['training']==before(part)
    for k in index.keys() & incoming.keys():
        np.testing.assert_array_equal(index[k],incoming[k])
    index.update(incoming)
    engine=Retriever(db['docs'],index)
    result=[]
    counts=Counter()
    for j,a in enumerate(actions):
        r=db['views'][a['id']]
        assert r['part']==part
        responses=engine.find(r,a['requests'])
        if j%97==0:
            for tag in a['requests']:
                assert responses[tag]==engine.find(r,{tag:a['requests'][tag]})[tag]
        for tag,h in responses.items():
            counts[tag+'/'+h['status']]+=1
        result.append(dict(id=a['id'],task=r['task'],i=r['i'],cut=r['cut'],hits=responses))
        if j%100==0:
            print(utc(),part,'retrieved',j+1,len(actions),round(monotonic()-start,2),flush=True)
    publish(path,dict(spec=spec,rows=result,status=dict(counts),utc=utc(),seconds=monotonic()-start))
    print('final lookups',part,dict(counts))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=['embed','search','route'])
    p.add_argument('part',choices=PARTS)
    p.add_argument('--physical',type=int,choices=(0,1))
    arg=p.parse_args()
    if arg.job=='embed':
        assert arg.physical in (0,1)
        ingest('query_'+arg.part,query_text(arg.part),arg.physical,before(arg.part))
    elif arg.job=='route':
        print(len(route(arg.part)))
    else:
        retrieve(arg.part)
