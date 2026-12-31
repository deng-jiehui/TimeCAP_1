"""CPU invariants for new retrieval and assignment. No target labels or GPU."""
from replay_data import check, each, SEEDS, SPEC, SEED, data, PARTS, TASKS, np, os, stamp
from replay_archive import signature, split_body, attributes
from replay_retrieve import Retriever, query, vector_text
from replay_read import change, question, TEXT, TITLE
from replay_writer import decode, prompt
from replay_plan import earlier, contract, ends
from opening import stamp as cutoff_label


def simple():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert decode('STOP')==('stop','')
    assert decode(' https://example.org')[0]=='invalid'
    assert decode('one\ntwo')[0]=='invalid'
    assert decode('search: Alpha changing conditions')[1]=='Alpha changing conditions'
    text='One '+('fresh snow advisory. '*207)+'End'
    ranges=list(split_body(text))
    assert ranges[0][0]==0 and ranges[-1][-1]==len(text)
    assert all(a<c<b<d for (a,b),(c,d) in zip(ranges,ranges[1:]))
    assert all(0<y-x<=1500 for x,y in ranges)
    k=TASKS[0]
    def raw(s,ts):
        return dict(ts=ts,stream='news',issuer='report',title='bulletin',body=s,ranges=list(split_body(s)))
    docs={'first':raw('snow at the airport',300),'second':raw('tax on imports',350)}
    d={}
    args={}
    for j,(name,doc) in enumerate(docs.items()):
        w=np.eye(2)[j]
        d[signature(vector_text(doc,0))]=w
        d[signature(query(doc['body']))]=w
        args[name]=('search',doc['body'])
    r=dict(items=list(docs),task=k,cut=400,start=400,end=600)
    engine=Retriever(docs,d)
    both=engine.find(r,args)
    for name in docs:
        alone=engine.find(r,{name:args[name]})
        assert both[name]==alone[name] and both[name]['article']==name
    assert engine.find(dict(r,items=[]),args)['first']['status']=='empty'
    assert engine.find(r,dict(first=('stop','')))['first']['status']=='stop'
    assert 'snow at the airport' in question(r,docs['first'],0,TEXT)[0]
    assert 'snow at the airport' not in question(r,docs['first'],0,TITLE)[0]
    try:
        question(dict(r,cut=300),docs['first'],0,TEXT)
    except AssertionError:
        pass
    else:
        raise AssertionError('same-time source should be inadmissible')
    p=np.array([[.75,.25],[.6,.4],[.4,.6]])
    assert not change(p,None).any() and not change(p,[0.,0.,1.]).any()
    delta=change(p,[.05,.55,.4])
    assert (delta[:,1]>0).all()
    for w in np.linspace(0,1,11):
        assert np.min(p+delta*w)>=0
        np.testing.assert_allclose((p+delta*w).sum(-1),1)
    one=np.array([0,1])
    marginal=2*((one-p)*delta).sum(-1)
    eps=1.e-6
    measured=(((one-p)**2).sum(-1)-((one-p-eps*delta)**2).sum(-1))/eps
    np.testing.assert_allclose(measured,marginal,atol=1.e-6)
    print('scope, retrieval invariance, title masking, null response, marginal utility OK')


def clock():
    contract()
    n=late=0
    for s in PARTS:
        for t,i in each(s):
            cut,start,end=attributes(t,s,i)
            assert cut<=start<end
            text=prompt(t,s,i)
            assert "Cutoff: "+cutoff_label(cut)+"." in text and stamp(start) in text and stamp(end) in text
            late+=cut<start
            n+=1
        if s!='fit':
            for t in TASKS:
                for prev in earlier(t,s):
                    assert ends(prev,'fit')<int(data(t,s)['times'][0])
    assert late==20 and n==sum(check()['counts'].values())
    print(n,'verified archive cutoffs and all training blocks with',late,'conservative early cutoffs')


if __name__=='__main__':
    simple()
    clock()
