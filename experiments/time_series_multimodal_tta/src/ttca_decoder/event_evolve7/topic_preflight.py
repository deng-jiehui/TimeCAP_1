"""CPU-only unit test of the real tokenizer and conditional suffix budget. No experimental prediction."""
from topic_factor import *
from transformers import AutoTokenizer
from inference import MODEL


class Stub:
    def __init__(self,tok):
        self.lm_head=SimpleNamespace(weight=torch.empty(0))
        self.config=SimpleNamespace(max_position_embeddings=2048)
        self.tok=tok

    def generate(self,input_ids,attention_mask,do_sample,temperature,top_p,top_k,num_beams,max_new_tokens,
             pad_token_id,stopping_criteria,**kwargs):
        assert not do_sample and top_p==1.0 and temperature is None and top_k is None and num_beams==1
        alive=torch.ones(len(input_ids),dtype=torch.bool)
        unit=self.tok.encode(" signal",add_special_tokens=False)
        assert len(unit)==1
        for _ in range(max_new_tokens):
            n=torch.where(alive,unit[0],pad_token_id)
            input_ids=torch.cat([input_ids,n[:,None]],dim=1)
            alive&=~stopping_criteria(input_ids,None)
        assert not alive.any()
        return input_ids


def test_budget():
    torch.set_num_threads(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    tok=AutoTokenizer.from_pretrained(MODEL,padding_side="left",local_files_only=True)
    model=SimpleNamespace(tok=tok,model=Stub(tok))
    prefixes={"a":"Background |","b":"A changed local news development |"}
    records=batcher(model,prefixes)([(0,k,0,"What should we look for? "+k)for k in prefixes])
    for key,n,out,n_in,n_out in records:
        assert n_in>0 and not n
        pre=prefixes[key]
        assert json.loads(out)==pre+" signal"*n_out
        assert n_out+len(tok.encode(pre,add_special_tokens=False))==LIMIT
    count=0
    counts=Counter()
    for seed in SEEDS:
        heads=read(SELECTED/"second"/(new_tag(PRIZE,seed)+".json"))["leads"]
        for a,b in zip(heads,cold("second",BASIC),strict=True):
            assert a["id"]==b["id"]
            for x,y in ((a,b),(b,a)):
                op,prefix_=choice(x["raw"],y["raw"])
                counts[op]+=1
                if op=="continue":
                    ids=tok.encode(prefix_,add_special_tokens=False)
                    assert tok.decode(ids)==prefix_
                    assert len(ids)<LIMIT
                count+=1
    assert count==2*3*sum(len(phases(t,"second"))for t in TASKS)
    print("Two independent row budgets, matched prefixes and route coverage",count,counts)


if __name__=="__main__":
    test()
    test_budget()
