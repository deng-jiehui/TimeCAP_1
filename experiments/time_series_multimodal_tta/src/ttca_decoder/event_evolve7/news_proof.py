"""Additional issue vectors in the experiment's private database."""
from news_print import *


@lru_cache(maxsize=1)
def verify_appendix():
    attach()
    doc=read(manifest("printed"))
    keys=list(dict.fromkeys(code(x)for x in new_items()))
    assert doc["spec"]["ids"]==digest(keys)
    state=sha256()
    for k in keys:state.update(vector_table()[k].tobytes())
    assert state.hexdigest()==doc["hash"]
    return sha(manifest("printed"))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--physical",type=int,required=True,choices=(0,1))
    args=cli.parse_args()
    if not manifest("printed").exists():
        assert not PLAN.exists()
        attach()
        with patch.object(embed,"items",new_items):
            # Physical 0/1 mapped to logical 2/3, verified RTX 3090 only.
            embed.ingest("printed","dev",args.physical)
    print(verify_appendix())
