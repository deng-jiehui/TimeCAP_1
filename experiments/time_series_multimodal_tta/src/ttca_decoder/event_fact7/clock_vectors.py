"""Only the two new, answer-blind sets of questions. Original vectors remain read-only."""
from clock_query import *
from index_facts import texts as initial
import index_facts,embed
from unittest.mock import patch


def texts(tag,stage):
    assert stage=="dev"
    if tag!="clocked":
        yield from initial(tag,stage)
        return
    for t in TASKS:
        for phase in STAGES:
            for item in queries(t,phase).values():
                if item["status"]=="search":yield formatted(item["query"])


def ready():
    use()
    assert SUMMARY_QUERY.is_file() and MARK.is_file()
    with patch.object(index_facts,"texts",texts):
        return {tag:validate(tag) for tag in ("catalogue","grounded","clocked")}


def add(physical):
    assert MARK.is_file() and SUMMARY_QUERY.is_file() and not MANIFEST.exists()
    use()
    with patch.object(embed,"items",texts):
        for tag in ("grounded","clocked"):
            embed.ingest(tag,"dev",physical)
    print(ready())


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--physical",type=int,choices=(0,1),required=True)
    add(parser.parse_args().physical)
