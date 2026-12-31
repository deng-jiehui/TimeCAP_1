"""All open proposals use the same deterministic 9B. Search remains forbidden during this step."""
from replay_writer import INIT,ALT,generate,ArgumentParser,PARTS
from replay_plan import contract

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('part',choices=PARTS)
    p.add_argument('--physical',type=int,choices=(0,1),required=True)
    opts=p.parse_args()
    contract()
    generate(opts.part,[(INIT,None),(ALT,None)],opts.physical,'base')
