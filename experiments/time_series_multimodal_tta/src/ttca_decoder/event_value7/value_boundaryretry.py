"""Verify the previous stage in its own namespace before invoking the common writer."""
from value_boundaryappeal import PHASES,ArgumentParser,TERMS,cases,execute,THIRD,sha,Path,REPLAY,path,utc,publish,read


def run(s,k,physical):
    if k!='plan':
        cases(s)
        flag=THIRD/s/'writer.json'
        spec=dict(code=sha(Path(__file__)),input=sha(path(s,REPLAY)))
        if k in ('0','1'):
            flag=flag.with_name('writer_'+k+'.json')
        if not flag.exists():publish(flag,dict(spec=spec,utc=utc()))
        assert read(flag)['spec']==spec
    execute(s,k,physical)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    p.add_argument('step',choices=('plan','seal','embed','resolve',TERMS,'0','1'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    run(a.phase,a.step,a.physical)
