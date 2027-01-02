"""Prepare a new study or resume its unfinished stage without access to calibration labels."""
from value_reuse import ArgumentParser,train,reserve_all,utc,CLOSE


def experiment(name):
    if name=='rematch':
        import value_warrantseq
        return value_warrantseq
    raise ValueError(name)


def run(exp,s):
    if s=='catalogue':
        for t,r in exp.menus().items():
            print(utc(),t,len(r['forms']),len(r['options'][exp.BOTH]),flush=True)
    elif s=='learn':print(utc(),train(exp)['seconds'])
    else:print(utc(),reserve_all(exp,s)['seconds'])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('study')
    p.add_argument('stage',choices=('catalogue','learn',CLOSE,'review'))
    a=p.parse_args()
    run(experiment(a.study),a.stage)
