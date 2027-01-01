"""Use the unchanged factorial estimator and comparison families on current publications."""
from value_dailytrade import TRIAL,LEDGER,ArgumentParser,ROUTES,ALONE,PREFERRED,ROBOT,TARGETS
from value_family import evaluate
import value_bodyfactor
from unittest.mock import patch


def contrasts():
    main=[];terms=[]
    for base in ROUTES:
        def name(key):return base+'_'+key
        def joint(left,*right):main.append(','.join(name(v)if v else base for v in (left,*right)))
        joint('both','','machine','paired','agent','both_header','both_trained_header',
              'both_use','both_removed','both_relearned')
        joint('agent','','matched','machine','agent_header','agent_trained_header','forced',
              'agent_use','agent_removed','agent_relearned','plain')
        joint('machine','','machine_removed','machine_relearned','opportunity')
        joint('forced','robot','forced_unscaled')
        joint('forced_unscaled','robot_unscaled')
        for owner in TARGETS:
            def words(label,*parts):
                terms.append(','.join(name(owner+'_'+label+'_'+v+'_common')for v in parts))
            words('purchase','revised_words','initial','initial_words','revised')
            words('purchase','revised','initial')
            words('purchase','initial_words','initial')
            words('lexical','updated','updated_bag')
            words('lexical','old','old_bag')
            words('feedback','scored','unlabelled','misleading')
            words('background','example','no_sign','no_example','shuffled')
    return dict(readers=main,terms=terms)


def run(test):
    if test=='effects':
        with patch.multiple(value_bodyfactor,TRIAL=TRIAL,LEDGER=LEDGER):value_bodyfactor.run()
    else:evaluate(TRIAL,test,contrasts()[test])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('test',choices=('effects',*contrasts()));run(p.parse_args().test)
