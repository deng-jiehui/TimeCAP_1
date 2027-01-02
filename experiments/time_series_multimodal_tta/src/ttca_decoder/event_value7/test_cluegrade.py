import unittest
from test_cluereplay import scenario
from value_cluereplay import book,ROUTINE
from value_cluegrade import (np,TASKS,PRIMARY,OTHER,ACTUAL,MUTE,TITLE,ADAPT,MATCH,STAGES,
    EFFECTS,FACTORS,CROSS,bootstrap,changes)


def simulated():
    z,v,r,h=scenario()
    q=book(z,v,r,h,STAGES[0])
    # Seven synthetic series, unrelated to the task observations.
    x={};n=32
    labels=np.append(q['arms'],ROUTINE)
    g=np.arange(n)%2
    p=np.tile([.7,.3],(len(labels),3,n,1))
    for j,key in enumerate(labels):
        if key in (FACTORS[1],FACTORS[3],ACTUAL):p[j,:,g==1,:]=[.35,.65]
    dates=np.array(['2001-'+str(j//28+1).zfill(2)+'-'+str(j%28+1).zfill(2)for j in range(n)])
    return dict(p=p,pred=p.argmax(-1),times=np.arange(n),ids=dates,dates=dates,arms=labels,
            articles=np.ones((len(p),n),bool),key=np.full((len(p),n),'same'),field=np.zeros((len(p),n),int),
            stages=np.where(np.arange(n)<16,*STAGES)),g


class Metric(unittest.TestCase):
    def test_cross(self):
        d,y=simulated()
        stats=bootstrap({t:d for t in TASKS},{t:y for t in TASKS},reps=30,blocks=(8,))
        select=[r for r in stats['cross']if r['task']=='equal7'and r['setting']=='no_quantity']
        e={r['effect']:r['f1']for r in select}
        self.assertEqual(len(e),3)
        self.assertAlmostEqual(e['topic'],2/3)
        self.assertAlmostEqual(e['phrasing'],0.)
        self.assertAlmostEqual(e['interaction'],0.)
        self.assertEqual(sum(bool(r['primary'])for r in stats['paired']),len(PRIMARY))

    def test_churn(self):
        d,y=simulated()
        r=changes(TASKS[0],d,y)
        self.assertEqual(len(r),2*(len(PRIMARY)+len(OTHER)))
        summary=[x for x in r if x['left']==ACTUAL and x['right']==MUTE]
        self.assertEqual(sum(z['fixes']for z in summary),16)
        self.assertEqual(sum(z['same_return_changed']for z in summary),16)


if __name__=='__main__':unittest.main()
