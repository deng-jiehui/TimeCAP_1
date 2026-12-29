"""Deterministic CPU checks including one signed bulletin with counterfactual requests."""
from dataclasses import replace
from time import monotonic
from unittest import TestCase, main
import numpy as np

from scope_io import (HERE, OUT, PRE, SEED, sha, utc, publish, table, read, verify_files,
                      earlier_prediction, docs)
from archive_facts import areas, extract, Piece, Evidence
from scope_check import (Request, reason, scoped, MATCHED, WRONG_SUBJECT, OBSERVED, FUTURE, INVALID,
                         NO_OVERLAP, UNSPECIFIED, REASON)
from evidence_bound import apply
from delta_config import time_indices, matrix
from scope_preflight import parts, truth

CHECKS = OUT / "checks/complete.json"


class ScopeTest(TestCase):
    def test_real_bulletin(self):
        start = monotonic()
        records = docs()
        t = "weather_hs"
        z = earlier_prediction(t)
        i = list(z["ids"]).index("weather_hs_15288")
        s = list(z["seeds"]).index(2024)
        cut = int(z["times"][i])
        slot = (0, s, i, 0)
        col = z["columns"][slot]
        j = time_indices(t,"check")[i]
        raw = matrix("policy",t,"impact")
        self.assertEqual(raw["ids"][j], z["ids"][i])
        number = z["documents"][slot]
        self.assertEqual(raw["slots"][j,col], number)
        d = records[number]
        self.assertEqual(d["uid"], "aab79cb2665a49a5e830b0d3")
        e = extract(d)
        self.assertEqual(e.available,cut-540)
        self.assertEqual(e.parts[0].right,cut+900)
        prior = z["p"][list(z["arms"]).index("base"),s,i][None]
        logits = raw["logits"][j,col][None,None]
        age = np.array([[z["age"][slot]]])
        # Binary centered effect exactly represented by its archived scalar projection.
        effect = np.array([[[-.5,.5]]])*z["value"][slot]
        old = z["p"][list(z["arms"]).index("bounded_active"),s,i]
        req = Request(areas(t),cut,cut,cut+86400)
        variations = [("same",req,MATCHED),
                      ("different_city",replace(req,subjects=areas("weather_ny")),WRONG_SUBJECT),
                      ("starts_at_end",replace(req,start=cut+900,end=cut+900+86400),NO_OVERLAP),
                      ("later_window",replace(req,start=cut+3600,end=cut+90000),NO_OVERLAP)]
        rows = []
        for key, request, expected in variations:
            code = reason(e,request)
            self.assertEqual(code,expected)
            q,info = scoped(prior,logits,age,effect,np.array([[code]]))
            if code == MATCHED:
                self.assertGreater(q[0,1],prior[0,1])
                np.testing.assert_allclose(q[0],old,rtol=0,atol=1.e-12)
                self.assertLessEqual(info["strength"][0,0],info["cap"][0,0])
            else:
                self.assertEqual(q.tobytes(),prior.tobytes())
            rows.append(dict(case=key, doc=int(number), id=d["uid"], available=e.available,
                cut=cut, targets=sorted(request.subjects), start=request.start, end=request.end,
                prior=prior[0].tolist(), posterior=q[0].tolist(), exact=q.tobytes()==prior.tobytes(),
                projected=z["value"][slot], strength=info["strength"][0,0], reason=REASON[code]))
            print(key,REASON[code],prior[0,1],q[0,1])
        self.assertEqual(reason(extract(records[3560]),req),FUTURE)
        for doc_id, origin in ((2871,"weather_hs_13488"),(3560,"weather_hs_16080")):
            when = int(z["times"][list(z["ids"]).index(origin)])
            self.assertEqual(reason(extract(records[doc_id]),Request(areas(t),when,when,when+86400)),OBSERVED)
        self.assertEqual(reason(replace(e,available=cut),req),FUTURE)
        self.assertEqual(reason(replace(e,parts=()),req),INVALID)
        s_hash = sha(HERE / "scope_check.py")
        files = {"bulletin.csv":table(CHECKS.parent/"bulletin.csv",rows)}
        if CHECKS.exists():
            note = verify_files(CHECKS)
            self.assertEqual(note["module"],s_hash)
            self.assertEqual(note["test"],sha(HERE / "test_scope.py"))
        else:
            publish(CHECKS,dict(files=files, module=s_hash, test=sha(HERE/"test_scope.py"),
                source=sha(PRE),utc=utc(), seconds=monotonic()-start,
                scope="single recorded 9B vote retained, only the request changes; no new generation"))

    def test_separate_segments_cannot_jointly_qualify(self):
        req = Request(frozenset({"x"}),100,100,160)
        left = Piece(frozenset({"x"}),90,100)
        other = Piece(frozenset({"y"}),90,150)
        e = Evidence(99,"interval",(left,other))
        self.assertEqual(reason(e,req),NO_OVERLAP)
        self.assertEqual(reason(replace(e,parts=(replace(left,left=160,right=200),)),req),NO_OVERLAP)
        self.assertEqual(reason(replace(e,parts=(replace(left,left=159,right=161),)),req),MATCHED)
        self.assertEqual(reason(replace(e,parts=(replace(left,left=None,right=101),)),req),MATCHED)
        self.assertEqual(reason(replace(e,parts=(replace(left,left=100,right=None),)),req),MATCHED)
        self.assertEqual(reason(replace(e,parts=(replace(left,left=109,right=108),)),req),NO_OVERLAP)
        self.assertRaises(ValueError,Request,frozenset(),100,90,160)

    def test_neutral_rejections_do_not_dilute_valid_evidence(self):
        rng = np.random.default_rng(SEED)
        for k in (2,3):
            p = rng.dirichlet(np.ones(k),size=100)
            l = rng.normal(size=(100,2,4))
            v = rng.normal(size=(100,2,k))
            a = rng.uniform(1,336,(100,2))
            allow = np.full(a.shape,UNSPECIFIED)
            np.testing.assert_array_equal(scoped(p,l,a,v,allow)[0],apply(p,l,a,v)[0])
            allow[:,1] = WRONG_SUBJECT
            expected = apply(p,l[:,:1],a[:,:1],v[:,:1])[0]
            np.testing.assert_array_equal(scoped(p,l,a,v,allow)[0],expected)
            allow[:,0] = NO_OVERLAP
            self.assertEqual(scoped(p,l,a,v,allow)[0].tobytes(),p.tobytes())

    def test_matching_cannot_force_a_prediction(self):
        p = np.array([[.5,.5]])
        age = np.array([[1.]])
        eff = np.array([[[-.4,.4]]])
        for logits in ([0,0,4,0],[0,0,0,4],[4,0,0,0],[0,0,0,0]):
            q,_ = scoped(p,np.array([[logits]]),age,eff,np.array([[MATCHED]]))
            np.testing.assert_array_equal(p,q)

    def test_time_split_and_label_barrier(self):
        from scope_io import FREEZE, SCORE
        meta = verify_files(PRE)
        for t in meta["parts"]:
            ix = parts(t)
            self.assertLess(ix["fit"][-1]+1,ix["cal"][0])
            self.assertLess(ix["cal"][-1]+1,ix["check"][0])
            if not FREEZE.exists() or SCORE.exists():
                self.assertRaises(AssertionError,truth,t,"check")
        self.assertEqual(meta["sizes"],dict(fit=114,cal=247,check=256))


if __name__=="__main__":
    main(verbosity=2)
