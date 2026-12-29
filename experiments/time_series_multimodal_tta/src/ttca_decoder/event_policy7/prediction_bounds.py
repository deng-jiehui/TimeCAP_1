"""Label-free upper and lower bounds on paired fixed-class macro F1.

Only frozen class decisions and class counts are needed. No outcomes, fitted
probabilities, outcomes of other systems or test class marginals are used.
"""
from argparse import ArgumentParser
from pathlib import Path
import csv
import math
import numpy as np
from study_config import RUN, SPEC, SEEDS, TOTAL, read, publish, sha
from supplement import combined, LOCATION, PAIRS
from check_base import vote
from policy_eval import PRIMARY, EXTRA
from report_tables import TASK, DISPLAY, tab

KEYS=(("main","discovered"),("main","automatic"),("main","matched_auto"),
      ("main","blind"),("main","raw"),("main","no_rule"),
      ("guard","main"),("guard","discovered"),("guard","guard_auto"),
      ("guard","guard_equal"),("guard","guard_blind"),("guard","guard_first"))


def extrema(x,y):
    """Exact min/max F1 difference for one class and arbitrary unknown truth.

    For fixed true-positive-class population h the denominators are fixed.
    The coefficient of an index in the truth set is (a, a-b, 0, -b)
    according to prediction membership (left only, both, neither, right only).
    Sum the h largest/smallest coefficients for every h from 0 to n.
    """
    assert x.dtype==y.dtype==bool and x.ndim==1 and x.shape==y.shape
    if np.array_equal(x,y):
        return 0.,0.
    n=len(x)
    u,v=int(x.sum()),int(y.sum())
    shared=int((x&y).sum())
    h=np.arange(n+1)
    a=2./np.maximum(u+h,1)
    b=2./np.maximum(v+h,1)
    counts=(u-shared,shared,n-u-v+shared,v-shared)
    values=(a,a-b,0.,-b)
    order=(0,1,2,3) if u<=v else (0,2,1,3)

    def sums(indices):
        s=np.zeros(n+1)
        offset=0
        for i in indices:
            s+=np.clip(h-offset,0,counts[i])*values[i]
            offset+=counts[i]
        assert offset==n
        return s
    return float(sums(reversed(order)).min()),float(sums(order).max())


def bound(a,b,k):
    assert a.shape==b.shape and len(a)==len(SEEDS)
    assert np.isin(a,np.arange(k)).all() and np.isin(b,np.arange(k)).all()
    lo,hi=np.mean([extrema(x==c,y==c) for x,y in zip(a,b,strict=True)
                  for c in range(k)],axis=0)
    same=int(np.sum(vote(a,k)!=vote(b,k)))
    return dict(mean_changes=float((a!=b).sum(1).mean()),vote_changes=same,
                lower=float(lo),upper=float(hi))


def compute(bank):
    pairs=PRIMARY+EXTRA+PAIRS
    assert set(KEYS)<=set(pairs)
    result={}
    for t,z in bank.items():
        pred=dict(zip(z["arms"],z["pred"],strict=True))
        k=len(SPEC[t]["classes"])
        for a,b in pairs:
            result[t,a,b]=bound(pred[a],pred[b],k)
    for a,b in pairs:
        chunk=[result[t,a,b] for t in SPEC]
        result["equal7",a,b]={key:(sum(row[key] for row in chunk) if key.endswith("changes")
                           else float(np.mean([row[key] for row in chunk]))) for key in chunk[0]}
    for row in result.values():
        # Even if all differing majority votes favour one side, this is the
        # smallest possible two-sided exact McNemar p. It is not an observed p.
        row["min_p"]=math.ldexp(1.,min(0,1-row["vote_changes"]))
    return result


def crosscheck_cal(result):
    """Check coverage of the already published paired point estimates only."""
    count=0
    for path in [RUN,LOCATION]:
        folder=path/"cal/assessment"
        f=folder/"paired.csv"
        assert sha(f)==read(folder/"complete.json")["files"][f.name]
        with f.open(encoding="utf-8-sig") as fp:
            for row in csv.DictReader(fp):
                if int(row["block"])!=8:
                    continue
                x=result[row["task"],row["left"],row["right"]]
                assert x["lower"]-1.e-10<=float(row["f1"])<=x["upper"]+1.e-10
                assert x["min_p"]<=float(row["mcnemar_p"])+1.e-12
                count+=1
    assert count==len(result)


def run(stage):
    dest=RUN/"review"
    dest.mkdir(parents=True,exist_ok=True)
    bank=combined(stage)
    stats=compute(bank)
    if stage=="cal":
        crosscheck_cal(stats)
    title="顺序校准" if stage=="cal" else "原论文历史目标"
    md=[f"# {title}中预测差异允许多大的宏 F1 变化","",
        f"七项共 {TOTAL[stage]:,} 个目标。计算只用了已冻结的预测类别。"
        "表中下界和上界是对任何可能答案都成立的保守界限，不能当作实际得分、置信区间或可达到的增益。"
        "预测完全相同则该项差值必为零。概率仍可能不同，不能据此判断 AUROC。","",
        "| 左组 | 右组 | 平均改变数 | 多数票改变数 | 宏 F1 差值下界 | 宏 F1 差值上界 | 最小可能双侧 p |",
        "|---|---|---:|---:|---:|---:|---:|"]
    rows=[["任务","左组","右组","种子平均改变数","多数票改变数","下界百分点","上界百分点","精确检验最小可能p"]]
    for (t,a,b),r in stats.items():
        values=[DISPLAY[a],DISPLAY[b],f'{r["mean_changes"]:.2f}',str(r["vote_changes"]),
                f'{r["lower"]*100:+.5f}',f'{r["upper"]*100:+.5f}',f'{r["min_p"]:.6g}']
        rows.append([TASK[t]]+values)
        if t=="equal7" and (a,b) in KEYS:
            md.append("| "+" | ".join(values)+" |")
    md+=["","## 计算依据","",
         "将每一类视为正类。固定可能的正类总数后，两组 F1 的分母就固定了。"
         "把时点按只有左组预测为正、两组均为正、两组均为负、只有右组预测为正分成四类。"
         "各类对差值的单位贡献分别为左组系数、左右系数之差、零、右组系数的相反数。"
         "每个系数等于 2 除以该组预测为正的数量与假设正类总数之和，分母至少为 1。"
         "对每个可能的正类总数，取贡献最大和最小的组合。只需要数量，无需提供或构造逐条答案。","",
         "在每个类别、每个训练种子上分别求界，再平均种子和任务。不同类别及种子未必能同时取到极值，故界限可能偏宽。"
         "均值变化数按种子平均后跨任务求和。多数票差异为 d 时，最多 d 个时点的对错可以不同。"
         "将这些差异全部视为同一方向，得到双侧精确 McNemar 检验最小可能的 p 值 min(1, 2^(1−d))。"
         "它检验的是逐例对错，并非宏 F1。","",
         f"[全部分项]({stage}_bounds.csv)"]
    files={stage+"_bounds.md":"\n".join(md)+"\n",stage+"_bounds.csv":tab(rows)}
    for key,content in files.items():
        publish(dest/key,content)
    print(stage,len(stats),"paired bounds",*[x for x in md if "加权 | 自动检索，同样" in x])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=("cal","paper"))
    run(parser.parse_args().stage)
