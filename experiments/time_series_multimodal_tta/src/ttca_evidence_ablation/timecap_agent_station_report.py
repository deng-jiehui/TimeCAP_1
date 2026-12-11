"""Render the station follow-up using the sealed scores and deployment audit."""
import argparse
from pathlib import Path

import pandas as pd

from ablation_stats import DATASETS,read
from timecap_agent_station_data import OUT,TASKS

NAMES={'finance_sp500':'标普 500','finance_nikkei':'日经','weather_ny':'纽约降雨','weather_sf':'旧金山降雨',
       'weather_hs':'休斯敦降雨','healthcare_positive':'流感阳性率','healthcare_mortality':'死亡率'}
HEAD={'v1':'原 v1','forecast':'日级预报分类器','interval':'六小时降雨分类器'}
ARMS={'v1':'原 v1','raw':'原预报，单段最大概率 ≥ 0.50','raw_cal':'原预报，在校准期选择阈值',
      'forecast':'同站训练，仅日级预报','interval':'同站训练，六小时预报合并','agent':'按任务和校准结果自动选择'}


def interval(pair):
    m=pair['metrics']['macro_f1'];lo,hi=m['ci95']
    return f"{100*m['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def report(out):
    dst=out/'evaluation'
    results=pd.read_csv(dst/'metrics.csv')
    mean=pd.read_csv(dst/'equal.csv');avg=mean[mean.seed=='ensemble'].set_index('arm')
    pairs=read(dst/'paired.json');audit=read(out/'deployment_audit.json')['tasks']
    r=results[results.seed=='ensemble'].set_index(['task','arm'])
    base=avg.loc['v1'];candidate=avg.loc['agent'];delta=pairs['equal']['v1']
    nondecline=all(pairs['tasks'][t]['v1']['metrics']['macro_f1']['delta']>=0 for t in DATASETS)
    gain=delta['metrics']['macro_f1']['ci95'][0]>0
    average=mean[mean.seed!='ensemble'].groupby('arm').macro_f1.agg(['mean','std'])
    lines=['# 查询 agent 第二轮：三城站点降雨和同期七任务评估','',
           f"七任务等权 Macro-F1 从 **{100*base.macro_f1:.2f}%** 变为 **{100*candidate.macro_f1:.2f}%**。对原 v1 的差值和 95% 配对时间块区间为 **{interval(delta)}** 个百分点。各任务点估计不下降判据{'通过' if nondecline else '未通过'}，七任务区间下界大于零的判据{'通过' if gain else '未通过'}。",
           '',
           '天气使用纽约拉瓜迪亚、旧金山和休斯敦霍比机场的新观测与新测试时段，预测目标为次日 UTC 全天中，站点是否报告达到中等或更强强度的降雨。原 TimeCAP 天气标签来自城市天气描述。金融和医疗复用同一时期已封存的四项对照，它们在两个方法中的预测逐条相同。七项等权结果描述该组合任务，原官方测试另行报告。','',
           '## 同样本对照','',
           '| 任务 | 样本 | v1 F1 % | 最终 F1 % | 差值与 95% 区间，百分点 | κ，v1 → 最终 | 平衡准确率 %，v1 → 最终 | McNemar p |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for t in DATASETS:
        b=r.loc[t,'v1'];a=r.loc[t,'agent'];p=pairs['tasks'][t]['v1']
        lines.append(f"| {NAMES[t]} | {int(a.n)} | {100*b.macro_f1:.2f} | {100*a.macro_f1:.2f} | {interval(p)} | {b.kappa:.3f} → {a.kappa:.3f} | {100*b.balanced_accuracy:.2f} → {100*a.balanced_accuracy:.2f} | {p['exact_mcnemar_p']:.3g} |")
    lines+=['',f"三种训练种子分别运行时，七项平均 F1 为 {100*average.loc['agent','mean']:.2f}% ± {100*average.loc['agent','std']:.2f} 个百分点，原 v1 为 {100*average.loc['v1','mean']:.2f}% ± {100*average.loc['v1','std']:.2f} 个百分点。上表按三个种子集成预测计算。合并样本纠正 {delta['corrected']} 条、引入 {delta['harmful']} 条错误，精确 McNemar p 为 {delta['exact_mcnemar_p']:.3g}。时间块重采样 5,000 次，同期同领域采用相同抽样权重。大模型按每个样本共享固定回复。[逐种子 F1、κ、平衡准确率与准确率](evaluation/metrics.csv) · [逐任务对照与区间](evaluation/paired.json) · [逐样本预测](evaluation/predictions.csv)",
            '','## 外部预报和融合的贡献','',
            '| 方法 | 七任务等权 F1 % | 最终方法减该方法，百分点 [95% 区间] |',
            '|---|---:|---:|']
    for arm,n in ARMS.items():
        effect=interval(pairs['equal'][arm]) if arm!='agent' else '—'
        lines.append(f"| {n} | {100*avg.loc[arm,'macro_f1']:.2f} | {effect} |")
    lines+=['','日级与六小时模型使用同一时期的历史站点监督和同一次发布的预报。日级模型使用四个时段的降水概率和雨量类别。六小时模型还读取预报温度、露点、风速、雷暴概率及冻结降水概率，以实际站点分段降雨为监督，按一天内至少一次降雨合并四个概率。各城在较早校准段选择判决阈值。原 v1 使用其冻结的历史案例库；与原 v1 的差值包含训练数据与目标口径适配的收益。原预报的单段概率与站点全天事件口径也有差异。','',
            '## 训练、校准和封存','',
            '按时间顺序使用约 60/20/20 的三年训练、一年校准、一年测试。训练目标为 2020-10-01 至 2023-09-28，校准目标为 2023-10-01 至 2024-09-28，测试目标为 2024-10-01 至 2025-09-30，边界各留两个完整日。所有预报选择目标日前一天 12 UTC 起报的一版。训练、校准和测试的站点观测分开获取，测试天气标签在全体预测封存后读取。金融与医疗的原结果此前已经公开。','',
            '| 站点 | 训练日历天 | 校准样本 | 原 v1 校准 F1 % | 选择方案与阈值 | 方案校准 F1 % | 测试实际采用新分支 |',
            '|---|---:|---:|---:|---|---:|---:|']
    for t in TASKS:
        m=read(out/'models'/(t+'.json'));a=m['chosen'];stat=m['v1_cal'] if a=='v1' else m['calibration_metrics'][a]
        desc=HEAD[a]+(f"，{m['cuts'][a]:g}" if a!='v1' else '')
        lines.append(f"| {NAMES[t]} | {m['train']} | {m['calibration']} | {100*m['v1_cal']['macro_f1']:.2f} | {desc} | {100*stat['macro_f1']:.2f} | {audit[t]['station_head']}/{audit[t]['blind_rows']} |")
    lines+=['','先对原 v1 做保持边缘分布的 κ 置换检验，再选择模型。两类新模型均采用 C=0.1 的正则化逻辑回归。源预报缺失时回到 v1。测试报告要求当天至少 22 个小时有观测，前一日数值窗口采用最多六小时的向前填补。金融和医疗复用原类别保护。档案用名义起报时刻，实际逐日的分发时刻未单独核验。站点实验只支持本次目标定义和时期的结论。[预检](preflight.json) · [协议和超参数](protocol.json) · [模型封存](fit_lock.json) · [测试预测封存](blind/lock.json) · [部署入口一致性核验](deployment_audit.json)',
            '','## 运行与复现','',
            '从源码目录运行以下命令，使用新的输出目录。复现实验需要仓库的原模型、已封存的同期四任务预测、指定版本的大模型服务与 IEM 档案。已下载的原始响应及其摘要位于 sources。编码器为三个原训练种子，摘要以 temperature=0.7、seed=2022、top_p=1 和 2,048 token 上限生成，五案例分类采用 temperature=0、seed=2026、top_p=1 和 600 token 上限。两组使用完全相同的摘要和分类回复。回放精确结果请复用已保存的响应。','',
            '~~~bash','cd experiments/time_series_multimodal_tta/src/ttca_evidence_ablation','export PYTHONPATH=.:..:../fnspid OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false','work=$(mktemp -d)/timecap_station_c01_k32','python timecap_agent_station_data.py train --out "$work"','python timecap_agent_station_experiment.py plan --out "$work"','python timecap_agent_station_data.py cal --out "$work"','python timecap_station_embeddings.py cal --physical-gpu 3 --out "$work"','python timecap_agent_station_experiment.py fit --out "$work"','python timecap_agent_station_data.py test --out "$work"','python timecap_station_embeddings.py test --physical-gpu 3 --out "$work"','python timecap_agent_station_experiment.py seal --out "$work"','python timecap_agent_station_experiment.py score --out "$work"','python verify_timecap_station_agent.py --out "$work"','~~~','',
            '部署时调用 timecap_station_agent.predict。原任务默认使用原 v1。指定站点降雨目标后，入口根据任务选择站点和已锁定的模型，查询当次发布的四段预报。它会返回预测、起报时间和逐样本是否采用站点分支；证据缺失时只对相关样本调用原预测头。[可运行入口](../../src/ttca_evidence_ablation/timecap_station_agent.py) · [七任务官方复评](../timecap_evidence_agent_c01_k32_w075_seed2026/REPORT.md)']
    counts=[read(out/'test'/(t+'_base')/'lock.json') for t in TASKS]
    nsummary=sum(d['summaries'] for d in counts);nread=sum(d['reader'] for d in counts)
    sealed=sum(d['certified'] for d in counts)
    lines+=['',f'为构造同样本原 v1 对照，三个站点的 {sealed} 天可以直接确定原判决，余下实际生成 {nsummary} 份摘要，其中 {nread} 条需要调用五案例分类器。这里统计真实对照推理请求。原官方 1,782 条冻结判决也通过按原目标口径的路由回放；这项一致性核验没有再次读取官方测试标签。']
    rain=pd.read_csv(dst/'predictions.csv');rain=rain[rain.task.isin(TASKS)]
    def errors(a):
        return int(((rain[a]==1)&(rain.truth==0)).sum()),int(((rain[a]==0)&(rain.truth==1)).sum())
    f0,n0=errors('v1');f1,n1=errors('agent')
    lines+=['',f'三城合计误报从 {f0} 次降至 {f1} 次，漏报从 {n0} 次升至 {n1} 次。七任务等权平衡准确率从 {100*base.balanced_accuracy:.2f}% 变为 {100*candidate.balanced_accuracy:.2f}%。本次按 Macro-F1 选优；若应用优先避免漏雨，需在新的独立校准与评估周期约束召回率。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT);report(p.parse_args().out)
