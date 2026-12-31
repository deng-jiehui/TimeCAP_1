"""Render the verified results of the joint replay. No access to target values."""
from pathlib import Path
import csv
from replay_data import OUT, TASKS, read, publish, sha, utc, ArgumentParser
from replay_plan import BLOCKS, BASE, MAIN, AUTOMATIC, TARGET, INIT, ALT, SHUFFLE, PAIRS, SECONDARY
from replay_score import CAP, FINAL, DONE
from joint_replay import JOINED, check
from write_direct import FRESH, HEAD, CONSTANT, COMPARISONS, OTHER_PAIRS

NAMES={BASE:'固定常规背景',AUTOMATIC:'问题加摘要自动检索',TARGET:'仅问题自动检索',INIT:'未训练首问',
    ALT:'未训练第二问',MAIN:'学习选题',SHUFFLE:'打乱偏好后选题','agent_title':'学习选题只留标题',
    'auto_title':'自动检索只留标题','auto_equal':'自动检索匹配阅读次数','agent_calibrated':'学习选题单独校准',
    'auto_calibrated':'问题加摘要单独校准','target_calibrated':'仅问题单独校准','other':'选择另一个可用问题',
    'agent_fallback':'未搜索时由自动补位','agent_fixed':'学习选题固定强度','auto_fixed':'自动检索固定强度',
    FRESH:'训练后直接写查询',HEAD:'直接生成只留标题',CONSTANT:'直接生成固定强度',CAP:'本地 TimeCAP 9B'}
TITLES=dict(weather_ny='纽约降雨',weather_sf='旧金山降雨',weather_hs='休斯敦降雨',
      finance_sp500='标普 500',finance_nikkei='日经 225',healthcare_positive='流感阳性率',
      healthcare_mortality='肺炎与流感死亡占比',screened='本轮较早预检通过的任务',prior_screen='旧研究通过预检的任务',
      equal7='七任务等权')

def recorded(file):
    with (FINAL/file).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pct(x):
    return f'{100*float(x):.3f}' if x else '缺类'


def difference(x):
    return f'{100*float(x):+.3f}' if x else '缺类'


def span(row,tag):
    return '['+difference(row[tag+'_lo'])+', '+difference(row[tag+'_hi'])+']'


def metrics(title,all_rows):
    lines=['### '+TITLES[title],'',
       '| 方法 | 宏 F1 (%) | κ | 平衡准确率 (%) | AUROC (%) | 布里尔损失 |',
       '|---|---:|---:|---:|---:|---:|']
    for name in (*JOINED,CAP):
        z=all_rows[title,name]
        lines.append(f"| {NAMES[name]} | {pct(z['f1'])} ± {pct(z['f1_sd'])} | {float(z['kappa']):.4f} | "
                     f"{pct(z['ba'])} | {pct(z['auroc'])} | {float(z['brier']):.5f} |")
    return lines+['']


def paired(pairs,rows,scope='equal7'):
    lines=['| 同时点比较 | 宏 F1 差值 | 95% 区间 | 多重校正区间 | 改对 / 改错 | 精确 p |',
           '|---|---:|---:|---:|---:|---:|']
    for a,b in pairs:
        x=rows[scope,a,b,BLOCKS[0]]
        lines.append(f"| {NAMES[a]} 减 {NAMES[b]} | {difference(x['f1'])} | {span(x,'f1')} | "
                    f"{span(x,'f1_adjusted')} | {x['fixes']} / {x['harms']} | {float(x['mcnemar_p']):.5g} |")
    return lines+['']

def render():
    info=check()
    assert info['methods']==len(NAMES)
    m={(r['task'],r['arm']):r for r in recorded('metrics.csv')}
    pairs={(r['task'],r['left'],r['right'],int(r['block'])):r for r in recorded('paired.csv')}
    lines=['# 查询训练的同样本消融','',
         '这批 1,067 个原训练期时点此前用于过开发。所有预测冻结后统一回看，原论文测试答案未使用。'
         '每个任务先算宏 F1，七项等权平均。± 表示三个训练种子的样本标准差，未把同一确定性解码重复当成多次生成。'
         '布里尔损失取各类别平方误差和的一半。没有齐全类别时 AUROC 不作数值解释。','',
         '各组最多查阅一篇的一段正文，标题组保留发布者、时间与标题。固定强度为 1/4。'
         '本地 TimeCAP 使用相同的时点和 9B 模型，输入与常规背景组不同，两个系统的整体差值不能算作搜索的贡献。','']
    lines+=metrics('equal7',m)
    lines+=['## 六项主比较','',
         '差值与区间均使用百分点。按共同日历配对抽样 20,000 次，主块长为 8，另保留 4、16 的敏感性检查。'
         '每个时点取三次训练预测的多数票后计算改对、改错和精确 McNemar 检验。各项宏 F1 取均值，'
         '与计票检验衡量的量不同。六项主对比单独校正，其他对比采用更大的次要比较集合校正。','']
    lines+=paired(PAIRS,pairs)
    lines+=['## 直接生成与同一模型选题的区别','']+paired(COMPARISONS+OTHER_PAIRS,pairs)
    lines+=['## 其余消融','']+paired(SECONDARY+((MAIN,CAP),(BASE,CAP)),pairs)
    for t in ('screened','prior_screen',*TASKS):
        lines+=metrics(t,m)
        lines+=paired(PAIRS+COMPARISONS,pairs,t)
    lines+=['[逐任务指标](evaluation/metrics.csv) · [配对差值](evaluation/paired.csv) · '
             '[实际检索和回退](evaluation/use.csv) · [命中的材料与分类变化](evaluation/changes.csv) · '
             '[训练偏好](learn/feedback.csv) · [校准](calibration/grid.csv)','']
    h=publish(OUT/'ablation.md','\n'.join(lines))
    print('report',h,info['positions'],'rows')


if __name__=='__main__':
    ArgumentParser().parse_args()
    render()

