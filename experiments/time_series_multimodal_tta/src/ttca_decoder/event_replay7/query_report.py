"""Compact attribution tables from existing scores. Never opens class targets or runs a model."""
import csv
from collections import Counter
from statistics import stdev
from math import isclose
from replay_data import OUT, TASKS, SEEDS, read, sha, publish, ArgumentParser
from replay_table import NAMES, TITLES, pct, difference, span
from replay_score import DONE, FINAL
from query_effects import (REPORT, CREDIT, INIT, MAIN, FRESH, BASE, ALT, SHUFFLE, AUTOMATIC, TARGET)
from replay_plan import BLOCKS

CORE = (BASE, AUTOMATIC, TARGET, INIT, ALT, SHUFFLE, MAIN, FRESH, 'agent_title', 'generate_title')
KEY_PAIRS = ((MAIN, INIT), (MAIN, SHUFFLE), (MAIN, ALT), (FRESH, INIT), (FRESH, MAIN),
             (MAIN, BASE), (MAIN, AUTOMATIC), (MAIN, TARGET),
             (FRESH, BASE), (FRESH, AUTOMATIC), (FRESH, TARGET),
             (MAIN, 'agent_title'), (FRESH, 'generate_title'), (INIT, BASE))
SHORT = {BASE:'固定背景', AUTOMATIC:'问题加摘要', TARGET:'仅问题', INIT:'首问', ALT:'第二问',
         MAIN:'学习选题', SHUFFLE:'打乱偏好', FRESH:'直接生成',
         'agent_title':'选题留标题', 'generate_title':'生成留标题'}


def records(folder, name):
    with (folder / (name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def counts(rows, **where):
    result = Counter()
    for r in rows:
        if all(r[k] == v for k,v in where.items()):
            result.update({k:int(v) for k,v in r.items() if v.isdigit()})
    assert result['assigned'] == 1067*len(SEEDS)
    return result


def verify():
    stamp = read(REPORT / 'verified.json')
    score = read(DONE)
    assert stamp['scores'] == sha(DONE) and stamp['credit'] == sha(CREDIT)
    assert score['training_only'] and not score['original_test_accessed']
    assert score['positions'] == stamp['positions'] == 1067
    for folder, receipt in [(FINAL, score), (REPORT, stamp)]:
        for name, hash_ in receipt['outputs'].items():
            assert sha(folder / name) == hash_
    m = {(r['task'],r['arm']):r for r in records(FINAL, 'metrics')}
    p = {(r['left'],r['right'],int(r['block'])):r for r in records(FINAL, 'paired') if r['task']=='equal7'}
    seeds = {(r['arm'],int(r['seed'])):float(r['f1']) for r in records(FINAL, 'seeds') if r['task']=='equal7'}
    for arm in NAMES:
        vals = [seeds[arm,s] for s in SEEDS]
        r = m['equal7',arm]
        for estimate in [sum(vals)/len(vals), sum(float(m[t,arm]['f1']) for t in TASKS)/len(TASKS)]:
            assert isclose(estimate, float(r['f1']), abs_tol=1e-10)
        assert isclose(stdev(vals), float(r['f1_sd']), abs_tol=1e-10)
    for (a,b,_), row in p.items():
        assert isclose(float(row['f1']),float(m['equal7',a]['f1'])-float(m['equal7',b]['f1']),abs_tol=1e-10)
    return m, p, seeds


def tables(m, p, seeds):
    lines = ['# 新闻选题和搜索词生成各改变了什么','',
        '同一批 1,067 个原训练期时点，七项任务等权。± 为三个训练种子间的样本标准差。'
        '这批时点用于过开发，未打开原论文测试答案。','',
        '未训练的 9B 能够自由提出问题。学习选题在两个已提出的问题中选一个。直接生成使用相同训练参数重新写一个查询，'
        '不先看两个提案。两条路径分别与未训练首问比较，不能相加。打乱偏好组控制训练流程，保留各任务的偏好数量。','',
        '## 总体表现','',
        '| 方案 | 宏 F1 (%) | κ | 平衡准确率 (%) | AUROC (%) |',
        '|---|---:|---:|---:|---:|']
    for arm in CORE:
        z = m['equal7',arm]
        lines.append(f"| {NAMES[arm]} | {pct(z['f1'])} ± {pct(z['f1_sd'])} | {float(z['kappa']):.4f} | "
                     f"{pct(z['ba'])} | {pct(z['auroc'])} |")
    lines += ['', '## 同一时点的增量','',
        '差值和区间单位为百分点。按共享日历做 20,000 次配对时间块抽样，主块长 8。'
        '六项预先登记的主比较单独校正，次要比较按全部 31 组校正。改对、改错和精确 McNemar 检验取三个种子的多数票。'
        '这些数按时点计数，宏 F1 按任务等权，两者可能方向不同。','',
        '| 左减右 | 宏 F1 差 | 95% 区间 | 校正后区间 | 改对 / 改错 | 精确 p |',
        '|---|---:|---:|---:|---:|---:|']
    for a,b in KEY_PAIRS:
        row = p[a,b,BLOCKS[0]]
        lines.append(f"| {SHORT[a]} − {SHORT[b]} | {difference(row['f1'])} | {span(row,'f1')} | "
                     f"{span(row,'f1_adjusted')} | {row['fixes']} / {row['harms']} | {float(row['mcnemar_p']):.5g} |")
    lines += ['', '## 逐任务宏 F1（%）','']
    arms = (BASE, AUTOMATIC, TARGET, INIT, MAIN, FRESH)
    lines += ['| 任务 | 时点 | '+' | '.join(SHORT[a] for a in arms)+' |', '|---|---:|'+'---:|'*len(arms)]
    for t in TASKS:
        lines.append(f"| {TITLES[t]} | {m[t,BASE]['n']} | "+' | '.join(pct(m[t,a]['f1']) for a in arms)+' |')
    lines += ['', '## 训练种子和时间块长度的影响','',
        '前三列按训练种子分别计算宏 F1 差值，后两列只改变时间块长度。','',
        '| 左减右 | 2022 | 2024 | 2026 | 4 步区间 | 16 步区间 |',
        '|---|---:|---:|---:|---:|---:|']
    for a,b in KEY_PAIRS[:11]:
        delta = [100*(seeds[a,s]-seeds[b,s]) for s in SEEDS]
        lines.append(f"| {SHORT[a]} − {SHORT[b]} | "+' | '.join(f'{v:+.3f}' for v in delta)
                     +f" | {span(p[a,b,4],'f1')} | {span(p[a,b,16],'f1')} |")
    return lines


def diagnosis():
    train = next(r for r in records(REPORT, 'preferences') if r['task']=='all')
    routes = records(REPORT, 'routes')
    changes = records(REPORT, 'changes')
    uses = records(FINAL, 'use')
    rules = read(OUT / 'calibration/selected.json')['groups'].values()
    lines = ['', '## 从偏好训练到预测改变','',
        f"学习段共有 {train['fit']} 个时点，形成 {train['preferences']} 对有先后偏好的查询。"
        f"相对保持原预测，两个查询的边际奖励均为负的有 {train['both_negative']} 对，"
        f"一正一负的有 {train['opposite']} 对，均为正的有 {train['both_positive']} 对。"
        '两条都为负时，排序目标仍鼓励损害较小的一条。奖励衡量训练期概率损失的局部变化，不能直接换算成分类收益。','',
        '读到材料后，模型给出各类别及证据不足的概率。共享更新强度在较早校准段确定。','']
    for r in rules:
        lines.append('* 使用已结束的'+'、'.join(TITLES[t] for t in r['tasks'])+f"校准数据，强度为 {r['alpha']['shared']}。")
    lines += ['', '每个时点对应三个训练种子，合计 3,201 次分配。以下各列均相对未训练首问，最后一列按 1,067 个时点计算。'
              '只统计文本或数值是否改变，不能把不同片段直接解释为新增事实。','',
              '| 路径 | 换问法 | 去日期后仍不同 | 换文章 | 换片段 | 概率变化 | 单次改判 | 多数票改判 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in (MAIN,FRESH):
        x = counts(routes, arm=a)
        y = counts(changes, left=a, right=INIT)
        lines.append(f"| {SHORT[a]} | {x['different_text']} | {x['different_normalized']} | {y['document']} | "
                     f"{y['span']} | {y['posterior']} | {y['individual']} | {y['votes']} |")
    g = counts(routes, arm=FRESH)
    lines += ['', f"直接生成有 {g['normalized_outside_pair']} 次在去掉日期后区别于同一时点的两个提案，"
              f"有 {g['passage_outside_pair']} 次读到两个提案都没有选中的片段。",'',
              f"提示要求不写日期或数字。直接生成的 {g['submitted']} 条可解析查询中，{g['calendar_pattern']} 条命中日历词或日期模式，"
              f"{g['contains_digits']} 条含数字，{g['outside_suggested_length']} 条超出 6 至 16 个词。这些计数可能重叠，"
              '日历词和数字也可能来自名称。可解析不等于满足全部提示要求，所有原始查询按原规则保留。','',
              '| 路径 | 实际阅读 | 解析失败 | 主动停止 | 无材料 | 证据不足为首选 | 概率与背景完全相同 | 缺失预测 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in (AUTOMATIC,TARGET,INIT,MAIN,FRESH):
        u = counts(uses, arm=a)
        r = counts(routes, arm=a)
        assert u['reads']==r['read'] and u['unchanged']==r['untouched']
        lines.append(f"| {SHORT[a]} | {u['reads']} | {u['invalid']} | {u['stop']} | {u['empty']} | "
                     f"{r['abstain_largest']} | {u['unchanged']} | {u['missing']} |")
    lines += ['', '证据不足的概率最高时，其他类别可能仍有非零概率。精确回退按所有类别的概率均与背景一致统计。'
              '只留标题时保留发布时间、发布者和标题，去掉正文。每个方法最多读取一篇中的一段，生成两个提案和比较偏好的计算成本另计。','',
              '[完整消融与各任务指标](../ablation.md) · [逐种子结果](../evaluation/seeds.csv) · '
              '[配对区间](../evaluation/paired.csv) · [检索变化](routes.csv) · [预测改变](changes.csv) · [训练偏好](preferences.csv)','']
    return lines


if __name__ == '__main__':
    ArgumentParser().parse_args()
    result = tables(*verify()) + diagnosis()
    print('Verified and saved', publish(REPORT/'summary.md', '\n'.join(result)))
