"""Saved-data reporting only. Never import any simulator or method backend."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from .config import MODELS, METHODS
from .io import digest, read_json, write_json
from .workflow import verify


def extract_tables(run):
    run = Path(run)
    spec, manifest = read_json(run / 'grid.json'), read_json(run / 'manifest.json')
    conditions, metrics, runtime, parents = [], [], [], []
    for p in spec['parents']:
        path = run / 'parents' / p['id'] / 'result.json'
        data = read_json(path) if path.exists() else {'status': 'pending'}
        parents.append({**p, 'status': data['status'], 'generation_seconds': data.get('generation_seconds'),
            'subprocess_wall_seconds': data.get('subprocess_wall_seconds'), 'error': data.get('error'),
            'source': path.relative_to(run).as_posix() if path.exists() else None})
    for c in spec['conditions']:
        condition_status = manifest.get('conditions', {}).get(c['id'], 'PENDING')
        conditions.append({**c, 'status': condition_status})
        for method in METHODS:
            path = run / 'conditions' / c['id'] / 'methods' / method / 'result.json'
            data = read_json(path) if path.exists() else {}
            row = {**c, 'method': method, 'status': data.get('status', condition_status),
                'source': path.relative_to(run).as_posix() if path.exists() else None,
                'source_sha256': digest(path) if path.exists() else None,
                'gt_sha256': data.get('gt_sha256'), 'backend': data.get('backend'), 'version': data.get('version'),
                'runtime_seconds': data.get('runtime_seconds'), 'subprocess_wall_seconds': data.get('subprocess_wall_seconds'),
                'error': data.get('error'), **data.get('metrics', {})}
            metrics.append(row)
            if path.exists():
                runtime.append({k: row[k] for k in ('id', 'model', 'topology', 'seed', 'coupling', 'noise', 'method', 'status',
                    'runtime_seconds', 'subprocess_wall_seconds', 'source', 'source_sha256')})
    return {'parents': parents, 'conditions': conditions, 'metrics': metrics, 'runtime': runtime}


def paired_rows(rows):
    clean = {(r['parent_id'], r['method']): r for r in rows if r['noise'] == 'clean' and r['status'] == 'completed'}
    result = []
    for row in rows:
        reference = clean.get((row['parent_id'], row['method']))
        if row['noise'] == 'clean' or row['status'] != 'completed' or reference is None:
            continue
        if reference['gt_sha256'] != row['gt_sha256']:
            raise ValueError('paired GT mismatch')
        result.append({**row, 'clean_ap': reference.get('ap'), 'noisy_ap': row.get('ap'),
            'delta_ap_noisy_minus_clean': row['ap'] - reference['ap'] if row.get('ap') is not None and reference.get('ap') is not None else None})
    return result


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys or ['status'])
        writer.writeheader()
        writer.writerows(rows)


def _theme():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
        'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'text.color': '#171717',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7,
        'axes.prop_cycle': matplotlib.cycler(color=['#1F6F5F', '#5E6462']), 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    return plt


def _export(fig, stem, plt):
    fig.savefig(str(stem) + '.png', dpi=240)
    fig.savefig(str(stem) + '.svg')
    plt.close(fig)


def figures(run, out, tables):
    plt = _theme()
    outputs = []
    grouped = defaultdict(list)
    for r in tables['metrics']:
        grouped[(r['model'], r['topology'], r['coupling'])].append(r)
    for (model, topology, coupling), rows in grouped.items():
        if not any(r['status'] == 'completed' for r in rows):
            continue
        fig, axs = plt.subplots(2, 2, figsize=(178/25.4, 130/25.4), layout='constrained', sharex=True, sharey=True)
        for ax, method in zip(axs.flat, METHODS[1:]):
            selected = [r for r in rows if r['method'] == method and r['status'] == 'completed']
            seeds = sorted({r['seed'] for r in selected})
            matrix = []
            for seed in seeds:
                by_noise = {r['noise']: r.get('ap') for r in selected if r['seed'] == seed}
                y = np.array([by_noise.get(s, np.nan) for s in ['clean', '20db', '10db', '5db']], dtype=float)
                matrix.append(y)
                ax.plot(range(4), y, color='#909690', marker='o', markersize=3, linewidth=.6, alpha=.8)
            if matrix:
                with np.errstate(invalid='ignore'):
                    median = [np.median([y[j] for y in matrix if np.isfinite(y[j])]) if any(np.isfinite(y[j]) for y in matrix) else np.nan for j in range(4)]
                ax.plot(range(4), median, color='#1F6F5F', marker='s', markersize=4, linewidth=1.6)
            ax.set(title=method, ylim=(-.03, 1.03), xticks=range(4), xticklabels=['clean', '20', '10', '5'])
            ax.set_xlabel('Observation SNR (dB)')
            ax.set_ylabel('AP (higher is better)')
        fig.suptitle(f'{model} · {topology[:2]} · coupling={coupling:g}\nPaired seeds (gray); median (teal); directed methods only', fontsize=10)
        stem = out / f'noise-{model}-{topology[:2]}-k{coupling:g}'
        _export(fig, stem, plt)
        outputs.append(stem.name + '.png')
    # Predetermined representative: first planned parent for each model; no score selection.
    first = {}
    for p in tables['parents']:
        first.setdefault(p['model'], p)
    for model, p in first.items():
        if p['status'] != 'completed':
            continue
        with np.load(run / 'parents' / p['id'] / 'generation.npz', allow_pickle=False) as saved:
            t, y = saved['time_s'], saved['bold_clean'][:, 0]
        fig, ax = plt.subplots(figsize=(178/25.4, 78/25.4), layout='constrained')
        ax.plot(t, y, color='#1F6F5F', linewidth=.9)
        ax.set(title=f'{model} · retained BOLD, region 0\n{p["topology"]}, seed={p["seed"]}, coupling={p["coupling"]}',
               xlabel='Time relative to analysis start (s)', ylabel='BOLD amplitude (model units)')
        stem = out / ('signal-' + model)
        _export(fig, stem, plt)
        outputs.append(stem.name + '.png')
    return outputs


def report(run, out):
    run, out = Path(run), Path(out)
    checked = verify(run)
    if not checked['passed']:
        raise ValueError(checked)
    if out.resolve().is_relative_to(run.resolve()):
        raise ValueError('report must be outside immutable run directory')
    out.mkdir(parents=True, exist_ok=False)
    table_dir, figure_dir = out / 'tables', out / 'figures'
    table_dir.mkdir()
    figure_dir.mkdir()
    tables = extract_tables(run)
    tables['paired_noise'] = paired_rows(tables['metrics'])
    for key, rows in tables.items():
        write_csv(table_dir / (key + '.csv'), rows)
    spec, manifest = read_json(run / 'grid.json'), read_json(run / 'manifest.json')
    visual_spec = {'claim': 'Within-topology paired noise response, not a cross-model ranking',
        'forms': ['four directed-method small multiples', 'raw-amplitude time trace'],
        'dimensions_mm': [[178, 130], [178, 78]], 'metric': 'AP=average_precision_score',
        'denominator': 'N*(N-1) directed pairs; PC unordered skeleton tabulated separately',
        'aggregation': 'raw seed curves plus median in each model/topology/coupling cell',
        'uncertainty': 'no confidence intervals; show all completed seeds, missing as gaps',
        'order': list(METHODS), 'formats': ['png@240dpi', 'svg'], 'palette': ['#1F6F5F', '#909690'],
        'references': ['GPT-6 Astra quantitative grammar', 'Professional benchmark table', 'HealthBench reliability line grammar'],
        'trace_selection': 'first planned parent per model, region0, retained data; no score selection'}
    write_json(out / 'VISUAL_SPEC.json', visual_spec)
    images = figures(run, figure_dir, tables)
    evidence = {'run_manifest_sha256': digest(run / 'manifest.json'), 'grid_sha256': digest(run / 'grid.json'),
        'run_status': manifest['status'], 'producer_commit': manifest['producer_commit'],
        'source_identity': manifest['identity']['sha256'], 'science_wall_seconds': manifest['science_wall_seconds'],
        'verification': checked, 'tables': {k: len(v) for k, v in tables.items()},
        'observation_states': dict(Counter(r['status'] for r in tables['conditions'])),
        'method_states': dict(Counter(r['status'] for r in tables['metrics'])),
        'reporting_only_no_new_science': True}
    write_json(out / 'EVIDENCE.json', evidence)
    def fmt(x):
        return '—' if x is None else f'{x:.4f}'
    lines = ['# 六模型 BOLD 因果闭环报告', '',
        f'本次 profile：`{spec["profile"]}`；状态：`{manifest["status"]}`。本报告只读取保存的数据，不重新积分、replay 或运行方法。', '',
        f'计划 {len(spec["parents"])} 条父轨迹、{len(spec["conditions"])} 个观测条件。实际方法 attempts {len(tables["runtime"])}；每个条件每方法最多一次。',
        f'观测状态：`{evidence["observation_states"]}`。科学运行墙钟 {manifest["science_wall_seconds"] / 60:.2f} 分钟（含进程启动、生成、保存、方法与检查点；两个 worker 不重复相加）。', '',
        '**如果这是 smoke：它是接口和流程验收，不是完整五拓扑、十 seed 的科学结果。完整 grid 不能由 smoke 推断为已运行。**', '',
        '## 参数与时间', '', '|模型|N|burn-in/s|frames|输出间隔/s|名义分析时长/s|内部步长/s|', '|---|---:|---:|---:|---:|---:|---:|']
    for model in spec['models']:
        c = spec['parameters'][model]
        lines.append(f'|{model}|{c["n"]}|{c["burn_s"]:g}|{c["frames"]}|{c["output_interval_s"]:g}|{c["frames"]*c["output_interval_s"]:g}|{c["dt_s"]:g}|')
    lines += ['', 'PLRNN/OU 含 t=0 初始样本，因此末时间戳比“frames×间隔”的名义时长少一个间隔；TVB 首 retained 时间为0.5秒。60秒是固定 warm-up，不证明全网格已稳态。',
        'GT 统一为参数矩阵[target,source]的非对角支撑转置。PLRNN为W；OU为连续A而不是exp(AΔt)；TVB为结构连接而非BOLD预测图。',
        'clean仍有过程噪声；三个noisy条件共用同一标准正态noise base。每个观测按区域标准化，仅方法输入标准化，原始BOLD不改。', '',
        '## 耗时口径', '', '|模型|生成函数累计/s（含burn-in）|父进程累计/s|方法wrapper累计/s（含导入）|方法进程累计/s|', '|---|---:|---:|---:|---:|']
    for model in spec['models']:
        ps = [p for p in tables['parents'] if p['model'] == model]
        ms = [m for m in tables['runtime'] if m['model'] == model]
        sums = [sum(r.get(k) or 0 for r in rows) for rows, k in [(ps, 'generation_seconds'), (ps, 'subprocess_wall_seconds'), (ms, 'runtime_seconds'), (ms, 'subprocess_wall_seconds')]]
        lines.append('|' + model + '|' + '|'.join(f'{s:.2f}' for s in sums) + '|')
    lines += ['', '累计方法时间是worker时间，不能与并行运行墙钟相加。wrapper计时包含backend导入与拟合/评分，不是纯算法内核计时；方法进程还包含解释器启动、读写与评价。timeout/failed没有有效wrapper计时则留空在逐attempt表；上表加总的是已记录值，不意味着失败不耗时。', '',
        '## 分模型、拓扑、coupling结果', '', 'AP 是 Average Precision，不是判断准确率；AP lift 在每条件用 AP/prevalence 计算。AUROC、oracle Best F1 等完整值在 [metrics.csv](tables/metrics.csv)。oracle F1 阈值使用当前GT，不是held-out结果。PC始终为unordered skeleton。']
    for model in spec['models']:
        lines += ['', '### ' + model, '', '|topology|coupling|noise|method|status|AP|AUROC|', '|---|---:|---|---|---|---:|---:|']
        # Smoke exact values. Full-grid main report references exhaustive tables
        # and shows clean per-stratum medians with explicit completion counts.
        selected = [r for r in tables['metrics'] if r['model'] == model]
        if spec['profile'] == 'smoke':
            for r in selected:
                lines.append(f'|{r["topology"]}|{r["coupling"]}|{r["noise"]}|{r["method"]}|{r["status"]}|{fmt(r.get("ap"))}|{fmt(r.get("auroc"))}|')
        else:
            groups = defaultdict(list)
            for r in selected:
                groups[(r['topology'], r['coupling'], r['noise'], r['method'])].append(r)
            for (topology, coupling, noise, method), rs in groups.items():
                complete = [r for r in rs if r['status'] == 'completed']
                med = lambda key: float(np.median([r[key] for r in complete if r.get(key) is not None])) if any(r.get(key) is not None for r in complete) else None
                lines.append(f'|{topology}|{coupling}|{noise}|{method}|{len(complete)}/{len(rs)} completed; median|{fmt(med("ap"))}|{fmt(med("auroc"))}|')
        for image in images:
            if image.startswith('noise-' + model + '-') or image == 'signal-' + model + '.png':
                lines += ['', f'![{image}](figures/{image})']
        lines += ['', '噪声图：每条灰线是同一父轨迹的配对观测，teal为该条件的中位数；不构造置信区间。PC未混入有向曲线。',
            '信号图使用各模型原始幅值，纵轴独立缩放；不同模型的幅值没有跨模型生理标定，不能据图高低比较活动强弱。',
            '真实 noisy−clean 配对差在 [paired_noise.csv](tables/paired_noise.csv)，不是两个总体中位数相减。AP上升不意味着观测噪声促进底层传播。']
    lines += ['', '## 研究与工程边界', '',
        '- 六种生成机制的coupling、采样间隔、HRF和GT含义不同，不发布跨模型通用排行榜。相同1200帧不等于相同名义时长或有效样本量。',
        '- PLRNN强反馈可能越界；OU必须稳定且A与采样转移不同；TVB BOLD可能平坦、高自相关、同步或饱和。低AP不是代码失败。',
        '- RWW/EI保留官方[0,1]边界，边界访问已记录；并非新增隐式clipping。TVB请求5/10/15ms在dt=2ms下实际为4/10/16ms。',
        '- Granger是pairwise阶数1–3最大F；TE为6bins、k=1；这些统计时间尺度不等于传导delay。LiNGAM/DAGMA同帧假设也不保证适配BOLD。',
        '- light模式保存BOLD、GT、初始历史、HRF、在线统计与全状态/驱动哈希；不保存TVB每步大数组，因此不能凭light artifact执行逐步replay。full存储也未在本次重新replay。',
        '- smoke只有一张S2图、一个seed、中档coupling，无法评估五拓扑鲁棒性、十seed变异或三档coupling趋势。', '',
        '## 证据与复查', '',
        '[证据索引](EVIDENCE.json) · [父轨迹](tables/parents.csv) · [所有条件](tables/conditions.csv) · [方法attempt耗时](tables/runtime.csv) · [视觉规格](VISUAL_SPEC.json)',
        '重绘使用仓库 `./bench report RUN --out NEW_REPORT`；默认拒绝覆盖。保存文件核验使用 `./bench verify RUN`。没有调用生成器、因果后端或重新积分。', '']
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(out / 'REPORT_FILES.json', {p.relative_to(out).as_posix(): digest(p) for p in out.rglob('*') if p.is_file()})
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['report', 'read'])
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--condition')
    args = parser.parse_args()
    if args.action == 'report':
        if args.out is None:
            raise ValueError('--out is required')
        print(json.dumps(report(args.run, args.out), indent=2))
    else:
        grid = read_json(args.run / 'grid.json')
        if not args.condition:
            for c in grid['conditions']:
                print(c['id'])
        else:
            found = next(c for c in grid['conditions'] if c['id'] == args.condition)
            p = args.run / 'parents' / found['parent_id'] / 'observations' / (found['noise'] + '.npz')
            with np.load(p, allow_pickle=False) as arrays:
                print(json.dumps({k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()}, indent=2))


if __name__ == '__main__':
    main()
