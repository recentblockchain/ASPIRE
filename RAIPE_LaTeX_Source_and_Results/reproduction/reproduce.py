"""Reproduce aggregate simulation summaries using the two supplied originals.
Run from this directory: python reproduce.py
Optionally verify the source report with --report original_report.docx.
Requires NumPy, pandas, Matplotlib, and python-docx for optional report verification.
Only use with the identified RAIPE notebook from this study.
"""
import argparse
import ast
import copy
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def model_from_notebook(path):
    source = ''.join(json.loads(path.read_bytes())['cells'][0]['source'])
    module = ast.parse(source)
    symbols = {'np': np, 'pd': pd, 'time': time, 'minimum_group': SimpleNamespace(value=30)}
    for node in module.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'SYSTEMS':
            symbols['SYSTEMS'] = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name in {'generate_synthetic', 'simulate'}:
            ast_module = ast.Module(body=[node], type_ignores=[])
            exec(compile(ast_module, str(path), 'exec'), symbols)
    return symbols


def generate(model, seed):
    data = model['generate_synthetic'](1000, 20000, seed)
    data['source'] = 'Synthetic'
    for column in ('group', 'source'):
        data[column] = data[column].astype('category')
    return data


def rounded_matches(frames, report_path):
    from docx import Document

    tables = Document(report_path).tables
    counts = {}
    for i, (name, frame) in enumerate(frames):
        table = tables[i]
        expected = [[c.text for c in r.cells] for r in table.rows]
        assert len(frame) + 1 == len(expected), name
        assert len(frame.columns) == len(expected[0]), name
        matches = 0
        for row, word in zip(frame.itertuples(index=False, name=None), expected[1:]):
            for value, text in zip(row, word):
                rendered = f'{value:.3f}' if isinstance(value, (float, np.floating)) else str(value)
                assert rendered == text, (name, value, text)
                matches += 1
        counts[name] = matches
    return counts


def plot_modules(reference, runs, frequencies, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
                         'axes.spines.right': False, 'axes.spines.top': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.55), layout='constrained')
    color, deep, anchor = '#366e86', '#153249', '#a24a2b'
    modules = reference['module'].to_numpy()
    quant = 100*runs.groupby('module').misconception_rate.quantile([.025, .5, .975]).unstack()
    ax, counts = axes
    ax.fill_between(modules, quant[.025], quant[.975], color='#d6e7ed', label='Central 95% across runs')
    ax.plot(modules, quant[.5], color=color, linewidth=1.8, label='Median across runs')
    ax.plot(modules, 100*reference.misconception_rate, 'o', markersize=4, color=deep, label='Reference run (seed 42)')
    ax.axhline(20, linestyle='--', color=anchor, linewidth=1)
    ax.text(1.05, 20.45, 'Review threshold', color=anchor, fontsize=8.5)
    ax.set(ylim=(4, 26), ylabel='Interactions with misconception flag (%)')
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.04), ncol=1, frameon=False, fontsize=8)
    counts.bar(modules, 100*frequencies['mean'], color=[color]*8+[anchor, anchor], width=.65)
    counts.set(ylim=(0, 100), ylabel='Replicates flagged for review (%)')
    for number in [9,10]:
        pct = 100*frequencies.loc[number, 'mean']
        counts.text(number, pct+3, f'{pct:g}%', ha='center', color=deep, fontsize=9)
    for axis, title in zip(axes, ('(a) Modeled misconceptions', '(b) Review decisions across 200 runs')):
        axis.set_title(title, loc='left', fontweight='bold', color=deep, fontsize=10.5)
        axis.set(xticks=modules, xlabel='Module', xlim=(.4, 10.6))
        axis.grid(axis='y', color='#e7ebed', linewidth=.6)
        axis.set_axisbelow(True)
    for ext in ('pdf', 'png'):
        fig.savefig(folder / f'module_stability.{ext}', dpi=270, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, default=Path(__file__).resolve().with_name('RAIPE.ipynb'))
    parser.add_argument('--report', type=Path, help='Optional original notebook-generated Word report for cell verification')
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = model_from_notebook(args.notebook)
    data = generate(model, 42)
    observed = model['simulate'](data, 42)
    for key in ('metrics', 'cohorts', 'modules'):
        observed[key].to_csv(args.output / f'{key}.csv', index=key == 'metrics')
    frames = [('metrics', observed['metrics'].T.reset_index()), ('cohorts', observed['cohorts']), ('modules', observed['modules'])]
    matches = rounded_matches(frames, args.report) if args.report else {}
    parameters = model['SYSTEMS']
    contrast_names = ['Instructional accuracy (%)', 'Leakage / sensitive inputs (%)', 'Learning gain (pp)', 'Max within-source disparity (pp)', 'Modeled latency mean (ms)']
    contrasts = []
    module_flags = []
    # A 1,000-seed stride keeps input and outcome generator seeds disjoint across runs.
    for index in range(200):
        seed = 271828 + 1000 * index
        sample = generate(model, seed)
        estimates = model['simulate'](sample, seed)
        metrics = estimates['metrics']
        delta = metrics.loc['Proposed RAIPE', contrast_names] - metrics.loc['Conventional LLM', contrast_names]
        delta['seed'] = seed
        contrasts.append(delta)
        flags = estimates['modules'][['module', 'review_flag', 'misconception_rate', 'accuracy']].copy()
        flags['seed'] = seed
        module_flags.append(flags)
    deltas = pd.DataFrame(contrasts).set_index('seed')
    deltas.to_csv(args.output / 'replicate_contrasts.csv')
    distribution = pd.DataFrame({'mean': deltas.mean(), 'q025': deltas.quantile(.025), 'q975': deltas.quantile(.975), 'mcse_mean': deltas.std()/np.sqrt(len(deltas))})
    distribution.to_csv(args.output / 'replicate_summary.csv')
    module_runs = pd.concat(module_flags, ignore_index=True)
    module_runs.to_csv(args.output / 'module_runs.csv', index=False)
    module_flags = module_runs.groupby('module').review_flag.agg(['sum', 'count', 'mean'])
    module_flags.to_csv(args.output / 'module_flag_frequency.csv')
    # Factorial check: vary only the gain and cohort penalty on a single unchanged synthetic population.
    sensitivity_rows = []
    for gain in (8.0, 18.0):
        for penalty in (.8, 6.0):
            altered = copy.deepcopy(parameters)
            altered['Proposed RAIPE'].update(gain=gain, group_penalty=penalty)
            model['SYSTEMS'] = altered
            result = model['simulate'](data, 42)['metrics'].loc['Proposed RAIPE']
            sensitivity_rows.append({'gain_parameter': gain, 'penalty_parameter':penalty, 'mean_post':result['Post-assessment (%)'], 'mean_gain':result['Learning gain (pp)'], 'cohort_gap':result['Max within-source disparity (pp)']})
    pd.DataFrame(sensitivity_rows).to_csv(args.output / 'factorial_sensitivity.csv', index=False)
    # All identical parameters must produce identical outcomes under common random numbers.
    model['SYSTEMS'] = {name: copy.deepcopy(parameters['Conventional LLM']) for name in parameters}
    null = model['simulate'](data, 42)['metrics']
    assert (null.to_numpy() == null.iloc[0].to_numpy()).all()
    mismatch = np.maximum(data.difficulty - data.proficiency, 0)
    summary = dict(sensitive_count=observed['sensitive_count'], misconception_count=observed['misconception_count'], learners=observed['learner_count'], mean_mismatch=float(mismatch.mean()), mean_abs_distance=float((data.difficulty-data.proficiency).abs().mean()), min_interactions=int(data.groupby('learner_id').size().min()), max_interactions=int(data.groupby('learner_id').size().max()), reference_cells_matched=matches, seed_42_module_flags=int(observed['modules'].review_flag.sum()), equal_parameter_max_difference=float((null-null.iloc[0]).abs().max().max()), notebook_sha256=hashlib.sha256(args.notebook.read_bytes()).hexdigest(), report_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest() if args.report else None, numpy=np.__version__, pandas=pd.__version__)
    (args.output/'audit.json').write_text(json.dumps(summary, indent=2))
    plot_modules(observed['modules'], module_runs, module_flags, args.output)
    print(f'Reproduced seed 42 and 200 additional populations in {args.output.resolve()}')


if __name__ == '__main__':
    main()
