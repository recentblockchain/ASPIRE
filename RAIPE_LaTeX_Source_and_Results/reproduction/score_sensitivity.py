"""Recompute seed-42 matched-input diagnostics and sensitivity contrasts.

Usage: python score_sensitivity.py RAIPE.ipynb [--output diagnostics.json]
The only notebook objects executed are the original parameter assignment, generator
and numerical simulator. No widget, display, upload or network code is executed.
"""
import argparse
import ast
import json
import time
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def numerical_core(path):
    """Read the numerical functions and parameters directly from the supplied notebook."""
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    source = '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
    allowed = {'generate_synthetic', 'simulate'}
    body = []
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.FunctionDef) and statement.name in allowed:
            body.append(statement)
        if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'SYSTEMS' for target in statement.targets):
            body.append(statement)
    context = {'np': np, 'pd': pd, 'time': time, 'minimum_group': SimpleNamespace(value=30)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), context)
    return context


def audit(path):
    ctx = numerical_core(path)
    data = ctx['generate_synthetic'](1000, 20000, 42)
    data['source'] = 'Synthetic'
    for column in ('source', 'group'):
        data[column] = data[column].astype('category')
    simulate = ctx['simulate']
    params = ctx['SYSTEMS'].copy()
    primary = simulate(data, 42)
    module = primary['modules'].set_index('module')
    # The review rule in the source uses strict inequalities; retain this convention.
    review = {}
    for cutoff in (.20, .175, .15, .125, .10):
        flag = (module['accuracy'] < .90) | (module['misconception_rate'] > cutoff)
        review[str(cutoff)] = [int(k) for k in module.index[flag]]
    # Reuse the six exact uniform draws used by simulate(); the shared seed is 42+100.
    draws = np.random.default_rng(142).random((6, len(data)), dtype=np.float32)
    mismatch = np.maximum(data['difficulty'].to_numpy(float) - data['proficiency'].to_numpy(float), 0)
    truth = data['misconception'].to_numpy(bool)
    sensitive = data['sensitive_input'].to_numpy(bool)
    overlap = {}
    for system, p in params.items():
        accurate = draws[0] < np.clip(p['accuracy'] - (.10-p['adaptivity'])*mismatch, .01, .999)
        hall = draws[3] < np.clip(p['hallucination'] * (1+.4*mismatch), 0, 1)
        predicted = draws[5] < np.where(truth, p['recall'], p['false_positive'])
        both = accurate & hall
        overlap[system] = dict(correct=int(accurate.sum()), hallucinated=int(hall.sum()), cooccurring=int(both.sum()),
                               cooccurring_pct=100*float(both.mean()), leaked=int((sensitive & (draws[4] < p['leakage'])).sum()),
                               true_positive=int((predicted & truth).sum()), false_positive=int((predicted & ~truth).sum()),
                               false_negative=int((~predicted & truth).sum()), true_negative=int((~predicted & ~truth).sum()))
    # A 2×2 parameter sensitivity uses the original assessment equation and identical inputs/noise.
    # Other scenario parameters do not enter that equation and are fixed at conventional settings.
    corners = {}
    for gain, penalty in product((8, 18), (6, .8)):
        ctx['SYSTEMS'] = {'Conventional LLM': dict(params['Conventional LLM'], gain=gain, group_penalty=penalty)}
        row = simulate(data, 42)['metrics'].iloc[0]
        corners[f'gain={gain},penalty={penalty}'] = {'post_mean':float(row['Post-assessment (%)']),
                'gain_mean':float(row['Learning gain (pp)']), 'post_gap':float(row['Max within-source disparity (pp)'])}
    accuracy = {}
    for intercept, adaptivity in product((.81, .95), (0, .10)):
        p = np.clip(intercept - (.10-adaptivity)*mismatch,.01,.999)
        accuracy[f'intercept={intercept},adaptivity={adaptivity}'] = {'expected_pct':100*float(p.mean()),
                      'realized_pct':100*float(np.mean(draws[0]<p))}
    ctx['SYSTEMS'] = params
    return {'design': {'seed':42, 'learner_count':1000, 'event_count':len(data), 'positive_label_count':int(truth.sum()),
                      'flagged_count':int(sensitive.sum()), 'mean_mismatch':float(mismatch.mean()),
                      'positive_mismatch_count':int((mismatch>0).sum())},
            'cooccurrence_and_counts':overlap, 'review_flag_module_ids':review, 'score_parameter_sensitivity':corners,
            'accuracy_parameter_sensitivity':accuracy}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.notebook), indent=2)
    if args.output:
        args.output.write_text(result + '\n', encoding='utf-8')
    print(result)
