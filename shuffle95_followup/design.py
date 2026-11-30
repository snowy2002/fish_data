"""Inputs and randomization protocol for the conditional order experiment."""
import csv
import hashlib
import json
from pathlib import Path
import secrets

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
SETTINGS = ROOT / 'protocol.json'
FISH = DATA / 'gain5_20261130'
PREVIOUS = DATA / 'confidence95_followup'
SCOPES = {'fish': 'fish_only.json', 'all': 'winner.json'}


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare():
    fixed = {
        'focal_shuffles_per_scope': 10000, 'new_partitions_per_eligible_group': 100,
        'primary_order_event': 'final quantile output minus full observed count >= 5',
        'intervals': 'central Clopper-Pearson, Bonferroni simultaneous 95% across the two primary proportions',
        'permutation': 'uniform Fisher-Yates via numpy PCG64DXSM, independently keyed by scope/group and replicate',
        'numpy_version': np.__version__, 'parameters': 'retain both earlier C0=72 designs without fitting',
        'median_design': 'retain 341 blocks; for each budget-eligible input verify all feasible internal sizes, using full block frequency bounds',
        'risk_budget': 'count error <0.001 from prior proof; count all admissible caps from design budgets for the original and 100 new partitions',
        'input_hashes': {str(p):digest(p) for p in [*(FISH / s for s in SCOPES.values()),
                                      PREVIOUS/'protocol.json', PREVIOUS/'group_budgets.csv']}}
    if SETTINGS.exists():
        existing = read(SETTINGS)
        assert all(existing[key] == value for key,value in fixed.items())
        return
    fixed['entropy_hex'] = secrets.token_hex(32)
    save(SETTINGS, fixed)


def generator(master, tag, rep):
    payload = f'{master}|{tag}|{rep}'.encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest(), 'little')
    return np.random.Generator(np.random.PCG64DXSM(seed))


if __name__ == '__main__':
    prepare()
