"""Replay the two documented +5 examples; use stored complete group counts."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,'/home/snowy/fish_data/multi_dataset_20261130')
from algorithm import evaluate,events
from verify import verify
R=Path(__file__).resolve().parent
whole=json.loads((R/'winner.json').read_text());fish=json.loads((R/'fish_only.json').read_text())
for label,record in [('all_valid_species',whole),('fish_only',fish)]:
 p=record['population'];w=record['result'];seq=np.repeat(np.arange(len(p['counts']),dtype=np.int32),p['counts']);np.random.default_rng(w['seed']).shuffle(seq)
 for version in ['eq9','lifted']:
  r=evaluate(events(seq),w['n'],w['C0'],version);assert r['output']-r['D']==5
  print(label,version,json.dumps({k:r[k] for k in ['m','D','n','C0','epsilon','Q','output','gain']}))
 assert verify(w,p)['passed'];print('High-precision quantile certificate PASS')
