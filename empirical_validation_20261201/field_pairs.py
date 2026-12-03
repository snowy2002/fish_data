"""Check prospective within-station extrapolations against separate real survey IDs.

Use only the fish_data survey inventories as observations. taxonomy.csv is the
species_name/class lookup from NRMN_global_reef_fish_20261104.csv, with alternate
class names joined by '|'. The source hash is in gain5_20261130/data_audit.json.
"""

from collections import defaultdict
import json
import numpy as np

from validate import DATA, OUT, Estimators, csv_write, fish_names, generator, inventory, json_write

M, N, CONSTANT = 2428, 103, 72
FIELD_DESIGNS = [(M,N,CONSTANT),(8192,640,70),(16384,640,70),(32768,448,70)]


def fish(group, accepted):
    return {s: c for s,c in zip(group['species'], group['counts']) if s in accepted}


def load_sites():
    groups = json.loads((DATA/'gain5_20261130/candidates.json').read_text())
    accepted = fish_names()
    sites = defaultdict(lambda: defaultdict(list))
    for group in groups:
        meta = group['metadata']
        if group['kind']!='survey' or meta.get('program')!='RLS':
            continue
        code = meta['site_code']
        if code in ('', 'nan', 'RAJA3'):
            continue
        station = (meta['country'],code)
        visit = (meta['survey_date'],meta['ecoregion'])
        sites[station][visit].append(group)
    return sites, groups, accepted


def test_stations(sites, accepted, m, n, constant):
    calc = Estimators(m,n,constant,None)
    table, audit = calc.mean_table(3004)
    rows = []
    for (country,code),visits in sorted(sites.items()):
        for (day,region),same_day in sorted(visits.items()):
            if len(same_day)<2:
                continue
            first,second = sorted(same_day,key=lambda g:g['key'])[:2]
            train = fish(first,accepted)
            check = fish(second,accepted)
            if sum(train.values())<m or not check:
                continue
            names = sorted(train)
            population = np.array([train[s] for s in names])
            rng = generator('field-site-confirmation',first['key'])
            hist = rng.multivariate_hypergeometric(population,m)
            obs = {name:int(v) for name,v in zip(names,hist) if v>0}
            ref = dict(check)
            for name,v in obs.items():
                ref[name] = ref.get(name,0)+v
            rank = np.cumsum(sorted(ref.values(),reverse=True))
            effective = int(np.searchsorted(rank,(1-calc.epsilon)*rank[-1])+1)
            estimate = int(calc.mean_output(hist[None,:],table)[0])
            correct = min(effective,n)<=estimate<=min(len(ref),n)
            strict = estimate>len(obs)
            rows.append(dict(country=country,site=code,ecoregion=region,date=day,
                             train_survey=first['key'],test_survey=second['key'],
                             raw_train_fish_sightings=sum(train.values()),train_m=m,train_D=len(obs),
                             test_sightings=sum(check.values()),test_D=len(check),
                             additional_species_in_test=len(ref)-len(obs),reference_species=len(ref),
                             reference_effective=effective,n=n,C0=constant,epsilon=calc.epsilon,
                             rb_mean=estimate,gain=estimate-len(obs),correct=int(correct),
                             strict_gain=int(strict),joint=int(correct and strict)))
            break  # keep the earliest eligible date per station
    assert len({(r['country'],r['site']) for r in rows})==len(rows)
    summary=dict(stations=len(rows),correct=sum(r['correct'] for r in rows),
                 strict_gain=sum(r['strict_gain'] for r in rows),joint=sum(r['joint'] for r in rows),
                 m=m,n=n,C0=constant,epsilon=calc.epsilon,kernel_audit=audit)
    return rows,summary


def run():
    sites,groups,accepted=load_sites()
    results=[test_stations(sites,accepted,*spec) for spec in FIELD_DESIGNS]
    rows,_=results[0]
    csv_write('field_pairs.csv',[r for part,_ in results for r in part])
    calc=Estimators(M,N,CONSTANT,None)
    target = next(g for g in groups if g['key']=='912344510')
    companion = next(g for g in groups if g['key']=='912344512')
    a,b = fish(target,accepted),fish(companion,accepted)
    names,counts=inventory('raja')
    assert a==dict(zip(names,counts))
    table,_=calc.mean_table(len(a))
    additional=sorted(b.keys()-a.keys())
    csv_write('same_day_all_verified_fish.csv',[dict(training_survey=target['key'],
              verification_survey=companion['key'],species=name,sightings=b[name]) for name in additional])
    base_names,base_counts=inventory('excel')
    excluded={s:int(v) for s,v in zip(base_names,base_counts) if s not in accepted}
    covered=sum(r['correct'] for r in rows)
    strict=sum(r['strict_gain'] for r in rows)
    joint=sum(r['joint'] for r in rows)
    json_write('field_summary.json',dict(stations=len(rows),correct=covered,strict_gain=strict,
             joint=joint,joint_fraction=joint/len(rows),n=N,m=M,C0=CONSTANT,epsilon=calc.epsilon,
             schedule='RLS only; one earliest budget-eligible same-day visit per country/site; first two sorted survey IDs. Excludes focal RAJA3. Local registry contains groups originally screened for >=20 taxa.',
             reference='subsample of first survey plus whole second survey; omitted first-survey sightings do not enter reference',
             matched_designs=[s for _,s in results],workbook_excluded=excluded,
             taxonomy_lookup_source=json.loads((DATA/'gain5_20261130/data_audit.json').read_text())['source'],
             taxonomy_source_sha256=json.loads((DATA/'gain5_20261130/data_audit.json').read_text())['sha256'],
             focal=dict(first=target['key'],second=companion['key'],first_D=len(a),second_D=len(b),
                        newly_documented=len(additional),pooled_fish_species=len(a.keys()|b.keys()),
                        first_rb_mean=int(calc.mean_output(counts[None,:],table)[0]))))
    print([(s['m'],s['stations'],s['correct'],s['joint']) for _,s in results],'RAJA3',len(additional),flush=True)


if __name__=='__main__':
    run()
