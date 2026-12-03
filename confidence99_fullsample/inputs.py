"""Rebuild the two complete histograms and the survey roster from source data."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
OSST = DATA.parent / "OSST"
RAW = (OSST / "data/public_ecology/02_community_abundance/reef_life_survey/raw"
       / "NRMN_global_reef_fish_20261104.csv")
WORKBOOK = DATA / "NRMN_2013_礁鱼物种分布.xlsx"
REGION = "Exmouth to Broome"
FOCAL_ID = "912344510"
SCOPES = ("workbook_2013", "raja3_fish")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inventory():
    columns = ["survey_id", "program", "ecoregion", "survey_date", "method",
               "class", "species_name", "total", "site_code", "depth"]
    surveys, regions = set(), set()
    counts = {scope: Counter() for scope in SCOPES}
    followups = {scope: defaultdict(Counter) for scope in SCOPES}
    followup_ids = {scope: defaultdict(set) for scope in SCOPES}
    followup_dates = {scope: defaultdict(set) for scope in SCOPES}
    original_classes = {scope: defaultdict(set) for scope in SCOPES}
    original_depths = {scope: set() for scope in SCOPES}
    followup_depths = {scope: defaultdict(set) for scope in SCOPES}
    for chunk in pd.read_csv(RAW, usecols=columns, dtype=str, chunksize=180_000,
                             keep_default_na=False):
        year = chunk.survey_date.str[:4]
        key = chunk[["program", "ecoregion"]].assign(year=year).drop_duplicates()
        regions.update(key.itertuples(index=False, name=None))
        surveys.update(chunk.survey_id.unique())
        # Count geographic/time frames before filtering or looking at their species.
        region = chunk.program.eq("RLS") & chunk.ecoregion.eq(REGION)
        site = chunk.program.eq("RLS") & chunk.site_code.eq("RAJA3")
        x = chunk[(region & year.ge("2013")) | site].copy()
        number = pd.to_numeric(x.total, errors="coerce")
        name = x.species_name.str.strip()
        valid = (pd.to_numeric(x.method, errors="coerce").eq(1) &
                 name.str.fullmatch("[A-Z][a-z]+ [a-z]+") &
                 number.gt(0) & number.mod(1).eq(0))
        x = x.loc[valid].copy()
        x["total"] = number.loc[valid].astype("int64")
        x["species_name"] = name.loc[valid]
        reg = x.program.eq("RLS") & x.ecoregion.eq(REGION)
        fish = x.program.eq("RLS") & x.site_code.eq("RAJA3") & x["class"].eq("Actinopterygii")
        masks = {
            "workbook_2013": (reg & x.survey_date.str.startswith("2013"),
                              reg & x.survey_date.str[:4].gt("2013")),
            "raja3_fish": (fish & x.survey_id.eq(FOCAL_ID),
                           fish & x.survey_date.ge("2014-08-25") &
                           x.survey_id.ne(FOCAL_ID)),
        }
        for scope, (original, later) in masks.items():
            base = x.loc[original]
            counts[scope].update(base.groupby("species_name").total.sum().to_dict())
            for cls, part in base.groupby("class"):
                original_classes[scope][cls].update(part.species_name.unique())
            original_depths[scope].update(base.depth.unique())
            other = x.loc[later]
            period = other.survey_date.str[:4] if scope == "workbook_2013" else other.survey_date
            for key, block in other.groupby(period):
                followups[scope][key].update(block.groupby("species_name").total.sum().to_dict())
                followup_ids[scope][key].update(block.survey_id.unique())
                followup_dates[scope][key].update(block.survey_date.unique())
                followup_depths[scope][key].update(block.depth.unique())

    book = pd.read_excel(WORKBOOK, sheet_name="物种明细", header=None).iloc[7:]
    assert book[1].is_unique
    book_counts = dict(zip(book[1].str.strip(), book[2].astype(int)))
    assert counts["workbook_2013"] == book_counts
    f = pd.read_excel(WORKBOOK, sheet_name="目击次数频数表", header=None).iloc[7:]
    assert dict(zip(f[0].astype(int), f[1].astype(int))) == Counter(book_counts.values())
    prior_fish = pd.read_csv(DATA / "gain5_20261130/fish_only_counts.csv")
    assert counts["raja3_fish"] == dict(zip(prior_fish.species_name, prior_fish["count"]))
    audit = {"raw_sha256": digest(RAW), "workbook_sha256": digest(WORKBOOK),
             "raw_file": str(RAW), "workbook": str(WORKBOOK),
             "roster_before_species_filter": {"surveys": len(surveys), "region_years": len(regions)},
             "observed_species_by_source_class": {
                 scope: {cls: len(names) for cls, names in sorted(values.items())}
                 for scope, values in original_classes.items()}, "confirmation": {}}
    additions = []
    for scope in SCOPES:
        # Earliest available comparison period, chosen from dates alone.
        key = min(followups[scope], default="")
        original, later = counts[scope], followups[scope][key]
        new = sorted(later.keys() - original.keys())
        dates = sorted(followup_dates[scope][key])
        audit["confirmation"][scope] = {
            "comparison_period": key, "other_surveys": len(followup_ids[scope][key]),
            "survey_ids": sorted(followup_ids[scope][key]), "date_range": [dates[0], dates[-1]] if dates else [],
            "original_depths_m": sorted(original_depths[scope]),
            "comparison_depths_m": sorted(followup_depths[scope][key]),
            "later_individuals": sum(later.values()), "later_distinct": len(later),
            "shared_with_original": len(original.keys() & later.keys()),
            "new_in_followup": len(new), "union_distinct": len(original) + len(new)}
        additions.extend({"scope": scope, "species": species, "later_sightings": later[species]}
                         for species in new)
    save_json(ROOT / "source_audit.json", audit)
    if additions:
        save_csv(ROOT / "later_species.csv", additions)
    return counts, audit
