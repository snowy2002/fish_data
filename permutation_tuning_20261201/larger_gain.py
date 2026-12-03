"""Use the final confirmation endpoint to check a larger gain on the fixed RAJA21 table."""
import json
import numpy as np

from tune import ROOT, design, events, ordered_sample, hit_probabilities, seed_for, save_csv, save_json
from confirm_orders import confirm, protocol


def main():
    site=json.loads((ROOT/"frozen_site.json").read_text())
    h=site["histogram"];d=len(h);m=sum(h.values());b=site["bound"]
    # Simple constants, with the same half-integer budget rule in every cell.
    options={n:[design(n,float(C),.5,"lifted",m,b) for C in [70,70.025,70.05,70.075,70.1,70.15,70.2,70.3,70.4,70.5,70.75,71]]
             for n in range(d+2,b+1)}
    tally={n:np.zeros(len(v),dtype=int) for n,v in options.items()}
    train_size=1024
    for i in range(train_size):
        rr=events(ordered_sample(h,seed_for(site["site_id"],"larger-gain-training-v1",i)))
        for n,ss in options.items():
            assert all(s["N"]==n for s in ss)
            # Threshold n-1 tests whether the full output reaches the proposed cap.
            means=np.array([s["mu"] for s in ss])
            tally[n]+=hit_probabilities(rr,n-1,n,means)>.98
    training=[dict(**s,hits=int(tally[n][j]),repeats=train_size,rate=tally[n][j]/train_size)
              for n,ss in options.items() for j,s in enumerate(ss)]
    save_csv(ROOT/"larger_gain_training.csv",training)
    # Pursue the largest gain with training frequency >=97%, leaving margin
    # over the 95% confirmation target. Select on training orders only.
    eligible=[s for s in training if s["rate"]>=.97]
    winner=max(eligible,key=lambda s:(s["n"],s["hits"],-s["C0"])) if eligible else max(training,key=lambda s:s["hits"])
    choice=dict(label="larger_RAJA21_gain",scope=site["site_id"],design=winner,gain_needed=winner["n"]-d)
    path=ROOT/"frozen_larger_gain.json"
    frozen=dict(confirmed=[choice],repeats=6000,one_sided_alpha=.001,criterion="returned estimate reaches the chosen cap")
    if path.exists():
        assert json.loads(path.read_text())==frozen
    else:
        save_json(path,frozen)
    master=protocol("larger_gain_protocol.json",path)
    confirm({site["site_id"]:h},[choice],master,6000,0,.001,"larger_gain")


if __name__=="__main__":
    main()
