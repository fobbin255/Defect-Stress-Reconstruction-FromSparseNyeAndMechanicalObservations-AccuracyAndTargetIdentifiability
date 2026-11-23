"""Emit the observed scalars on all 25 source/layout pairs, including both cusp shifts."""
from benchmark import *
def main():
    out=HERE/"observations"
    out.mkdir(exist_ok=True)
    for case in CASES+PROTOCOL["extra_sources"]:
        for seed in SEEDS:
            d=dataset(case,seed)
            np.savez_compressed(out/f"{case}_{seed}.npz", nye_points=d["sp"], nye_site_ids=d["sites"],
                observed_nye=d["ya"], mechanical_points=build()["mp"], observed_mechanics=d["ym"],
                mechanical_acquisition_order=d["order"], mechanical_scales=d["scales"],
                evaluation_points=build()["ev"], reference_stress_order12=d["stress"], reference_eta=d["eta"])
if __name__=="__main__":
    main()

