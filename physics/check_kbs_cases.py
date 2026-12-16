"""Reproduce the two report traces, scenario arithmetic and dewpoint sensitivity.

Run from the repository root with the extraction outputs and both NTSB databases.
This check reads the original analysis outputs without changing them.
"""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physics.ceiling_carb_icing import FACTOR, cv_auc, load_joined, p_carb_icing
from physics.leaky_noisy_or import load_presence, load_edges, combine

OUT = Path("physics/out")
LOC = "LOSS_OF_CONTROL_INFLIGHT"
STALL = "STALL"
EF = "ENGINE_FAILURE"
TRACE = {
    "20001206X01924_1": [("ADVERSE_WIND_CONDITION", STALL), ("CONTROL_INPUT_IMPROPER", STALL),
                          (STALL, LOC), (LOC, "GROUND_IMPACT")],
    "20141208X13517_1": [(FACTOR, EF), ("PROCEDURE_NOT_FOLLOWED", EF), (EF, "GROUND_IMPACT")],
}


def check_traces():
    missing = set(TRACE)
    with open("event_extraction/out/full_corpus_v4.jsonl") as records:
        for line in records:
            if not any(k in line for k in missing):
                continue
            r = json.loads(line)
            key, chain = r["record_id"], r["chain"]
            if key not in missing:
                continue
            observed = {(chain[e["src"]]["factor_type"], n["factor_type"])
                        for n in chain for e in n["caused_by"]}
            assert set(TRACE[key]) <= observed, key
            missing.remove(key)
            if not missing:
                break
    assert not missing, missing


def check_fits(data):
    edges = {(e["src"], e["dst"]): e["support"] for e in load_edges()}
    for file, sc in [("loc_risk", "scenario"), ("ef_risk", "icing_scenario")]:
        model = json.loads((OUT / (file + ".json")).read_text())
        factors, target = model["factors"], model["target"]
        print(target, int(data[target].sum()))
        for f in factors:
            x = f["factor"]
            assert edges[x, target] == f["support"]
            assert abs(f["support"] / data[x].sum() - f["q"]) < .0001
            if x in [STALL, FACTOR]:
                print("parent, coexistence, link", x, int(data[x].sum()),
                      int((data[x] * data[target]).sum()), f["support"])
        strengths = np.array([f["p"] for f in factors])

        def evaluate(row):
            prob = np.array([row.get(f["factor"], f["base_rate"]) for f in factors])
            return float(combine(prob, strengths, model["leak"]))

        s = model[sc]
        for arm in [s, *s["counterfactuals"].values()]:
            assert abs(evaluate(arm["pi_overrides"]) - arm["P"]) < .0003
        if target == LOC:
            prior = json.loads((OUT / "calibration.json").read_text())["factors"][STALL]
            wide = prior["scenario_maneuvering"]["gentle_wide"]["calibrated"]
            print("gentle turn with original dispersion", wide, evaluate({**s["pi_overrides"], STALL: wide}))


def weather_sensitivity(data):
    joined = load_joined(keep_zero_dewpoint=True)
    dew_f = joined["dew_c"].to_numpy() * 1.8 + 32
    print("Dewpoints by degree F", {d: int(np.isclose(dew_f, d).sum()) for d in range(-2, 3)})
    for label, frame in [("Missing dewpoints kept as 0 F", joined), ("Removed, as in the paper", joined[~np.isclose(dew_f, 0)])]:
        y = frame[FACTOR].to_numpy(int)
        x = frame[["temp_c", "dew_c"]].to_numpy(float)
        pts = [p_carb_icing(t, d, "descent") for t, d in x]
        phys = roc_auc_score(y, [p.p_ice for p in pts])
        lr = cv_auc(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), x, y)
        iso = IsotonicRegression(out_of_bounds="clip").fit([p.ice_index_hpa for p in pts], y)
        w = p_carb_icing(13, 12, "descent").ice_index_hpa
        g = iso.predict([w, 0]) * data[FACTOR].mean() / y.mean()
        print(label, len(y), y.sum(), "AUC physics, logistic", phys, lr, "scenario, floor", g)


if __name__ == "__main__":
    check_traces()
    data = load_presence()
    check_fits(data)
    weather_sensitivity(data)
