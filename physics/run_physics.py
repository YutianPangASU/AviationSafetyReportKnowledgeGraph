"""Rerun the whole physics analysis and write its results to physics/out/.

The scripts run in order in a temporary copy, so station files that the routine
weather comparison downloads stay out of the repository.

Run from the repository root with the qwen-vllm environment (about 7 minutes):
    python -B physics/run_physics.py
Needs both NTSB databases, mdb-export and a connection for NOAA station files
that are not in data/isd_lite/.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "physics/out"
STEPS = ["calibrate_physics", "validate_carb_icing", "ceiling_carb_icing", "sensitivity_carb_icing", "loc_risk_model",
         "ef_risk_model", "risk_uncertainty", "violation_rate", "probability_of_necessity", "heldout_occurrence",
         "metar_control", "severity_groundtruth_check"]
LOGGED = ["risk_uncertainty", "violation_rate", "heldout_occurrence", "metar_control"]     # printed summaries are released too


def benchmark() -> None:
    """Density ratio benchmark and paired test of the weather comparison, for one weather sample."""
    import numpy as np
    from scipy.ndimage import gaussian_filter
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from physics.ceiling_carb_icing import FACTOR, load_joined, p_carb_icing
    from physics.heldout_occurrence import delong_ci, delong_paired
    data = load_joined()
    y, x = data[FACTOR].to_numpy(int), data[["temp_c", "dew_c"]].to_numpy(float)
    chart = np.array([p_carb_icing(t, d, "descent").p_ice for t, d in x])
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    logistic = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), x, y,
                                 cv=folds, method="predict_proba")[:, 1]
    out = {"n": len(y), "n_icing": int(y.sum()), "brier_chart": float(((chart - y) ** 2).mean()),
           "physics_descent": delong_ci(y, chart), "logistic_minus_physics": delong_paired(y, logistic, chart)}
    for width in (3.0, 2.0):                # bandwidth in degrees C, on a grid of 0.5 degrees
        score = np.zeros(len(y))
        for train, test in folds.split(x, y):
            density = []
            for label in (1, 0):
                points = x[train][y[train] == label]
                grid = np.histogram2d(points[:, 0], points[:, 1], bins=[np.arange(-60, 61, .5)] * 2)[0]
                grid = gaussian_filter(grid / grid.sum(), width / .5) + 1e-12
                cell = np.clip(((x[test] + 60) / .5).astype(int), 0, 239)
                density.append(grid[cell[:, 0], cell[:, 1]])
            score[test] = np.log(density[0] / density[1])
        out[f"density_ratio_{width:.0f}C"] = delong_ci(y, score)
    Path("physics/out/weather_benchmark.json").write_text(json.dumps(out, indent=2))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(ROOT / "physics", work / "physics", ignore=shutil.ignore_patterns("out", "__pycache__"))
        (work / "physics/out").mkdir()
        shutil.copy(ROOT / "physics/out/stall_prior_values.json", work / "physics/out")
        (work / "event_extraction").symlink_to(ROOT / "event_extraction")
        (work / "data").mkdir()
        (work / "data/NTSB_ASRS").symlink_to(ROOT / "data/NTSB_ASRS")
        shutil.copytree(ROOT / "data/isd_lite", work / "data/isd_lite")     # new station files stay out of the repository
        for empty in (work / "data/isd_lite").glob("*.gz"):
            if empty.stat().st_size == 0:
                empty.unlink()                                             # earlier misses, tried again
        for step in STEPS:
            run = subprocess.run([sys.executable, "-W", "ignore", "-B", f"physics/{step}.py"], cwd=work, check=True,
                                 stdout=subprocess.PIPE, text=True)
            if step in LOGGED:
                (work / f"physics/out/{step}_run.log").write_text(run.stdout)
            print("done", step, flush=True)
        subprocess.run([sys.executable, "-B", "physics/run_physics.py", "benchmark"], cwd=work, check=True,
                       stdout=subprocess.DEVNULL)
        OUT.mkdir(exist_ok=True)
        for result in sorted((work / "physics/out").iterdir()):
            shutil.copy(result, OUT)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    if sys.argv[1:] == ["benchmark"]:
        sys.path.insert(0, str(Path.cwd()))
        benchmark()
    else:
        main()
