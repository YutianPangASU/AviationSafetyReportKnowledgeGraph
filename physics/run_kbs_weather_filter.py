"""Rerun the physics analysis with dewpoints of exactly 0 F treated as missing.

The NTSB events table stores no blank dewpoint beside a nonzero temperature. A
missing reading appears as 0. The released scripts drop a record only when the
temperature and the dewpoint are both 0, so 5,547 of the 39,770 joined
accidents keep a dewpoint of 0 F. The Knowledge-Based Systems paper excludes
them. This script applies that filter to a temporary copy of the released
scripts, runs them in order, and writes the results to physics/out_kbs/. The
released scripts and physics/out/, which the preprint and the report use, stay
unchanged.

Run from the repository root with the qwen-vllm environment (about 7 minutes):
    python -B physics/run_kbs_weather_filter.py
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
OUT = ROOT / "physics/out_kbs"
PATCHES = [  # file, released condition, condition with the dewpoint filter
    ("validate_carb_icing.py", 'if not (t and d) or (t == "0" and d == "0"):', 'if not (t and d) or d == "0":'),
    ("heldout_occurrence.py", '& ~((df["wx_temp"] == 0) & (df["wx_dew_pt"] == 0))', '& ~(df["wx_dew_pt"] == 0)'),
    ("metar_control.py", "if (t == 0 and d == 0) or", "if d == 0 or"),
    ("violation_rate.py", "not (t == 0 and dp == 0)", "dp != 0"),
    ("severity_groundtruth_check.py", "not (t == 0 and dp == 0)", "dp != 0"),
    # NOAA moved the archive. The released address now returns a web page.
    ("metar_control.py", "https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/{y}/{u}-{w}-{y}.gz",
     "https://noaa-isd-pds.s3.amazonaws.com/isd-lite/data/{y}/{u}-{w}-{y}.gz"),
]
STEPS = ["calibrate_physics", "validate_carb_icing", "ceiling_carb_icing", "sensitivity_carb_icing", "loc_risk_model",
         "ef_risk_model", "risk_uncertainty", "violation_rate", "probability_of_necessity", "heldout_occurrence",
         "metar_control", "severity_groundtruth_check"]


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
        shutil.copytree(ROOT / "physics", work / "physics", ignore=shutil.ignore_patterns("out", "out_kbs", "__pycache__"))
        (work / "physics/out").mkdir()
        shutil.copy(ROOT / "physics/out/stall_prior_values.json", work / "physics/out")
        for name, old, new in PATCHES:
            path = work / "physics" / name
            text = path.read_text()
            if text.count(old) != 1:
                raise ValueError(f"{name}: expected one occurrence of {old!r}")
            path.write_text(text.replace(old, new))
        (work / "event_extraction").symlink_to(ROOT / "event_extraction")
        (work / "data").mkdir()
        (work / "data/NTSB_ASRS").symlink_to(ROOT / "data/NTSB_ASRS")
        shutil.copytree(ROOT / "data/isd_lite", work / "data/isd_lite")     # new station files stay out of the repository
        for empty in (work / "data/isd_lite").glob("*.gz"):
            if empty.stat().st_size == 0:
                empty.unlink()                                             # earlier misses, tried again
        for step in STEPS:
            subprocess.run([sys.executable, "-B", f"physics/{step}.py"], cwd=work, check=True, stdout=subprocess.DEVNULL)
            print("done", step, flush=True)
        subprocess.run([sys.executable, "-B", "physics/run_kbs_weather_filter.py", "benchmark"], cwd=work, check=True,
                       stdout=subprocess.DEVNULL)
        OUT.mkdir(exist_ok=True)
        for result in sorted((work / "physics/out").glob("*.json")):
            shutil.copy(result, OUT)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    if sys.argv[1:] == ["benchmark"]:
        sys.path.insert(0, str(Path.cwd()))
        benchmark()
    else:
        main()
