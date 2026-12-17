"""Rebuild the vector artwork with saved fits, physical equations and TikZ.

The fits come from physics/out/, which run_physics.py writes.

Run python -B physics/make_kbs_figures.py from the repository root.
Requires the analysis environment and TeX Live. Use check_kbs_cases.py
separately to reproduce both report traces and the dewpoint check.
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from physics.carb_icing_model import p_carb_icing
from physics.factor_models import C172, p_gust_stall_dryden

FIGS = ROOT / "paper/figs"
EXTRACT = ROOT / "event_extraction/out"
WIDTH, FS = 6.48, 9
INK, WHITE = "black", "white"
LINE, RULE = 1.15, .65
# Dash lengths and gaps are multiples of the stroke width in Matplotlib.
SOLID, DASHED = "-", (0, (5, 2.5))
DOTTED, DASH_DOT = (0, (1, 2.15)), (0, (6, 2, 1, 2))
REFERENCE, SCENARIO, INTERVENTION = ("D", INK), ("o", WHITE), ("s", INK)
WIND_KT, AIRSPEED_KT = 35, 65
SPEED_RATIOS = [(1.25, SOLID, "o", WHITE), (1.44, DASHED, "s", INK)]
PROB_MIN = 1e-8
ICE, STALL, TURB = "CARBURETOR_OR_INDUCTION_ICING", "STALL", "TURBULENCE_ENCOUNTER"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS, "axes.labelsize": FS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": FS, "savefig.dpi": 300,
    "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
    "savefig.transparent": False, "axes.grid": False, "axes.prop_cycle": plt.cycler(color=[INK]),
    "pdf.fonttype": 42, "lines.linewidth": LINE, "axes.axisbelow": True,
})


def read_fit(name):
    return json.loads((ROOT / f"physics/out/{name}.json").read_text())


def save(fig, name):
    fig.savefig(FIGS / f"kbs_{name}.pdf")
    plt.close(fig)


def typeset(stem, tmp):
    """pdfLaTeX also searches its output directory for intermediate plots."""
    subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode",
                    "-output-directory=" + tmp, stem + ".tex"], cwd=FIGS, check=True)
    (FIGS / (stem + ".pdf")).write_bytes((Path(tmp) / (stem + ".pdf")).read_bytes())


def scenarios(loc):
    """Each row shows the two intermediate values and the combined output."""
    if loc:
        name, mode, skey = "loc", "loss_of_control", "scenario"
        names = ["Corpus reference", "Maneuver in 35 kt wind", "Gentler turn", "Extra 10 kt", "Both changes"]
        actions = ["do(coordinated turn, load factor 1.2)", "do(10 kt gust margin)", "do(both)"]
        columns = [(STALL, "Stall", .325), (TURB, "Turbulence", .45)]
        xlim, ticks = (.153, .253), [.16, .18, .20, .22, .24]
        xlabel = "Probability of loss of control"
    else:
        name, mode, skey = "ef", "engine_failure", "icing_scenario"
        names = ["Corpus reference", "Humid descent", "Carburetor heat", "Drier air"]
        actions = ["do(carburetor heat)", "do(drier air, dewpoint -5 C)"]
        columns = [(ICE, "Icing", .325), ("path", "Icing path", .45)]
        xlim, ticks = (.279, .316), [.28, .29, .30, .31]
        xlabel = "Probability of engine power loss"
    fit, boot = read_fit(name + "_risk"), read_fit("risk_uncertainty")[mode]
    scenario, bounds = fit[skey], boot[skey]
    base = {f["factor"]: f["base_rate"] for f in fit["factors"]}
    q = {f["factor"]: f["q"] for f in fit["factors"]}
    rows = [({"P": fit["fitted_mean"], "pi_overrides": base}, boot["combined_baseline"]),
            (scenario, bounds["combined"])]
    rows += [(scenario["counterfactuals"][a], bounds["counterfactuals"][a]) for a in actions]
    n = len(rows)
    fig = plt.figure(figsize=(WIDTH, .34 * n + .86))
    ax = fig.add_axes([.01, .49 / fig.get_figheight(), .98, 1 - .52 / fig.get_figheight()])
    ax.set(xlim=(0, 1), ylim=(-.53, n+.45))
    ax.set_axis_off()

    def label(x, y, s, align="center", weight="normal"):
        ax.text(x, y, s, ha=align, va="center", weight=weight)

    left, right = .54, .902

    def xcoord(v):
        return left + (v-xlim[0]) * (right-left)/(xlim[1]-xlim[0])

    for y in [n-.5, -.5]:
        ax.axhline(y, color=INK, lw=RULE)
    label(.006, n, "Scenario", "left", weight="bold")
    for _, title, x in columns:
        label(x, n, title, weight="bold")
    label((left+right)/2, n, "Estimate and 95% interval", weight="bold")
    label(.96, n, r"$P(Y)$")
    for tick in ticks:
        x = xcoord(tick)
        ax.plot([x,x], [-.5,-.64], color=INK, lw=RULE, clip_on=False)
        ax.text(x, -.7, f"{tick:.2f}", ha="center", va="top", clip_on=False)
    ax.text((left+right)/2, -1.28, xlabel, ha="center", va="top", clip_on=False)
    reference = xcoord(fit["fitted_mean"])
    ax.plot([reference]*2, [-.5, n-.5], ls=DASHED, color=INK, lw=.8)
    for i, ((row, interval), text) in enumerate(zip(rows, names)):
        y = n-1-i
        mark, fill = (REFERENCE, SCENARIO, INTERVENTION)[min(i, 2)]
        if i >= 2:
            ax.plot([.017, .017, .032], [y+1 if i>2 else y+.52, y, y], color=INK, lw=RULE)
        label(.046 if i>=2 else .006, y, text, "left")
        probs = row["pi_overrides"]
        for factor, _, x in columns:
            val = probs[ICE]*q[ICE] if factor == "path" else probs[factor]
            label(x, y, f"{val:.4f}")
        low, high = map(xcoord, interval["ci95"])
        # Keep a reference line crossing an interval distinct from its end caps.
        if low <= reference <= high:
            ax.plot([reference]*2, [y-.16, y+.16], color=WHITE, lw=1.2)
        ax.plot([low, high], [y, y], color=INK, lw=1, marker="|", ms=6, mew=.8)
        ax.plot(xcoord(row["P"]), y, marker=mark, ms=4.6, mec=INK, mew=.9, mfc=fill)
        label(.96, y, f'{row["P"]:.4f}', weight="bold")
    save(fig, name)


def flight():
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
    fig.subplots_adjust(left=.092, right=.98, bottom=.205, top=.955, wspace=.39)
    n = np.linspace(1, 2.2, 200)
    vs = C172.vs1g_kcas
    a.plot(n, vs*np.sqrt(n), color=INK)
    a.axhline(AIRSPEED_KT, color=INK, ls=DASHED, lw=.8, zorder=0)
    a.text(1.10, 73, "Above stall speed")
    a.text(1.65, 55, "Below stall speed")
    for load in [1.2, 1.55, 1.8]:
        v = vs*np.sqrt(load)
        a.plot(load, v, "o", color=INK, ms=4)
        a.annotate(f"{v:.1f}", (load,v), xytext=(-4,6), textcoords="offset points", ha="right")
    a.set(xlabel=r"Load factor $n$", ylabel="Airspeed [kt]", xlim=(1,2.2), ylim=(50,80),
          xticks=[1,1.2,1.4,1.6,1.8,2,2.2])
    wind = np.linspace(10,45,280)
    # Keep the low-probability curve visible. Do not floor zeros on the log axis.
    b.set_yscale("log", nonpositive="mask")
    handles = []
    for speed, style, marker, fill in SPEED_RATIOS:
        p = [p_gust_stall_dryden(C172, speed*vs, w) for w in wind]
        b.plot(wind, p, ls=style, color=INK)
        symbol = dict(marker=marker, mfc=fill, mec=INK, ms=4.6)
        value = p_gust_stall_dryden(C172, speed*vs, WIND_KT)
        b.plot(WIND_KT, value, **symbol)
        handles.append(plt.Line2D([], [], color=INK, ls=style, **symbol,
                                  label=f"{speed:.2f} " + r"$V_{s,1g}$"))
        if value >= .001:
            text = f"{value:.3f}"
        else:
            mantissa, exponent = f"{value:.2e}".split("e")
            text = rf"${mantissa}\times10^{{{int(exponent)}}}$"
        b.annotate(text, (WIND_KT, value), xytext=(-6, 4), textcoords="offset points", ha="right")
    b.axvline(WIND_KT, ls=DOTTED, lw=.85, color=INK, zorder=0)
    b.set(xlabel="Surface wind [kt]", ylabel="Gust stall probability", xlim=(10,45),
          ylim=(PROB_MIN,1.0),xticks=[10,20,30,35,40,45])
    b.legend(handles=handles, loc="upper left", handlelength=2.6)
    with tempfile.TemporaryDirectory() as tmp:
        fig.savefig(Path(tmp) / "flight_curves.pdf")
        plt.close(fig)
        typeset("kbs_flight", tmp)


def icing_weather():
    """Weather of the joined accidents. Save only T and Td."""
    data = ROOT / "physics/out/icing_weather.npz"
    if (ROOT / "data/NTSB_ASRS/avall.mdb").is_file():
        from physics.ceiling_carb_icing import load_joined
        joined = load_joined()
        xy = joined[["temp_c", "dew_c"]].to_numpy(float)
        positive = joined[ICE].to_numpy(bool)
        cases, others = xy[positive], xy[~positive]
    else:
        # The editable figure package does not require the NTSB databases.
        with np.load(data) as weather:
            cases, others = weather["icing"], weather["other"]
    validation = read_fit("carb_icing_validation")["descent"]
    expected = (validation["icing_accidents"]["n"], validation["non_icing_accidents"]["n"])
    if (len(cases), len(others)) != expected:
        raise ValueError(f"Figure 5 weather counts disagree with the analysis. Expected {expected}.")
    if (ROOT / "data/NTSB_ASRS/avall.mdb").is_file():
        np.savez_compressed(data, icing=cases, other=others)
    return cases, others


def icing():
    """Show the same reported icing cases against two different contour families."""
    from scipy.ndimage import gaussian_filter

    cases, others = icing_weather()
    # Estimate the density on the full weather range before cropping the axes.
    edges = np.arange(-60, 61, 1)
    counts, _, _ = np.histogram2d(*others.T, bins=(edges, edges))
    assert counts.sum() == len(others)
    density = gaussian_filter(counts.T, 2.2)
    centers = (edges[:-1] + edges[1:]) / 2
    ranked = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(ranked) / ranked.sum()
    levels = ranked[np.searchsorted(cumulative, [.80, .50])]

    # Leave room for the five coldest reports clipped by the original axes.
    t, d = np.arange(-23, 42.01, .25), np.arange(-30, 30.01, .25)
    score = np.array([[p_carb_icing(x, y, "descent").p_ice if y <= x else np.nan
                       for x in t] for y in d])
    # Use identical points and scales so readers can compare the two overlays.
    # Only the display coordinates are jittered. Contours use the original inputs.
    points = cases + np.random.default_rng(0).normal(0, .35, cases.shape)
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.97))
    fig.subplots_adjust(left=.09, right=.984, top=.916, bottom=.17, wspace=.24)
    for ax, tag in zip((a, b), ("(a)", "(b)")):
        ax.text(-.17, 1.03, tag, transform=ax.transAxes)
        ax.set(xlim=(t[0], t[-1]), ylim=(d[0], d[-1]),
               xlabel=r"Ambient temperature $T$ [$^\circ$C]")
        ax.scatter(*points.T, s=2.3, color=INK, linewidths=0)
    a.set_ylabel(r"Dewpoint $T_d$ [$^\circ$C]")
    # A narrow white outline keeps the curves legible over the point cloud.
    for ax, x, y, field, cuts, labels in [
        (a, t, d, score, [.40, .80], ["Moderate (0.40)", "Serious (0.80)"]),
        (b, centers, centers, density, levels, ["Other accidents (80%)", "Other accidents (50%)"]),
    ]:
        handles = []
        for level, label, style in zip(cuts, labels, [DASHED, SOLID]):
            curve = ax.contour(x, y, field, levels=[level], colors=INK,
                               linewidths=LINE, linestyles=[style], zorder=2)
            curve.set_path_effects([effects.withStroke(linewidth=LINE+1.5, foreground=WHITE)])
            handles.append(plt.Line2D([], [], color=INK, ls=style, label=label))
        ax.legend(handles=handles, loc="upper left", borderaxespad=.1, handlelength=2.6)
    save(fig, "icing")


def temporal():
    windows = read_fit("heldout_occurrence")["drift_checks"]["train_windows"]
    years = [int(k[-4:]) for k in windows]
    fig, ax = plt.subplots(figsize=(WIDTH,2.61))
    fig.subplots_adjust(left=.105, right=.68, bottom=.21, top=.95)
    # A small dot fits inside the open square where the estimates nearly coincide.
    for key, label, marker, fill, size, style, offset in [
            ("raw_wx", "Corpus and weather", "s", WHITE, 8.9, SOLID, 0),
            ("hybrid", "Hybrid", "^", INK, 5, DASHED, 2.8),
            ("physics_calibrated", "Calibrated physics", "o", INK, 2.8, DASH_DOT, -2.8),
            ("corpus_only", "Corpus", "D", WHITE, 4.6, DOTTED, 0)]:
        scores = [r[key] for r in windows.values()]
        ax.plot(years, scores, color=INK, ls=style)
        ax.plot(years, scores, marker=marker, mfc=fill, mec=INK, ls="none",
                ms=size, mew=.85 if fill == WHITE else .25, zorder=3)
        ax.annotate(f"{scores[-1]:.3f}   {label}", (years[-1], scores[-1]),
                    xytext=(11, offset), textcoords="offset points", va="center")
    ax.set(xlim=(1999.6,2015.35),xticks=years,ylim=(.5,.605),xlabel="Training records before the indicated year",
           ylabel="Icing AUC on later records")
    save(fig,"temporal")


def diagrams():
    source = (FIGS / "kbs_networks.tex").read_text()
    for category, target, parents in [
            ("LOC-I", "SPATIAL_DISORIENTATION", ["LOW_VISIBILITY_OR_IMC", "DARK_NIGHT_OR_LOW_LIGHT"]),
            ("SCF-PP", "AIRFRAME_STRUCTURAL_FAILURE", ["LANDING_GEAR_ANOMALY", "STRUCTURAL_OVERLOAD"])]:
        result = json.loads((EXTRACT / f"causation_kg/backdoor_table_{category}.json").read_text())
        row = next(r for r in result["interventions"] if r["factor"] == target)
        if row["adjustment_set"] != parents or result["n_boot"] != 400:
            raise ValueError(f"Check Figure 8 parents and bootstrap count for {category}.")
        with (EXTRACT / f"aggregate_kg/per_category_dag/{category}.csv").open() as stream:
            counts = {r["src"]:int(r["support_count"]) for r in csv.DictReader(stream)
                      if r["dst"] == target and float(r["bootstrap_stability"]) >= .5}
        values = [row["crude_effect"], row["adjusted_effect"], *row["ci95"]]
        marks = "".join(f"/{counts[p]}" for p in parents) + "".join(f"/{v:.4f}" for v in values)
        if marks not in source:
            raise ValueError(f"Check Figure 8 counts, estimates and intervals for {category}.")
    with tempfile.TemporaryDirectory() as tmp:
        for stem in ("kbs_framework","kbs_chains","kbs_networks"):
            typeset(stem, tmp)


if __name__ == "__main__":
    diagrams()
    scenarios(True)
    scenarios(False)
    flight()
    icing()
    temporal()
