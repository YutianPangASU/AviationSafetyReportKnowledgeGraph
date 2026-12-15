"""Rebuild the vector artwork with saved fits, physical equations and TikZ.

The fits come from physics/out_kbs/, which run_kbs_weather_filter.py writes
with dewpoints of 0 F treated as missing.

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
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from physics.carb_icing_model import p_carb_icing
from physics.factor_models import C172, p_gust_stall_dryden

FIGS = ROOT / "paper/figs"
EXTRACT = ROOT / "event_extraction/out"
WIDTH, FS = 6.48, 9
INK, BLUE, ORANGE, GREEN = "#203241", "#0072B2", "#C45100", "#00765B"
GRID, SHADE, WHITE = "#CED9DF", "#EEF5F8", "#FFFFFF"
ICE, STALL, TURB = "CARBURETOR_OR_INDUCTION_ICING", "STALL", "TURBULENCE_ENCOUNTER"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS, "axes.labelsize": FS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": FS, "savefig.dpi": 600,
    "pdf.fonttype": 42, "lines.linewidth": 1.6, "axes.axisbelow": True,
})


def read_fit(name):
    return json.loads((ROOT / f"physics/out_kbs/{name}.json").read_text())


def save(fig, name):
    fig.savefig(FIGS / f"kbs_{name}.pdf")
    plt.close(fig)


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

    def label(x, y, s, align="center", c=INK, weight="normal"):
        ax.text(x, y, s, ha=align, va="center", color=c, weight=weight)

    left, right = .54, .902

    def xcoord(v):
        return left + (v-xlim[0]) * (right-left)/(xlim[1]-xlim[0])

    ax.axhspan(n-2.5, n-1.5, color=SHADE, zorder=-1)
    for y in [n-.5, -.5]:
        ax.axhline(y, color=INK, lw=.65)
    label(.006, n, "Scenario", "left", weight="bold")
    for _, title, x in columns:
        label(x, n, title, weight="bold")
    label((left+right)/2, n, "Estimate and 95% interval", weight="bold")
    label(.96, n, r"$P(Y)$")
    for tick in ticks:
        x = xcoord(tick)
        ax.plot([x,x], [-.5,n-.5], color=GRID, lw=.55)
        ax.text(x, -.7, f"{tick:.2f}", ha="center", va="top", clip_on=False)
    ax.text((left+right)/2, -1.28, xlabel, ha="center", va="top", clip_on=False)
    ax.plot([xcoord(fit["fitted_mean"])]*2, [-.5, n-.5], ls=(0,(3,2)), color=INK, lw=.8)
    for i, ((row, interval), text) in enumerate(zip(rows, names)):
        y = n-1-i
        color, mark = [(INK,"s"), (ORANGE,"D"), (BLUE,"o")][min(i, 2)]
        if i >= 2:
            ax.plot([.017, .017, .032], [y+1 if i>2 else y+.52, y, y], color=BLUE, lw=.75)
        label(.046 if i>=2 else .006, y, text, "left", color)
        probs = row["pi_overrides"]
        for factor, _, x in columns:
            val = probs[ICE]*q[ICE] if factor == "path" else probs[factor]
            label(x, y, f"{val:.4f}")
        low, high = map(xcoord, interval["ci95"])
        ax.plot([low,high],[y,y],color=color,lw=1.35,marker="|",ms=7)
        ax.plot(xcoord(row["P"]), y, marker=mark, ms=5, mec=WHITE, mew=.5, color=color)
        label(.96, y, f'{row["P"]:.4f}', c=color, weight="bold")
    save(fig, name)


def panels(height):
    fig, (a,b) = plt.subplots(1,2,figsize=(WIDTH,height))
    fig.subplots_adjust(left=.092,right=.98,bottom=.195,top=.91,wspace=.39)
    for ax,tag in zip([a,b],["(a)","(b)"]):
        ax.text(-.17,1.03,tag,transform=ax.transAxes)
    b.grid(axis="y",lw=.45,color=GRID)
    return fig, a, b


def flight():
    fig, a, b = panels(2.65)
    n = np.linspace(1, 2.2, 200)
    vs = C172.vs1g_kcas
    a.plot(n, vs*np.sqrt(n), color=BLUE)
    a.fill_between(n, 50, vs*np.sqrt(n), color=SHADE)
    a.text(1.10, 73, "Above stall speed")
    a.text(1.65, 55, "Below stall speed")
    for load in [1.2, 1.55, 1.8]:
        v = vs*np.sqrt(load)
        a.plot(load, v, "o", color=BLUE, ms=4.5)
        a.annotate(f"{v:.1f}", (load,v), xytext=(-4,6), textcoords="offset points", ha="right")
    a.set(xlabel=r"Load factor $n$", ylabel="Stall speed (kt)", xlim=(1,2.2), ylim=(50,80),
          xticks=[1,1.2,1.4,1.6,1.8,2,2.2])
    wind = np.linspace(10,45,280)
    for speed, color, style in [(1.25, ORANGE, "-"), (1.44, GREEN, "--")]:
        p = [p_gust_stall_dryden(C172, speed*vs, w) for w in wind]
        b.plot(wind,p,style,color=color,label=f"{speed:.2f} "+r"$V_{s,1g}$")
        b.plot(35,p_gust_stall_dryden(C172, speed*vs, 35),"o",color=color,ms=4.5)
    b.axvline(35,ls=":",lw=.8,color=INK,zorder=0)
    b.set(xlabel="Surface wind (kt)", ylabel="Gust stall probability", xlim=(10,45),
          ylim=(-.025,1.0),xticks=[10,20,30,35,40,45])
    b.legend(loc="upper left")
    save(fig, "flight")


def icing_weather():
    """Use the same exclusion as the KBS weather analysis. Save only T and Td."""
    data = ROOT / "physics/out_kbs/icing_weather.npz"
    if (ROOT / "data/NTSB_ASRS/avall.mdb").is_file():
        from physics.ceiling_carb_icing import load_joined
        joined = load_joined()
        joined = joined[~np.isclose(joined["dew_c"] * 1.8 + 32, 0)]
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
    """Restore the original KBS accident scatter and smoothed comparison contours."""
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
    ink, orange = "#1A1A1A", "#D55E00"
    styles = ["--", "-"]
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": .6,
                         "axes.edgecolor": ink, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "xtick.major.width": .6, "ytick.major.width": .6}):
        fig, ax = plt.subplots(figsize=(.74 * WIDTH, 3.25), layout="constrained")
        mesh = ax.pcolormesh(t, d, score, cmap="Greys", vmin=0, vmax=1.6,
                             shading="auto", rasterized=True)
        ax.contour(t, d, score, levels=[.40, .80], colors=ink, linewidths=.9, linestyles=styles)
        # Display jitter only. The model and the contours use recorded values.
        points = cases + np.random.default_rng(0).normal(0, .35, cases.shape)
        ax.scatter(*points.T, s=4.5, c=orange, alpha=.5, lw=0, rasterized=True)
        ax.contour(centers, centers, density, levels=levels, colors=BLUE, linewidths=1.2,
                   linestyles=styles)
        line = plt.Line2D
        ax.legend(handles=[
            line([], [], color=ink, lw=.9, ls="--", label="Moderate zone limit"),
            line([], [], color=ink, lw=.9, label="Serious zone limit"),
            line([], [], color=orange, marker="o", ms=3, lw=0, label="Icing accidents"),
            line([], [], color=BLUE, lw=1.2, ls="--", label="Other accidents, 80%"),
            line([], [], color=BLUE, lw=1.2, label="Other accidents, 50%"),
        ], loc="upper left", handlelength=1.8, borderaxespad=.2)
        ax.set(xlim=(t[0], t[-1]), ylim=(d[0], d[-1]), xlabel=r"Ambient temperature $T$ ($^\circ$C)",
               ylabel=r"Dewpoint $T_d$ ($^\circ$C)")
        bar = fig.colorbar(mesh, ax=ax, fraction=.045, pad=.02, ticks=[0, .25, .5, .75, 1],
                           boundaries=np.linspace(0, 1, 101))
        bar.set_label(r"Chart score $\lambda_{\mathrm{ice}}$")
        bar.outline.set_linewidth(.6)
        save(fig, "icing")


def temporal():
    windows = read_fit("heldout_occurrence")["drift_checks"]["train_windows"]
    years = [int(k[-4:]) for k in windows]
    fig, ax = plt.subplots(figsize=(WIDTH,2.61))
    fig.subplots_adjust(left=.105,right=.68,bottom=.21,top=.95)
    for key, label, color, marker, ls in [
            ("raw_wx", "Corpus and weather", BLUE, "s", "-"),
            ("hybrid", "Hybrid", ORANGE, "o", "--"),
            ("physics_calibrated", "Calibrated physics", GREEN, "^", "-."),
            ("corpus_only", "Corpus", INK, "D", ":")]:
        scores = [r[key] for r in windows.values()]
        ax.plot(years,scores,marker=marker,color=color,ls=ls,ms=5.2,mew=.6,mec=WHITE)
        ax.annotate(f"{scores[-1]:.3f}   {label}",(years[-1],scores[-1]),xytext=(9,0),
                    textcoords="offset points",va="center",color=color)
    ax.set(xlim=(1999.6,2015.35),xticks=years,ylim=(.5,.605),xlabel="Training records before the indicated year",
           ylabel="Icing AUC on later records")
    ax.grid(axis="y",lw=.5,color=GRID)
    save(fig,"temporal")


def diagrams():
    source = (FIGS / "kbs_networks.tex").read_text()
    for category, target, supports in [("LOC-I","SPATIAL_DISORIENTATION",[82,53]),
                                       ("SCF-PP","AIRFRAME_STRUCTURAL_FAILURE",[38,59])]:
        result = json.loads((EXTRACT / f"causation_kg/backdoor_table_{category}.json").read_text())
        parents = next(r["adjustment_set"] for r in result["interventions"] if r["factor"]==target)
        with (EXTRACT / f"aggregate_kg/per_category_dag/{category}.csv").open() as stream:
            counts = {r["src"]:int(r["support_count"]) for r in csv.DictReader(stream)
                      if r["dst"] == target and float(r["bootstrap_stability"]) >= .5}
        assert [counts[p] for p in parents] == supports and f"/{supports[0]}/{supports[1]}" in source
    with tempfile.TemporaryDirectory() as tmp:
        for stem in ("kbs_framework","kbs_chains","kbs_networks"):
            subprocess.run(["pdflatex","-halt-on-error","-interaction=batchmode",
                            "-output-directory="+tmp,stem+".tex"],cwd=FIGS,check=True)
            (FIGS / (stem+".pdf")).write_bytes((Path(tmp)/(stem+".pdf")).read_bytes())


if __name__ == "__main__":
    diagrams()
    scenarios(True)
    scenarios(False)
    flight()
    icing()
    temporal()
