"""
rl_narrow/plot_results_v3.py
----------------------------
v3 = v2 plus emphasis on the digital twin-enabled online group (light navy band and navy labels in (a),
navy legend title); v2 is kept unchanged.
Restyled copy of rl_narrow/plot_results.py (same data and layout): restrained palette -- the two digital
twin-enabled online methods in two blues (filled markers), offline baselines in distinct muted hues (hollow markers; constant power hatched grey);
no tinted group bands (a thin rule separates the groups), plain black group headers, black annotation.

Paper figure of the real-physics comparison (narrow setting), from rl_narrow/results_real/*.json:
  (a) average per-layer reward of each method (bars: mean over layers, episodes and seeds;
      error bars: std across seeds, or across episodes for single-run methods);
  (b) per-layer reward (mean over episodes and seeds; band: std across seeds for multi-seed methods).
Reward = method.tex reward with w = 1, i.e. the ROI mean exp(-d / W_T) of the real end-of-heating field,
so every method is scored on the same physical quality measure. Constant power: the best value in
hindsight on these episodes. Methods are grouped into digital twin-enabled online RL and offline methods
(no digital twin); the Kalman filter is not shown.

    python -m rl_narrow.plot_results --results_dir rl_narrow/results_real \
        --out rl_narrow/results_real/figures/fig_rl_comparison_v3
"""

import argparse
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from surrogate_model_v3.paper_figure_ood import PAPER_RC, INK_2, GRID, _panel_label

# display order and style (family name as written by rl_narrow/jobs/eval_real.sh); group: "online" uses the
# digital twin, "offline" never does (Kalman filter deliberately not shown)
ONLINE_TITLE = "Digital twin-enabled online RL"
OFFLINE_TITLE = "Offline methods (baselines)"
STYLE = [
    ("PG shaped (ours)",  "Online PG",          "#1f4e79", "o", 1.7, "online"),
    ("Online Q shaped",   "Online Q-learning",  "#4a90c9", "s", 1.7, "online"),
    ("Offline FQI",       "Offline Q-learning", "#b5543c", "D", 1.0, "offline"),
    ("Offline CQL",       "Offline CQL",        "#7d5ba6", "^", 1.0, "offline"),
    ("Offline IQL",       "Offline IQL",        "#d4a03c", "v", 1.0, "offline"),
    ("Proportional",      "Proportional",       "#5b8a72", "x", 1.0, "offline"),
    ("Constant",          None,                 "#9a9a9a", "",  1.0, "offline"),   # label set from best power
]
HEAD = "#1a1a1a"                                                # group headers / legend titles
DT, DT_BAND, DT_GAIN = "#1f4e79", "#e8f0f8", "#c9dbee"          # digital twin emphasis (navy)


def load(results_dir):
    fams, const = {}, []
    for f in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        r = json.load(open(f))
        if not r.get("rows"):
            continue
        L = max(x["layer"] for x in r["rows"])
        cts = sorted({x["cool_time"] for x in r["rows"]})
        M = np.array([[np.mean([x["score_heat"] for x in r["rows"] if x["cool_time"] == ct and x["layer"] == l])
                       for l in range(1, L + 1)] for ct in cts])                     # (episodes, layers)
        if r["type"] == "const":
            const.append((float(r["path"]), M))
        else:
            fams.setdefault(re.sub(r"\s*seed\s*\d+\s*$", "", r["method"]).strip(), []).append(M)
    if const:
        p_best, M_best = max(const, key=lambda c: c[1].mean())
        fams[f"Constant"] = [M_best]
        fams["_const_power"] = p_best
    return fams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="rl_narrow/results_real")
    ap.add_argument("--out", default="rl_narrow/results_real/figures/fig_rl_comparison_v3")
    args = ap.parse_args()
    fams = load(args.results_dir)
    p_best = fams.pop("_const_power", None)

    plt.rcParams.update(PAPER_RC)
    plt.rcParams.update({"axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333"})
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1.2], wspace=0.42))
    rows = []
    for key, label, col, mk, lw, grp in STYLE:
        if key not in fams:
            continue
        Ms = fams[key]
        label = label or f"Constant ({p_best:.0f} W, best)"
        per_seed = np.array([M.mean() for M in Ms])
        mean = per_seed.mean()
        err = per_seed.std() if len(Ms) > 1 else Ms[0].mean(1).std()
        curve = np.stack([M.mean(0) for M in Ms])                                    # (seeds, layers)
        rows.append((label, col, mk, lw, mean, err, curve, grp))

    # sort within each group by average reward (best first)
    rows = sorted(rows, key=lambda r: (r[7] != "online", -r[4]))

    # (a) average reward (bars from zero)
    ypos, y, headers = {}, 0.0, []
    for grp, title in (("online", ONLINE_TITLE), ("offline", OFFLINE_TITLE)):
        members = [r for r in rows if r[7] == grp]
        if not members:
            continue
        top = y
        headers.append((y, title, grp)); y -= 0.9
        for r in members:
            ypos[r[0]] = y; y -= 1.0
        y -= 0.35
    seps = [ypos[[r for r in rows if r[7] == "offline"][0][0]] + 1.6]    # thin rule midway between the two groups
    axa.axhspan(seps[0], 0.6, xmax=0.86, color=DT_BAND, lw=0, zorder=0)      # online group highlighted
    x_lo, x_hi = 0.0, 1.05
    for label, col, mk, _lw, mean, err, _c, grp in rows:
        yi = ypos[label]
        const = label.startswith("Constant")
        axa.barh(yi, mean, xerr=err, color="white" if const else col, height=0.62, zorder=2,
                 edgecolor=col if const else "none", hatch="////" if const else None, lw=0.8,
                 error_kw=dict(ecolor="#1a1a1a", lw=0.7, capsize=2.0))
        axa.text(mean + err + 0.012, yi, f"{mean:.3f}", va="center", ha="left", fontsize=6.9,
                 color=DT if grp == "online" else "#1a1a1a", fontweight="bold" if grp == "online" else "normal",
                 zorder=5)
    for ys_ in seps:
        axa.axhline(ys_, xmax=0.86, color="#9a9a9a", lw=0.6, zorder=1)   # stops short of the +x% bracket
    for yh, title, grp in headers:
        axa.text(0.008, yh, title, ha="left", va="center", fontsize=7.4, fontweight="bold", color=DT if grp == "online" else HEAD,
                 zorder=3)
    best_on = max((r for r in rows if r[7] == "online"), key=lambda r: r[4])
    best_off = max((r for r in rows if r[7] == "offline"), key=lambda r: r[4])
    gain = 100.0 * (best_on[4] / best_off[4] - 1.0)
    xb = x_hi - 0.025
    axa.annotate("", xy=(xb, ypos[best_on[0]]), xytext=(xb, ypos[best_off[0]]),
                 arrowprops=dict(arrowstyle="<->", color=DT, lw=0.9, shrinkA=2, shrinkB=2), zorder=5)
    axa.text(xb - 0.008, (ypos[best_on[0]] + ypos[best_off[0]]) / 2 - 0.15, f"+{gain:.0f}%", ha="right",
             va="center", fontsize=7.6, color=DT, fontweight="bold", zorder=5,
             bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    axa.set_yticks([ypos[r[0]] for r in rows])
    axa.set_yticklabels([r[0] for r in rows])
    for t, r in zip(axa.get_yticklabels(), rows):
        if r[7] == "online":
            t.set_color(DT); t.set_fontweight("bold")
    axa.set_ylim(y + 0.3, 0.6)
    axa.set_xlim(x_lo, x_hi)
    axa.set_xlabel("Average per-layer reward")
    axa.grid(axis="x", color="#e6e6e6", lw=0.5); axa.set_axisbelow(True)
    axa.tick_params(axis="y", length=0)
    _panel_label(axa, "a", x=-0.10)
    axa.set_title("Average reward over all layers", pad=11, fontsize=9.5, fontweight="bold")

    # (b) per-layer reward: online solid / offline dashed; bands = std across seeds
    handles = {"online": [], "offline": []}
    Lx = np.arange(1, rows[0][6].shape[1] + 1)
    for label, col, mk, lw, _m, _e, curve, grp in rows[::-1]:
        mu = curve.mean(0)
        if curve.shape[0] > 1:
            axb.fill_between(Lx, mu - curve.std(0), mu + curve.std(0), color=col, alpha=0.12, lw=0, zorder=2)
        ls = "-" if grp == "online" else ((0, (1.2, 1.2)) if label.startswith("Constant") else (0, (3.5, 1.6)))
        h, = axb.plot(Lx, mu, color=col, marker=mk or None, ms=4.2 if grp == "online" else 3.6,
                      mfc=col if grp == "online" else "white", mec=col, mew=0.8, lw=lw, label=label, ls=ls,
                      zorder=5 if grp == "online" else 3)
        handles[grp].insert(0, h)
    axb.set_xlabel("Layer")
    axb.set_ylabel("Reward")
    axb.set_xticks(range(1, 13))
    axb.set_xlim(0.6, 12.4)
    axb.set_ylim(0.3, 1.0)
    axb.grid(axis="y", color="#e6e6e6", lw=0.5); axb.set_axisbelow(True)
    leg_kw = dict(fontsize=6.8, frameon=False, handlelength=2.4, columnspacing=1.2, title_fontsize=7.2)
    l1 = fig.legend(handles["online"], [h.get_label() for h in handles["online"]], ncol=1, loc="upper left",
                    bbox_to_anchor=(0.08, -0.01), title=ONLINE_TITLE, **leg_kw)
    l2 = fig.legend(handles["offline"], [h.get_label() for h in handles["offline"]], ncol=3, loc="upper left",
                    bbox_to_anchor=(0.40, -0.01), title=OFFLINE_TITLE, **leg_kw)
    for lg, c in ((l1, DT), (l2, HEAD)):
        lg.get_title().set_fontweight("bold"); lg.get_title().set_color(c)
        lg._legend_box.align = "left"
    _panel_label(axb, "b", x=-0.13)
    axb.set_title("Reward per layer", pad=11, fontsize=9.5, fontweight="bold")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.12)
    with open(f"{args.out}_data.json", "w") as f:                   # everything drawn, for restyling later
        json.dump(dict(reward="EoH ROI mean exp(-d/W_T) (w = 1), real physics",
                       methods=[dict(label=r[0], group=r[7], color=r[1], marker=r[2], mean=float(r[4]),
                                     err=float(r[5]), per_layer_seed_curves=r[6].tolist()) for r in rows]), f, indent=1)
    print("saved", args.out, "(+ _data.json) |", ", ".join(f"{r[0]} {r[4]:.3f}±{r[5]:.3f}" for r in rows))


if __name__ == "__main__":
    main()
