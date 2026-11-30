# summary charts for the slides / report, read straight from the results jsons
# run: python scripts/fig_summary.py
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import RES  # noqa: E402

SURF, INK, INK2, GRID, GREY = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#8a8883"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # blue, orange, aqua, yellow (validated, see notes)
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "font.family": "DejaVu Sans"})


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def clean(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "figs", name), dpi=200, facecolor=SURF)
    plt.close(fig)
    print("saved results/figs/" + name)


def bars(ax, groups, series, values, colors, fmt="%.1f", scale=1.0):
    # grouped bars with a small gap between neighbors and the number on top
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for j, (s, c) in enumerate(zip(series, colors)):
        v = np.array(values[j]) * scale
        b = ax.bar(x - 0.4 + w * (j + 0.5), v, w * 0.9, color=c, label=s)
        for r, val in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(), fmt % val, ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)


def h1():
    r = load("h1.json")
    if r is None:
        return
    m = r["methods"]
    names = [("frame_diff", "frame difference"), ("flow_mag", "flow magnitude"), ("feat_diff", "CLIP feature diff."),
             ("mix_state_diff", "task map (ours)")]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    labels = [n for _, n in names]
    vals = [m[k]["ap"] for k, _ in names]
    # ours in blue, the generic change maps in grey
    b = ax.barh(labels, vals, color=[GREY] * (len(vals) - 1) + [C[0]], height=0.55)
    for r_, v in zip(b, vals):
        ax.text(v + 0.005, r_.get_y() + r_.get_height() / 2, "%.3f" % v, va="center", fontsize=10, color=INK2)
    ax.axvline(r["prevalence"], color=INK2, linestyle="--", linewidth=1)
    ax.set_ylim(-0.5, len(vals) - 0.1)
    ax.text(r["prevalence"] + 0.006, len(vals) - 0.5, "chance = %.3f" % r["prevalence"], fontsize=9, color=INK2, va="center")
    ax.set_xlabel("AP for cells newly coated in the next 1 s (WTC, 12 videos)")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "chart_h1_ap.png")

    conds = [("fpr_still", "nothing moves"), ("fpr_camera_moving", "camera moves"), ("fpr_tool_moving", "tool / hand moves"),
             ("fpr_bright3", "brighter (sev. 3)"), ("fpr_contrast3", "lower contrast (sev. 3)")]
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    order = [("frame_diff", "frame difference", C[1]), ("flow_mag", "flow magnitude", C[2]),
             ("feat_diff", "CLIP feature diff.", C[3]), ("mix_state_diff", "task map (ours)", C[0])]
    bars(ax, [c for _, c in conds], [n for _, n, _ in order],
         [[m[k][c] for c, _ in conds] for k, _, _ in order], [c for _, _, c in order], fmt="%.1f", scale=100)
    ax.set_ylabel("false alarms (% of cells)")
    ax.set_title("No new coating in that second: how often is a cell called 'changed'?", fontsize=11, loc="left")
    ax.set_ylim(0, 75)  # head room so the legend sits above the tallest bar
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    clean(ax)
    save(fig, "chart_h1_false_alarms.png")


def stage1():
    st = load("check_states_wtc.json")
    orc = load("teacher_oracle_wtc.json")
    if st is None or orc is None:
        return
    rows = [("states.npz", "teacher_self", "ClearCLIP (v0)"),
            ("states_clipseg.npz", "teacher_self_clipseg", "named CLIPSeg"),
            ("states_mix.npz", "teacher_self_mix", "average (teacher)"),
            ("states_student_clip.npz", "teacher_self_student_clip", "student: CLIP + linear"),
            ("states_student_dino.npz", "teacher_self_student_dino", "student: DINOv2 + linear")]
    rows = [r for r in rows if r[0] in st and r[1] in orc]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.4))
    names = [r[2] for r in rows]
    a = [st[r[0]]["ap_coated"] for r in rows]
    b = axs[0].barh(names, a, color=C[0], height=0.55)
    for r_, v in zip(b, a):
        axs[0].text(v + 0.005, r_.get_y() + r_.get_height() / 2, "%.2f" % v, va="center", fontsize=9, color=INK2)
    axs[0].axvline(st[rows[0][0]]["coated_rate"], color=INK2, linestyle="--", linewidth=1)
    axs[0].set_xlabel("coated vs. uncoated, per cell (AP)")
    axs[0].set_xlim(0, 1)
    ks = ["k1", "k2", "k3"]
    vals = [[orc[r[1]][k]["teacher_future_ap"] for r in rows] for k in ks]
    y = np.arange(len(rows))
    h = 0.26
    for j, (k, c) in enumerate(zip(ks, C[:3])):
        bb = axs[1].barh(y + (j - 1) * h, vals[j], h * 0.9, color=c, label="+%s s" % k[1])
        for r_, v in zip(bb, vals[j]):
            axs[1].text(v + 0.004, r_.get_y() + r_.get_height() / 2, "%.2f" % v, va="center", fontsize=7, color=INK2)
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([""] * len(rows))
    axs[1].invert_yaxis()
    axs[0].invert_yaxis()
    axs[1].set_xlabel("its own 'newly coated' maps vs. human (AP)")
    axs[1].set_xlim(0, 0.3)
    axs[1].legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    for ax in axs:
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    save(fig, "chart_stage1.png")


def h2():
    r = load("h2_final.json")
    if r is None:
        return
    rs = load("h2_final_student.json")
    panels = [(r["inputs_human"]["methods"], "history: human masks (oracle)"),
              (r["inputs_ours"]["methods"], "history: our teacher maps")]
    if rs is not None:
        panels.append((rs["inputs_ours"]["methods"], "history: our online student"))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.5), sharey=True)
    xs = [1, 2, 3]
    series = [("model", "ours: ConvGRU + 4 tokens", C[0]), ("front", "rule: grow the last change", C[1]),
              ("uncoated", "any uncoated cell", C[2])]
    for ax, (m, title) in zip(axs, panels):
        for k, lab, c in series:
            v = [m[k][i]["ap"] for i in range(3)]
            ax.plot(xs, v, color=c, linewidth=2, marker="o", markersize=6, label=lab)
            if k == "model" and ax is axs[0]:
                # numbers only where the lines are apart, the other panels sit on the chance line
                for x, y in zip(xs, v):
                    ax.text(x, y + 0.004, "%.3f" % y, ha="center", va="bottom", fontsize=9, color=INK2)
        ax.plot(xs, [m["zero"][i]["prevalence"] for i in range(3)], color=INK2, linestyle="--", linewidth=1, label="chance")
        ax.set_xticks(xs)
        ax.set_xticklabels(["+1 s", "+2 s", "+3 s"])
        ax.set_xlim(0.7, 3.3)
        ax.set_title(title, fontsize=11, loc="left")
        clean(ax)
    axs[0].set_ylabel("AP, newly coated cells")
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "chart_h2.png")

    # ablations, all with the human history so perception noise is out of the way
    m = r["inputs_human"]["methods"]
    # the ablations are single runs (seed 0), so compare them with seed 0 of the main model, not the 3-seed mean
    main = "seed0" if "seed0" in m else "model"
    rows = [("tok1", "1 token"), (main, "4 tokens (main)"), ("tok16", "16 tokens"), ("direct", "no bottleneck"),
            ("recon", "4 tokens, trained to rebuild only"), ("notool", "4 tokens, no tool input"),
            ("shuffle", "4 tokens, history shuffled"), ("front", "rule: grow the last change")]
    rows = [x for x in rows if x[0] in m]
    if len(rows) > 2:
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        v = [np.mean([m[k][i]["ap"] for i in range(3)]) for k, _ in rows]
        cols = [GREY if k == "front" else C[0] for k, _ in rows]
        b = ax.barh([n for _, n in rows], v, color=cols, height=0.55)
        seeds = [np.mean([m[k][i]["ap"] for i in range(3)]) for k in ("seed0", "seed1", "seed2") if k in m]
        for (k, _), r_, val in zip(rows, b, v):
            x = max([val] + seeds) if k == main and len(seeds) > 1 else val
            ax.text(x + 0.002, r_.get_y() + r_.get_height() / 2, "%.3f" % val, va="center", fontsize=10, color=INK2)
        if len(seeds) > 1:
            j = [k for k, _ in rows].index(main)
            ax.plot([min(seeds), max(seeds)], [j, j], color=INK, linewidth=2)
            ax.plot([min(seeds)] * 2, [j - 0.15, j + 0.15], color=INK, linewidth=2)
            ax.plot([max(seeds)] * 2, [j - 0.15, j + 0.15], color=INK, linewidth=2)
        chance = np.mean([m["zero"][i]["prevalence"] for i in range(3)])
        ax.axvline(chance, color=INK2, linestyle="--", linewidth=1)
        ax.invert_yaxis()
        ax.set_ylim(len(rows) - 0.5, -1.0)
        ax.text(chance + 0.002, -0.75, "chance = %.3f" % chance, fontsize=9, color=INK2, va="center")
        ax.set_xlabel("AP, mean of +1/+2/+3 s (human history, WTC; one seed each,\nblack line = range over 3 seeds of the main model)")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
        save(fig, "chart_ablation.png")


def h2_norm():
    # same three panels as h2(), now with the per-frame normalized model as ours (3-seed ensembles)
    r, rs = load("h2_final3.json"), load("h2_final3_student.json")
    if r is None or rs is None:
        return
    panels = [(r["inputs_human"]["methods"], "model", "history: human masks (oracle)"),
              (r["inputs_ours"]["methods"], "model", "history: our teacher maps"),
              (rs["inputs_ours"]["methods"], "mixmodel", "history: our online student")]
    fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.6), sharey=True)
    xs = [1, 2, 3]
    for ax, (m, raw, title) in zip(axs, panels):
        series = [("norm", "ours: 4 tokens, state normalized per frame", C[0]),
                  (raw, "4 tokens as proposed (raw state)", GREY), ("front", "rule: grow the last change", C[1])]
        for k, lab, c in series:
            v = [m[k][i]["ap"] for i in range(3)]
            ax.plot(xs, v, color=c, linewidth=2, marker="o", markersize=6, label=lab)
            if k == "norm":
                for x, y in zip(xs, v):
                    ax.text(x, y + 0.005, "%.3f" % y, ha="center", va="bottom", fontsize=9, color=INK2)
        ax.plot(xs, [m["zero"][i]["prevalence"] for i in range(3)], color=INK2, linestyle="--", linewidth=1, label="chance")
        ax.set_xticks(xs)
        ax.set_xticklabels(["+1 s", "+2 s", "+3 s"])
        ax.set_xlim(0.7, 3.3)
        ax.set_title(title, fontsize=11, loc="left")
        clean(ax)
    axs[0].set_ylabel("AP, newly coated cells")
    axs[0].set_ylim(0.0, 0.18)
    # legend under the panels so it never sits on a line
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(RES, "figs", "chart_h2_norm.png"), dpi=200, facecolor=SURF)
    plt.close(fig)
    print("saved results/figs/chart_h2_norm.png")


def per_seed(rows):
    # one number per seed: ap averaged over +1/+2/+3 s
    return [float(np.mean([r[i]["ap"] if isinstance(r[i], dict) else r[i] for i in range(3)])) for r in rows]


def ablation3():
    # every bar = 3 separately trained models (bar: their mean, black line: their range), human history on wtc
    f3, dr, gd, hu = load("h2_final3.json"), load("h2_direct.json"), load("h2_generic_direct.json"), load("history_use.json")
    if None in (f3, dr, gd, hu):
        return
    m, md = f3["inputs_human"]["methods"], dr["inputs_human"]["methods"]
    rows = [("4 tokens (proposal design)", per_seed([m["seed%d" % s] for s in range(3)]), C[0]),
            ("4 tokens, history wiped at test", per_seed(hu["main"]["ap_per_seed"]["no_history"]), C[0]),
            ("4 tokens, tokens from another window", per_seed(hu["main"]["ap_per_seed"]["other_window_state"]), C[0]),
            ("1 token", per_seed([m["tok1_%d" % s] for s in range(3)]), C[0]),
            ("16 tokens", per_seed([m["tok16_%d" % s] for s in range(3)]), C[0]),
            ("4 tokens, state normalized per frame", per_seed([m["norm_%d" % s] for s in range(3)]), C[0]),
            ("no bottleneck", per_seed([md["direct_%d" % s] for s in range(3)]), C[3]),
            ("no bottleneck, history wiped at test", per_seed(hu["direct"]["ap_per_seed"]["no_history"]), C[3]),
            ("no bottleneck, history order shuffled", per_seed([md["shuffle_direct_%d" % s] for s in range(3)]), C[3]),
            ("no bottleneck, frame difference as history", per_seed(list(gd["inputs_human"]["plain_per_seed"].values())), C[3])]
    front = float(np.mean([m["front"][i]["ap"] for i in range(3)]))
    chance = float(np.mean([m["zero"][i]["prevalence"] for i in range(3)]))
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    names = [r[0] for r in rows] + ["rule: grow the last change"]
    vals = [np.mean(r[1]) for r in rows] + [front]
    b = ax.barh(names, vals, color=[r[2] for r in rows] + [GREY], height=0.6)
    for j, (r, bar) in enumerate(zip(rows, b)):
        lo, hi = min(r[1]), max(r[1])
        ax.plot([lo, hi], [j, j], color=INK, linewidth=1.5)
        ax.text(hi + 0.003, j, "%.3f" % np.mean(r[1]), va="center", fontsize=9.5, color=INK2)
    ax.text(front + 0.003, len(rows), "%.3f" % front, va="center", fontsize=9.5, color=INK2)
    ax.axvline(chance, color=INK2, linestyle="--", linewidth=1)
    ax.invert_yaxis()
    ax.set_ylim(len(names) - 0.5, -1.1)
    ax.text(chance + 0.002, -0.8, "chance = %.3f" % chance, fontsize=9, color=INK2, va="center")
    ax.set_xlabel("AP, mean of +1/+2/+3 s (human history, WTC)\nbar = mean of 3 seeds, black line = their range")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "chart_ablation3.png")


def saturation():
    # the conv gru state early in training, with and without layer norm (2 seeds each, htc eval windows)
    r = load("gru_saturation.json")
    if r is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5), sharex=True)
    series = [("plain", "as proposed", GREY), ("ln", "+ layer norm in the GRU", C[0])]
    for key, lab, c in series:
        for s in range(2):
            v = np.array(r["%s_s%d" % (key, s)])
            axs[0].plot(v[:, 0], 100 * v[:, 1], color=c, linewidth=2, label=lab if s == 0 else None)
            axs[1].plot(v[:, 0], v[:, 2], color=c, linewidth=2)
        end = np.array(r["%s_s0" % key])[-1]
        axs[0].text(end[0] + 12, 100 * end[1], lab, color=INK2, fontsize=9, va="center")
    axs[0].set_ylabel("GRU state at \u00b11 (% of units)")
    axs[0].set_ylim(-3, 105)
    axs[1].set_ylabel("spread of the state over windows")
    axs[1].set_ylim(0, None)
    for ax, right in zip(axs, [1.32, 1.04]):
        ax.set_xlabel("training steps")
        ax.set_xlim(0, r["steps"] * right)
        ax.set_xticks([0, 200, 400, 600])
        clean(ax)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(RES, "figs", "chart_gru_saturation.png"), dpi=200, facecolor=SURF)
    plt.close(fig)
    print("saved results/figs/chart_gru_saturation.png")


def h2_fixed(fam="ln"):
    # h2 with the gru fixed (layer norm), next to the model before the fix; 3-seed ensembles on wtc
    r, rs = load("h2_%s.json" % fam), load("h2_%s_student.json" % fam)
    if r is None or rs is None:
        return
    panels = [(r["inputs_human"]["methods"], "history: human masks (oracle)"),
              (r["inputs_ours"]["methods"], "history: our teacher maps"),
              (rs["inputs_ours"]["methods"], "history: our online student")]
    fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.6), sharey=True)
    xs = [1, 2, 3]
    top = 0
    for ax, (m, title) in zip(axs, panels):
        series = [("model", "ours: 4 tokens, GRU fixed", C[0]), ("norm", "before the fix (GRU stuck)", GREY),
                  ("front", "rule: grow the last change", C[1])]
        for k, lab, c in series:
            v = [m[k][i]["ap"] for i in range(3)]
            top = max(top, max(v))
            ax.plot(xs, v, color=c, linewidth=2, marker="o", markersize=6, label=lab)
            if k == "model":
                for i, (x, y) in enumerate(zip(xs, v)):
                    # put the number under the dot if another line sits just above it
                    near = any(0 < m[o][i]["ap"] - y < 0.015 for o, _, _ in series if o != "model")
                    ax.text(x, y - 0.006 if near else y + 0.005, "%.3f" % y, ha="center",
                            va="top" if near else "bottom", fontsize=9, color=INK2)
        ax.plot(xs, [m["zero"][i]["prevalence"] for i in range(3)], color=INK2, linestyle="--", linewidth=1, label="chance")
        ax.set_xticks(xs)
        ax.set_xticklabels(["+1 s", "+2 s", "+3 s"])
        ax.set_xlim(0.7, 3.3)
        ax.set_title(title, fontsize=11, loc="left")
        clean(ax)
    axs[0].set_ylabel("AP, newly coated cells")
    axs[0].set_ylim(0.0, max(0.18, top + 0.03))
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = "chart_h2_%s.png" % fam
    fig.savefig(os.path.join(RES, "figs", out), dpi=200, facecolor=SURF)
    plt.close(fig)
    print("saved results/figs/" + out)


def ablation_fixed(fam="ln", inputs="human"):
    # left: what each model reads (test-time input changes); right: how many tokens. wtc, history from the
    # human masks or from our teacher maps. every bar = 3 separately trained models (bar: mean, line: range)
    hu = load("history_use.json" if inputs == "human" else "history_use_%s.json" % inputs)
    r = load("h2_%s.json" % fam)
    if hu is None or r is None or fam not in hu:
        return
    m = r["inputs_human" if inputs == "human" else "inputs_ours"]["methods"]
    front = float(np.mean([m["front"][i]["ap"] for i in range(3)]))
    chance = float(np.mean([m["zero"][i]["prevalence"] for i in range(3)]))
    models = [("norm", "4 tokens,\nbefore the fix"), (fam, "4 tokens,\nGRU fixed"),
              (fam + "_qpos", "4 tokens, fixed,\nposition-only queries"), (fam + "_direct", "no bottleneck,\nGRU fixed")]
    conds = [("real", "real history", C[0]), ("no_history", "history wiped", C[1]),
             ("other_window_state", "state from another window", C[2])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [2.3, 1]})
    w = 0.26
    for i, (g, lab) in enumerate(models):
        for j, (cond, clab, c) in enumerate(conds):
            v = per_seed(hu[g]["ap_per_seed"][cond])
            x = i + (j - 1) * w
            a1.bar(x, np.mean(v), w * 0.92, color=c, label=clab if i == 0 else None)
            a1.plot([x, x], [min(v), max(v)], color=INK, linewidth=1.3)
            a1.text(x, max(v) + 0.003, "%.3f" % np.mean(v), ha="center", va="bottom", fontsize=8, color=INK2)
    a1.set_xticks(range(len(models)))
    a1.set_xticklabels([l for _, l in models], fontsize=9.5)
    a1.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    # token count, position-only queries so everything has to go through the tokens
    sweep = [(fam + "_qpos_tok1", "1"), (fam + "_qpos", "4"), (fam + "_qpos_tok16", "16"), (fam + "_direct", "no\nbottleneck")]
    sweep = [(g, l) for g, l in sweep if g in hu]
    for i, (g, lab) in enumerate(sweep):
        v = per_seed(hu[g]["ap_per_seed"]["real"])
        a2.bar(i, np.mean(v), 0.6, color=C[0] if "direct" not in g else C[3])
        a2.plot([i, i], [min(v), max(v)], color=INK, linewidth=1.3)
        a2.text(i, max(v) + 0.003, "%.3f" % np.mean(v), ha="center", va="bottom", fontsize=8, color=INK2)
    a2.set_xticks(range(len(sweep)))
    a2.set_xticklabels([l for _, l in sweep], fontsize=9.5)
    a2.set_xlabel("tokens (GRU fixed, position-only queries)", fontsize=9.5)
    for ax in (a1, a2):
        ax.axhline(front, color=GREY, linewidth=1.2)
        ax.axhline(chance, color=INK2, linestyle="--", linewidth=1)
        clean(ax)
    a1.set_ylabel("AP, mean of +1/+2/+3 s")
    top = max(a1.get_ylim()[1], a2.get_ylim()[1]) * 1.12
    for ax in (a1, a2):
        ax.set_ylim(0, top)
    a2.text(len(sweep) - 0.5, front, " rule", va="bottom", ha="right", fontsize=8.5, color=INK2)
    a2.text(len(sweep) - 0.5, chance, " chance", va="bottom", ha="right", fontsize=8.5, color=INK2)
    out = "chart_ablation_%s_%s.png" % (fam, "human" if inputs == "human" else "teacher")
    save(fig, out)


if __name__ == "__main__":
    os.makedirs(os.path.join(RES, "figs"), exist_ok=True)
    h1()
    stage1()
    h2()
    h2_norm()
    ablation3()
    saturation()
    for fam in ["ln", "lnraw"]:
        h2_fixed(fam)
        ablation_fixed(fam)
        ablation_fixed(fam, "teacher_mix")
