"""Figs. 2-10 of the manuscript as vector PDFs, drawn from the entries of figs/paper_numbers.py.

    python figs/make_figures.py               # all figures -> figs/out/, copied to paper/figures/ where paper/ exists
    python figs/make_figures.py fig3 fig5     # some of them
    python figs/make_figures.py --out DIR     # write to DIR only

Every plotted value and every printed number is an entry of paper_numbers.build(), computed from results/ at the time of
the call. The canvas is exactly 3.5 in (one column) or 7.16 in (two columns) wide: include the PDFs at the width of the
column or of the text, which is scale 1 within 0.4%. Text is 8 pt or larger, fonts are embedded as TrueType (Type 42).
Encoding, the same in all figures: SDC = amber circles, human-driven vehicle = navy squares; contrasts between the two
= dark ink; confirmation = filled markers and bands, validation = open markers and dashed lines; development = grey.
Rows and panels whose post hoc results (deviations D3, D4, V1 and V2) do not exist yet say "pending".
Colours and rcParams follow plot_style.py of the ADAS-TO project (copied, not imported).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paper_numbers as pn
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

OUT = pn.ROOT / "figs" / "out"
PAPER = pn.ROOT / "paper" / "figures"
ONE, TWO = 3.5, 7.16                    # in, IEEE column widths
PT, SMALL = 8.5, 8.0                    # pt, text; the smallest text of any figure

SDC, SDC_LINE, HUMAN = "#E8A33D", "#B87E24", "#1F3A5F"      # amber, its darker step for lines and outlines, navy
SDC_STEPS = ("#B87E24", "#E8A33D", "#F6DDB3")               # mined pair, one mined, neither
HUMAN_STEPS = ("#1F3A5F", "#7C93B5", "#CBD6E5")
INK, MUTED, NEUTRAL, GRID, SHADE = "#26282B", "#5A5F67", "#8A8F98", "#DFE2E6", "#ECEEF1"
FILL = {"sdc": SDC, "hdv": HUMAN}
LINE = {"sdc": SDC_LINE, "hdv": HUMAN}
MARK = {"sdc": "o", "hdv": "s"}
NAME = {"sdc": "SDC", "hdv": "human-driven"}
SAMPLE = {"conf": "confirmation", "val": "validation", "dev": "development"}
SHORT = {"conf": "conf.", "val": "valid.", "dev": "dev."}
MINUS, NBSP = "\u2212", "\u00a0"
DASH = (0, (4, 2.5))                    # lines of the validation split
MIN_DRAWN = 30                          # events in a group below which a curve of the validation split is named, not drawn


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": PT, "axes.titlesize": PT, "axes.labelsize": PT, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.labelpad": 3.0, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4, "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None, "axes.unicode_minus": True})


# -------------------------------------------------------------------------------------------------- numbers and text
class Values:
    """The values of paper_numbers.build(); has() for the post hoc keys that may not exist yet."""

    def __init__(self, n: pn.Numbers):
        self.n = n

    def __call__(self, key: str):
        return self.n.entries[key]["value"]

    def has(self, key: str) -> bool:
        return key in self.n.entries

    def series(self, key: str, points: list[str], tail: str = "") -> np.ndarray:
        return np.array([self(f"{key}.{p}{tail}") for p in points], dtype=float)

    def plain(self, key: str) -> str:
        """The LaTeX text of an entry as plain text for a figure."""
        t = self.n.entries[key]["text"].replace("\\ensuremath", "").replace("{", "").replace("}", "")
        return t.replace("-", MINUS).replace("\\,", NBSP).replace("~", NBSP).replace("\\%", "%")


def canvas(width: float, height: float) -> Figure:
    return plt.figure(figsize=(width, height))


def axes(fig: Figure, x: float, y: float, w: float, h: float, **kw) -> Axes:
    """Axes placed in inches from the lower left corner."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes((x / fw, y / fh, w / fw, h / fh), **kw)


def title(ax: Axes, letter: str, text: str, dx: float = 0.0, dy: float = 4.0) -> None:
    """Panel letter and title above the axes, left-aligned dx points from its left edge."""
    ax.annotate(rf"({letter}) {text}", (0, 1), (dx, dy), xycoords="axes fraction", textcoords="offset points",
                ha="left", va="bottom", fontsize=PT)


def hgrid(ax: Axes) -> None:
    ax.grid(axis="y", color=GRID, lw=0.5)


def pending(ax: Axes, what: str) -> None:
    """A panel whose result does not exist yet."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(NEUTRAL)
        sp.set_linestyle((0, (4, 3)))
    ax.set_facecolor(SHADE)
    ax.text(0.5, 0.5, f"PENDING\n{what}", transform=ax.transAxes, ha="center", va="center", fontsize=SMALL, color=INK,
            linespacing=1.4)


def point(ax: Axes, x, y, group: str | None, sample: str, size: float = 5.2, **kw) -> None:
    """Markers without a line. group None = a contrast (ink); the validation split is open, the rest filled."""
    fill = INK if group is None else FILL[group]
    edge = INK if group is None else LINE[group]
    ax.plot(x, y, ls="none", marker="o" if group is None else MARK[group], ms=size - (0.4 if group == "hdv" else 0),
            mfc="white" if sample == "val" else fill, mec=edge, mew=1.0, zorder=5, **kw)


def whisker(ax: Axes, y: float, ci, sample: str, color: str = INK, horizontal: bool = True) -> None:
    lw = 1.3 if sample == "conf" else 1.0
    (ax.hlines if horizontal else ax.vlines)(y, ci[0], ci[1], color=color, lw=lw, zorder=4)


def sample_handles(group: str | None = None) -> list[Line2D]:
    mark, fill, edge = ("o", INK, INK) if group is None else (MARK[group], FILL[group], LINE[group])
    return [Line2D([], [], ls="none", marker=mark, ms=5, mfc=f, mec=edge, mew=1.0, label=SAMPLE[s]) for f, s in ((fill, "conf"), ("white", "val"))]


def group_handles() -> list[Line2D]:
    return [Line2D([], [], ls="none", marker=MARK[g], ms=5, mfc=FILL[g], mec=LINE[g], mew=1.0, label=NAME[g]) for g in ("sdc", "hdv")]


# ----------------------------------------------------------------------------------------------------------- figures
def fig2_flow(v: Values) -> Figure:
    """Sample flow: the two sources, the three samples, the freezes, and the units behind H1-H5."""
    w, h = ONE, 4.17
    fig = canvas(w, h)
    ax = axes(fig, 0, 0, w, h, xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    cols = {"dev": (0.02, 1.08), "conf": (1.20, 1.08), "val": (2.38, 1.10)}
    look = {"dev": (SHADE, NEUTRAL, INK), "conf": (INK, INK, "white"), "val": ("white", INK, INK), None: ("white", NEUTRAL, INK)}

    def box(x: float, y: float, bw: float, bh: float, lines: list[str], kind: str | None = None, bold: int = 0) -> None:
        face, edge, text = look[kind]
        ax.add_patch(FancyBboxPatch((x + 0.03, y + 0.03), bw - 0.06, bh - 0.06, boxstyle="round,pad=0.03,rounding_size=0.04",
                                    fc=face, ec=edge, lw=0.8))
        step = 0.142
        top = y + bh / 2 + step * (len(lines) - 1) / 2
        for i, line in enumerate(lines):
            ax.text(x + bw / 2, top - i * step, line, ha="center", va="center", fontsize=SMALL, color=text,
                    fontweight="bold" if i < bold else "normal")

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>,head_width=0.16,head_length=0.32", "color": INK,
                                                         "lw": 0.8, "shrinkA": 0, "shrinkB": 0})

    mid = {k: x + bw / 2 for k, (x, bw) in cols.items()}
    top = h - 0.60
    box(0.02, top, 2.26, 0.56, ["WOMD training", f"{v.plain('data.segments')} segments of 20 s"], bold=1)
    box(2.38, top, 1.10, 0.56, ["WOMD validation", f"{v.plain('stitch.windows')} windows", "of 9.1 s"], bold=1)
    tall = 0.70
    y_sample = top - 0.62 - tall
    y_mid = top - 0.31
    for k, share in (("dev", "15%\nof shards"), ("conf", "85%\nof shards")):
        arrow(mid[k], top, mid[k], y_sample + tall)
        ax.text(mid[k] + 0.06, y_mid, share, ha="left", va="center", fontsize=SMALL, linespacing=1.15)
    arrow(mid["val"], top, mid["val"], y_sample + tall)
    merged = f"{v.plain('stitch.groups')} groups,\n{v.plain('stitch.rescues')} pairs merged,\n{v.plain('stitch.dropped')} left out"
    ax.text(mid["val"], y_mid, merged, ha="center", va="center", fontsize=SMALL, linespacing=1.15,
            bbox={"fc": "white", "ec": "none", "pad": 0.6})
    for k, name, unit in (("dev", "Development", ["segments"]), ("conf", "Confirmation", ["segments"]), ("val", "Validation", ["stitched", "segments"])):
        x, bw = cols[k]
        box(x, y_sample, bw, tall, [name, f"{v.plain(f'seg.{k}.n')} {unit[0]}", *unit[1:], f"{v.plain(f'seg.{k}.drives')} drives"], k, bold=1)
    y_rule = y_sample - 0.72
    for k, lines in (("dev", ["exploration,", "choice of", "estimators"]), ("conf", ["H1 to H5 tested", "once, after tag", "prereg-v1"]),
                     ("val", ["replication run", "once, after tag", "prereg-v1-validation"])):
        x, bw = cols[k]
        arrow(mid[k], y_sample, mid[k], y_rule + 0.54)
        box(x, y_rule, bw, 0.54, lines)
    for a, b in (("dev", "conf"), ("conf", "val")):
        arrow(cols[a][0] + cols[a][1], y_rule + 0.27, cols[b][0], y_rule + 0.27)
    y_units = 0.05
    unit_h = y_rule - 0.18 - y_units
    for k, (x, bw) in cols.items():
        arrow(mid[k], y_rule, mid[k], y_units + unit_h)
        rows = [(hyp, f"{v.plain(f'{hyp}.{k}.nsdc')} / {v.plain(f'{hyp}.{k}.nhdv')}") for hyp in pn.HYPOTHESES]
        box(x, y_units, bw, unit_h, [])
        step = (unit_h - 0.10) / (len(rows) + 1)
        ax.text(x + bw / 2, y_units + unit_h - 0.05 - step / 2, "SDC / human", ha="center", va="center", fontsize=SMALL, color=MUTED)
        for i, (name, text) in enumerate(rows, start=1):
            yy = y_units + unit_h - 0.05 - step * (i + 0.5)
            ax.text(x + 0.07, yy, name, ha="left", va="center", fontsize=SMALL)
            ax.text(x + bw - 0.07, yy, text, ha="right", va="center", fontsize=SMALL)
    return fig


FOREST = (
    ("Pre-registered (H1)", None),
    ("neither vehicle mined, cutter within 60 m of the SDC", "H1.{s}"),
    ("Overlapping segments of one drive", None),
    ("intervals clustered by drive", "H1.{s}.drive"),
    ("independent segments only", "H1.{s}.indep"),
    ("Other samples", None),
    ("at most one vehicle mined, within mining role", "H1.{s}.atmostone"),
    ("at most one vehicle mined, roles pooled", "H1.{s}.pooled"),
    ("exactly one vehicle mined", "H1.{s}.onemined"),
    ("cutter within 30 m of the SDC", "H1.{s}.within30"),
    ("all mining statuses pooled", "H1.{s}.withpairs"),
    ("H1 with further strata", None),
    ("+ distance from the SDC", "H1.{s}.dist"),
    ("+ room ahead in the target lane", "H1.{s}.room"),
    ("+ cutter's headway to its own leader", "H1.{s}.ownthw"),
    ("+ distance and room ahead", "H1.{s}.distroom"),
    ("+ all three", "H1.{s}.allthree"),
    ("Covariate-adjusted logistic model, neither mined", None),
    ("cutter within 60 m of the SDC", "logit.{s}.near60"),
    ("within 60 m, gaps behind the SDC left out", "logit.{s}.near60nolead"),
    ("cutter within 30 m of the SDC", "logit.{s}.near30"),
    ("any distance", "logit.{s}.neither"),
)


def fig3_h1_forest(v: Values) -> Figure:
    """H1 and its variants, confirmation and validation: odds ratios with 95% intervals."""
    step, head = 0.166, 0.24
    heights = [head if key is None else step for _, key in FOREST]
    top, bottom = 0.36, 0.44
    h = top + sum(heights) + 0.04 + bottom
    fig = canvas(TWO, h)
    plot_h = h - top - bottom
    x0, w = 2.80, 2.18
    ax = axes(fig, x0, bottom, w, plot_h, ylim=(plot_h, 0))
    ax.set_xscale("log")
    ends = [e for _, key in FOREST if key for s in ("conf", "val") if v.has(f"{key.format(s=s)}.ci") for e in v(f"{key.format(s=s)}.ci")]
    ax.set_xlim(min(0.72, 0.96 * min(ends)), max(3.0, 1.04 * max(ends)))
    ticks = (0.8, 1, 1.25, 1.5, 2, 2.5)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    lo, hi = v("H1.bounds")
    ax.axvspan(lo, hi, color=SHADE, lw=0, zorder=0)
    ax.axvline(1, color=INK, lw=0.7, zorder=1)
    ax.axvline(v("H1.conf.or"), color=NEUTRAL, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel("odds ratio of a lane-change onset, SDC vs. human follower (log scale)")
    ax.xaxis.set_label_coords(0.5, -0.27 / plot_h)

    def at(x: float) -> float:              # inches on the canvas -> axes fraction
        return (x - x0) / w

    columns = {"conf": 5.60, "val": 6.60}
    for s, x in columns.items():
        ax.text(at(x), 1 + 0.05 / plot_h, SAMPLE[s].capitalize(), transform=ax.transAxes, ha="center", va="bottom", fontsize=PT, fontweight="bold")
    ax.text((lo * hi) ** 0.5, -0.04, "equivalence\nbounds", ha="center", va="bottom", fontsize=SMALL, color=MUTED, linespacing=1.0)
    y = 0.0
    for (label, key), dy in zip(FOREST, heights, strict=True):
        yc = y + dy - step / 2
        y += dy
        if key is None:
            ax.text(at(0.04), yc, label, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=PT, fontweight="bold")
            continue
        first = key == "H1.{s}"
        ax.text(at(0.14), yc, label, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=SMALL)
        for s, off in (("conf", -0.032), ("val", 0.032)):
            k = key.format(s=s)
            ready = v.has(f"{k}.or")
            text = f"{v.plain(f'{k}.or')}{NBSP}{NBSP}{v.plain(f'{k}.ci')}" if ready else "pending"
            ax.text(at(columns[s]), yc, text, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=SMALL,
                    color=INK if ready else MUTED, fontweight="bold" if first and s == "conf" else "normal")
            if ready:
                whisker(ax, yc + off, v(f"{k}.ci"), s)
                point(ax, v(f"{k}.or"), yc + off, None, s, 5.6 if first else 4.4)
    fig.legend(handles=sample_handles(), loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.9,
               borderaxespad=0.2)
    return fig


def fig4_gap_bands(v: Values) -> Figure:
    """Onset rate and odds ratio by lag-gap band, neither vehicle mined, cutter within 60 m of the SDC."""
    fig = canvas(ONE, 3.62)
    bands, x = list(pn.BANDS.values()), np.arange(5)
    a = axes(fig, 0.46, 2.06, 2.98, 1.30, xlim=(-0.5, 4.5), ylim=(0, 7))
    b = axes(fig, 0.46, 0.60, 2.98, 1.20, xlim=(-0.5, 4.5), ylim=(0.42, 4.6))
    for g, dx in (("hdv", 0.07), ("sdc", -0.07)):
        for s in ("conf", "val"):
            rate = v.series(f"gap.{s}.neither", bands, f".rate{g}")
            xx = x + dx + (0.0 if s == "conf" else 0.05 * np.sign(dx))
            a.plot(xx, rate, color=LINE[g], lw=1.3 if s == "conf" else 0.9, ls="-" if s == "conf" else DASH, zorder=3)
            point(a, xx, rate, g, s)
    a.set_ylabel("onsets per 1000 s")
    a.set_xticks(x, [])
    hgrid(a)
    a.legend(handles=group_handles(), loc="lower right", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
    title(a, "a", "Onset rate by follower", dx=-30)
    b.set_yscale("log")
    b.minorticks_off()
    ticks = (0.5, 1, 2, 4)
    b.set_yticks(ticks, [f"{t:g}" for t in ticks])
    b.axhline(1, color=INK, lw=0.7, zorder=1)
    b.axhline(v("H1.conf.or"), color=NEUTRAL, lw=0.8, ls=(0, (4, 3)), zorder=1)
    for s, dx in (("conf", -0.11), ("val", 0.11)):
        for i, band in enumerate(bands):
            whisker(b, i + dx, v(f"gap.{s}.neither.{band}.ci"), s, horizontal=False)
            point(b, i + dx, v(f"gap.{s}.neither.{band}.or"), None, s)
    names = ("0\u20135", "5\u201310", "10\u201320", "20\u201340", "> 40")
    n_sdc = [f"{v.plain(f'gap.conf.neither.{k}.nsdc')} / {v.plain(f'gap.val.neither.{k}.nsdc')}" for k in bands]
    b.set_xticks(x, [f"{m}\n{t}" for m, t in zip(names, n_sdc, strict=True)], linespacing=1.35)
    b.set_xlabel("lag gap offered (m); below: SDC cut-ins in the estimate")
    b.set_ylabel("odds ratio")
    hgrid(b)
    b.legend(handles=sample_handles(), loc="upper right", ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.0,
             bbox_to_anchor=(1.0, 1.06))
    title(b, "b", "Odds ratio within segment, gap band, and speed band", dx=-30, dy=6)
    return fig


PANELS = (("H2", "SDC as follower", "acceleration change", "m/s\u00b2", (-0.36, 0.20)),
          ("H3", "SDC as follower", "lowest acceleration", "m/s\u00b2", (-0.36, 0.20)),
          ("H4", "SDC as follower", "headway opened in 3 s", "s", (-0.16, 0.40)),
          ("H5", "SDC as cutter", "acceleration change", "m/s\u00b2", (-0.16, 0.40)))


def fig5_responses(v: Values) -> Figure:
    """H2-H5 with the two variants for overlapping segments, confirmation and validation."""
    h = 1.86
    fig = canvas(TWO, h)
    rows = (("pre-registered", ""), ("clustered by drive", ".drive"), ("independent segments", ".indep"))
    x0, gap, w = 1.24, 0.13, (TWO - 1.24 - 0.06 - 3 * 0.13) / 4
    for i, (hyp, role, what, unit, xlim) in enumerate(PANELS):
        ax = axes(fig, x0 + i * (w + gap), 0.40, w, 1.06, xlim=xlim, ylim=(2.55, -0.55))
        lo, hi = v(f"{hyp}.bounds")
        ax.axvspan(lo, hi, color=SHADE, lw=0, zorder=0)
        ax.axvline(0, color=INK, lw=0.7, zorder=1)
        for j, (_, tail) in enumerate(rows):
            for s, off in (("conf", -0.15), ("val", 0.17)):
                whisker(ax, j + off, v(f"{hyp}.{s}{tail}.ci"), s)
                point(ax, v(f"{hyp}.{s}{tail}.b"), j + off, None, s, 5.4 if j == 0 else 4.4)
        ax.set_yticks(range(3), [r[0] for r in rows] if i == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ticks = (-0.2, 0, 0.2) if xlim[0] < -0.3 else (0, 0.2, 0.4)
        ax.set_xticks(ticks, [f"{t:g}".replace("-", MINUS) for t in ticks])
        ax.set_xticks([k / 10 for k in range(-3, 5) if xlim[0] <= k / 10 <= xlim[1]], minor=True)
        ax.set_xlabel(f"SDC {MINUS} human ({unit})")
        toward = xlim[0] if hyp in ("H2", "H3") else xlim[1]
        ax.annotate("", (toward, -0.52), (toward * 0.45, -0.52), annotation_clip=False,
                    arrowprops={"arrowstyle": "-|>,head_width=0.14,head_length=0.28", "color": MUTED, "lw": 0.8, "shrinkA": 0, "shrinkB": 0})
        ax.annotate(hyp, (0, 1), (0, 14), xycoords="axes fraction", textcoords="offset points", ha="left", va="bottom", fontweight="bold")
        ax.annotate(role, (0, 1), (17, 14), xycoords="axes fraction", textcoords="offset points", ha="left", va="bottom")
        ax.annotate(what, (0, 1), (0, 3.5), xycoords="axes fraction", textcoords="offset points", ha="left", va="bottom")
    fig.legend(handles=sample_handles(), loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, handletextpad=0.1, labelspacing=0.2,
               borderaxespad=0.2)
    return fig


def times(sample: str, v: Values, curve: str) -> tuple[np.ndarray, list[str]]:
    """The time grid of a curve and its keys."""
    grid = pn.CURVES[curve][1]
    t = v.n.block(sample, "post_headway", "post_hoc_curves")[grid].value
    return np.array(t, dtype=float), [pn.time_key(x) for x in t]


def band(ax: Axes, t: np.ndarray, mean: np.ndarray, ci: np.ndarray, color: str, line: str, sample: str) -> None:
    """A curve with its 95% band: filled for the confirmation part, outlined and dashed for the validation split."""
    if sample == "val":
        ax.plot(t, ci[:, 0], color=line, lw=0.6, ls=(0, (1.2, 1.6)), zorder=2)
        ax.plot(t, ci[:, 1], color=line, lw=0.6, ls=(0, (1.2, 1.6)), zorder=2)
        ax.plot(t, mean, color=line, lw=1.1, ls=DASH, zorder=3)
    else:
        ax.fill_between(t, ci[:, 0], ci[:, 1], color=color, alpha=0.28, lw=0, zorder=2)
        ax.plot(t, mean, color=line, lw=1.6, zorder=3)


def curve(v: Values, sample: str, name: str, part: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, keys = times(sample, v, name)
    return t, v.series(f"curve.{sample}.{name}.{part}", keys), v.series(f"curve.{sample}.{name}.{part}", keys, ".ci")


def above(ax: Axes, handles: list[Line2D], x: float = 0.0, ncol: int = 2) -> None:
    """A legend on its own line between a panel's title and its axes, where it cannot cover data."""
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(x, 1.0), ncol=ncol, handlelength=1.5, handletextpad=0.5,
              columnspacing=1.2, borderaxespad=0.15)


def line_handle(sample: str, color: str, label: str) -> Line2D:
    return Line2D([], [], color=color, lw=1.6 if sample == "conf" else 1.1, ls="-" if sample == "conf" else DASH, label=label)


def fig6_event_time(v: Values, main: str = "conf", second: str = "val") -> Figure:
    """The follower's acceleration around the crossing: group means (main sample) and their difference (both samples)."""
    fig = canvas(TWO, 3.36)
    panels = (("b4acc", "Followers of a human cutter: SDC or human"), ("b2acc", "Human followers: cutter SDC or human"))
    w, gap, x0 = 3.02, 0.52, 0.55
    pairs = []
    for i, (name, text) in enumerate(panels):
        x = x0 + i * (w + gap)
        a, b = axes(fig, x, 1.62, w, 1.32), axes(fig, x, 0.42, w, 0.94)
        title(a, "ab"[i], text, dx=-34, dy=17)
        if not v.has(f"curve.{main}.{name}.peak.t"):
            pending(a, f"event-time curves\nresults/{pn.FILES[main]['post_headway']}")
            pending(b, f"difference SDC {MINUS} human")
            continue
        pairs.append((a, b))
        for g in ("hdv", "sdc"):
            t, mean, ci = curve(v, main, name, g)
            band(a, t, mean, ci, FILL[g], LINE[g], "conf")
        who = {"b4acc": NAME, "b2acc": {"sdc": "behind the SDC", "hdv": "behind a human"}}[name]      # in (b) the group is the cutter
        above(a, [line_handle("conf", LINE[g], f"{who[g]} ({v.plain(f'curve.{main}.{name}.n{g}')})") for g in ("sdc", "hdv")])
        handles = []
        for s, look in ((main, "conf"), (second, "val")):
            if not v.has(f"curve.{s}.{name}.nsdc"):
                continue
            events = f"({v.plain(f'curve.{s}.{name}.nsdc')} / {v.plain(f'curve.{s}.{name}.nhdv')})"
            if look == "val" and v(f"curve.{s}.{name}.nsdc") < MIN_DRAWN:
                b.annotate(f"{SHORT[s]} {events} not drawn", (1, 1), (0, 3), xycoords="axes fraction", textcoords="offset points", ha="right",
                           va="bottom", fontsize=SMALL)
                continue
            t, mean, ci = curve(v, s, name, "diff")
            band(b, t, mean, ci, NEUTRAL, INK, look)
            handles.append(line_handle(look, INK, f"{SAMPLE[s]} {events}"))
        above(b, handles)
        for ax in (a, b):
            ax.axvline(0, color=INK, lw=0.7, zorder=1)
            ax.axhline(0, color=INK if ax is b else NEUTRAL, lw=0.7, zorder=1)
            ax.set_xlim(t[0], t[-1])
            hgrid(ax)
        a.tick_params(labelbottom=False)
        b.set_xlabel("time after the crossing (s)")
        if i == 0:
            a.set_ylabel("acceleration (m/s\u00b2)")
            b.set_ylabel(f"SDC {MINUS} human (m/s\u00b2)")
    for row in zip(*pairs, strict=True):          # one scale per row, so that the two panels compare
        low, high = min(ax.get_ylim()[0] for ax in row), max(ax.get_ylim()[1] for ax in row)
        for ax in row:
            ax.set_ylim(low, high)
    return fig


def fig7_headway(v: Values, main: str = "conf", second: str = "val") -> Figure:
    """The follower's headway to the cutter after the crossing, and the share of the lost headway it regained."""
    fig = canvas(ONE, 3.74)
    a = axes(fig, 0.46, 2.12, 2.92, 1.22)
    title(a, "a", "Headway to the cutter, same events throughout", dx=-30, dy=17)
    if v.has(f"curve.{main}.b4thw.peak.t"):
        for g in ("hdv", "sdc"):
            t, mean, ci = curve(v, main, "b4thw", g)
            band(a, t, mean, ci, FILL[g], LINE[g], "conf")
            if v.has(f"curve.{second}.b4thw.peak.t"):
                t, mean, _ = curve(v, second, "b4thw", g)
                a.plot(t, mean, color=LINE[g], lw=1.1, ls=DASH, zorder=3)
        a.set_xlim(t[0], t[-1])
        a.set_xlabel("time after the crossing (s)")
        a.set_ylabel("time headway (s)")
        hgrid(a)
        above(a, [line_handle("conf", LINE[g], f"{NAME[g]} ({v.plain(f'curve.{main}.b4thw.n{g}')} events)") for g in ("sdc", "hdv")])
    else:
        pending(a, f"headway curve\nresults/{pn.FILES[main]['post_headway']}")
    b = axes(fig, 0.98, 0.40, 1.62, 1.06, xlim=(0, 0.6))
    title(b, "b", "Share of the lost headway regained", dx=-67, dy=12)
    y, ticks = 0.0, []
    for horizon in ("3", "5"):
        for s in ("conf", "val"):
            key = f"regain{horizon}.{s}.neither"
            b.hlines(y, v(f"{key}.hdv"), v(f"{key}.sdc"), color=NEUTRAL, lw=1.0, zorder=2)
            for g in ("hdv", "sdc"):
                point(b, v(f"{key}.{g}"), y, g, s)
                if not ticks:
                    b.annotate(NAME[g].split("-")[0], (v(f"{key}.{g}"), y), (0, 6), textcoords="offset points", ha="center", va="bottom",
                               fontsize=SMALL, bbox={"fc": "white", "ec": "none", "pad": 0.4})       # no grid line through the word
            b.text(1.24, y, f"{v.plain(f'{key}.diff')}  {v.plain(f'{key}.ci')}", transform=b.get_yaxis_transform(), ha="center", va="center", fontsize=SMALL)
            ticks.append((y, f"{horizon} s, {SHORT[s]}"))
            y += 0.9 if s == "conf" else 1.2
    b.set_ylim(y - 0.65, -0.55)
    b.annotate("difference (points)", (1.24, 1), (0, 1), xycoords="axes fraction", textcoords="offset points", ha="center", va="bottom", fontsize=SMALL, color=MUTED)
    b.set_yticks([q[0] for q in ticks], [q[1] for q in ticks])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    marks = (0, 0.2, 0.4, 0.6)
    b.set_xticks(marks, [f"{100 * m:.0f}%" for m in marks])
    b.grid(axis="x", color=GRID, lw=0.5)
    b.set_xlabel("mean share regained")
    return fig


def fig8_selection(v: Values) -> Figure:
    """Sensing and selection: detection by distance, mining shares of the cut-ins, odds ratio under the restrictions."""
    fig = canvas(TWO, 2.22)
    a = axes(fig, 0.42, 0.42, 1.66, 1.42, xlim=(-0.4, 2.4), ylim=(0, 6.3))
    x, bands = np.arange(3), list(pn.DISTANCES.values())
    for s in ("conf", "val"):
        rate = v.series(f"det.{s}", bands, ".rate")
        dx = -0.05 if s == "conf" else 0.05
        a.plot(x + dx, rate, color=HUMAN, lw=1.3 if s == "conf" else 0.9, ls="-" if s == "conf" else DASH, zorder=3)
        point(a, x + dx, rate, "hdv", s)
    a.set_xticks(x, ("0\u201330", "30\u201360", "60\u2013100"))
    a.set_xlabel("cutter's distance from the SDC (m)")
    a.set_ylabel("onsets per 1000 s", labelpad=2)
    hgrid(a)
    title(a, "a", "Onset rate, human followers", dx=-27, dy=12)
    a.legend(handles=sample_handles("hdv"), loc="upper right", handletextpad=0.1, borderaxespad=0.0, labelspacing=0.25)

    b = axes(fig, 2.98, 0.42, 1.80, 1.42, xlim=(0, 1), ylim=(3.12, -0.34))
    title(b, "b", "Cut-ins by number of mined vehicles", dx=-54, dy=12)
    y, ticks = 0.0, []
    for s in ("conf", "val"):
        for g, steps in (("sdc", SDC_STEPS), ("hdv", HUMAN_STEPS)):
            left = 0.0
            for m, color in zip(("pair", "one", "neither"), steps, strict=True):
                share = v(f"mine.{s}.cutins.{g}.{m}")
                b.barh(y, share, left=left, height=0.62, color=color, edgecolor="white", lw=1.2, zorder=3)
                b.text(left + share / 2, y, v.plain(f"mine.{s}.cutins.{g}.{m}"), ha="center", va="center_baseline", fontsize=SMALL,
                       color="white" if color == HUMAN else INK, zorder=4)
                if not ticks:
                    b.annotate({"pair": "both", "one": "one", "neither": "neither"}[m], (left + share / 2, 1), (0, 1), xycoords=("data", "axes fraction"),
                               textcoords="offset points", ha="center", va="bottom", fontsize=SMALL, color=MUTED)
                left += share
            ticks.append((y, f"{'SDC' if g == 'sdc' else 'human'}, {SHORT[s]}"))
            y += 0.80
        y += 0.28
    b.set_yticks([q[0] for q in ticks], [q[1] for q in ticks])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xticks((0, 0.5, 1), ("0%", "50%", "100%"))
    b.set_xlabel("share of cut-ins")

    c = axes(fig, 5.72, 0.42, 1.38, 1.42, ylim=(3.5, -0.5))
    title(c, "c", "Odds ratio by restriction", dx=-55, dy=12)
    c.set_xscale("log")
    c.set_xlim(0.94, 2.75)
    c.minorticks_off()
    c.set_xticks((1, 1.5, 2, 2.5), ("1", "1.5", "2", "2.5"))
    c.axvline(1, color=INK, lw=0.7, zorder=1)
    for j, k in enumerate(("all", "near", "neither", "both")):
        for s, off in (("conf", -0.14), ("val", 0.16)):
            whisker(c, j + off, v(f"ladder.{s}.{k}.ci"), s)
            point(c, v(f"ladder.{s}.{k}.or"), j + off, None, s, 4.8)
    c.set_yticks(range(4), ("no restriction", "within 60 m", "neither mined", "both limits (H1)"))
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.set_xlabel("odds ratio (log scale)")
    return fig


ALIKE = (
    ("From H1 to followers recorded alike", None),
    ("H1: every human follower", "step.{s}.{r}.registered.every"),
    ("cutter expected to stay within 60 m", "step.{s}.{r}.near.every"),
    ("followers driving with the SDC", "step.{s}.{r}.near.along"),
    ("followers beside the SDC, in another lane", "step.{s}.{r}.near.beside"),
    ("lost records made up for", "like.{s}.{r}.beside.mh"),
    ("compared at the same instant", "like.{s}.{r}.beside"),
    ("The main comparison, varied", None),
    ("with the covariates of the hazard model", "like.{s}.{r}.beside.adj"),
    ("within 10 m along the road, not 15 m", "like.{s}.{r}.beside10"),
    ("within 20 m", "like.{s}.{r}.beside20"),
    ("within 30 m", "like.{s}.{r}.beside30"),
    ("no cutters from the SDC's lane", "like.{s}.{r}.notlane"),
    ("twice as many records lost", "like.{s}.{r}.beside.twice"),
    ("attempts, completed or not", "like.{s}.{r}.beside.try"),
    ("Other followers, at the same instant", None),
    ("the same cutter, SDC on one side", "like.{s}.{r}.cutter"),
    ("all that drive with the SDC", "like.{s}.{r}.along"),
    ("all", "like.{s}.{r}.every"),
    ("Control without the SDC as follower", None),
    ("its lane against others, 15\u201340 m ahead", "like.{s}.{r}.lane"),
)
MAIN = ("out", "like.{s}.{r}.beside")      # the main comparison
FOLLOWER = {"sdc": ("SDC", SDC_LINE, "-", "o"), "beside": ("human, beside the SDC", HUMAN, "-", "s"), "along": ("human, elsewhere on its road", "#7C93B5", "-", "^"),
            "other": ("human, on another road", NEUTRAL, (0, (4, 2.5)), "v")}
PLACES = (("back45", "> 45"), ("back30", "30\u201345"), ("back15", "15\u201330"), (None, "beside"), ("front15", "15\u201330"), ("front30", "30\u201345"),
          ("front45", "> 45"))
FEWEST = 10                                # cut-ins (attempts) at a place that is shown


def fig9_alike(v: Values, main: str = "conf", second: str = "val") -> Figure:
    """The SDC against human followers recorded alike (deviation D4): odds ratios on all rows and outside junctions, the main ones."""
    step, head = 0.158, 0.225
    heights = [head if key is None else step for _, key in ALIKE]
    top, bottom = 0.50, 0.44
    h = top + sum(heights) + 0.04 + bottom
    fig = canvas(TWO, h)
    plot_h, w, gap = h - top - bottom, 1.36, 0.96
    x0 = {"out": 2.36, "all": 2.36 + w + gap}
    ends = [e for _, key in ALIKE if key for s in (main, second) for r in x0 if v.has(f"{key.format(s=s, r=r)}.ci")
            for e in v(f"{key.format(s=s, r=r)}.ci")]
    lo, hi = v("H1.bounds")
    low, high = min(0.62, 0.96 * min(ends, default=0.62)), max(2.6, 1.04 * max(ends, default=2.6))
    for r, name in (("out", "Outside junctions"), ("all", "With junctions")):
        ax = axes(fig, x0[r], bottom, w, plot_h, ylim=(plot_h, 0))
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ticks = [t for t in ((0.7, 1, 1.4, 2, 2.8) if high / low < 6 else (0.25, 0.5, 1, 2, 4)) if low <= t <= high]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axvspan(lo, hi, color=SHADE, lw=0, zorder=0)
        ax.axvline(1, color=INK, lw=0.7, zorder=1)
        ax.set_xlabel("odds ratio (log scale)")
        ax.xaxis.set_label_coords(0.5, -0.27 / plot_h)
        ax.text(0.0, 1 + 0.05 / plot_h, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=PT, fontweight="bold")
        y = 0.0
        for (label, key), dy in zip(ALIKE, heights, strict=True):
            yc = y + dy - step / 2
            y += dy
            first = (r, key) == MAIN
            if r == "out":
                ax.text(((0.04 if key is None else 0.14) - x0[r]) / w, yc, label, transform=ax.get_yaxis_transform(), ha="left", va="center",
                        fontsize=PT if key is None else SMALL, fontweight="bold" if key in (None, MAIN[1]) else "normal")
            if key is None:
                continue
            for s, off in ((main, -0.032), (second, 0.032)):
                k = key.format(s=s, r=r)
                if v.has(f"{k}.or"):
                    whisker(ax, yc + off, v(f"{k}.ci"), "conf" if s == main else "val")
                    point(ax, v(f"{k}.or"), yc + off, None, "conf" if s == main else "val", 5.6 if first else 4.4)
            k = key.format(s=main, r=r)
            text = f"{v.plain(f'{k}.or')}{NBSP}{v.plain(f'{k}.ci')}" if v.has(f"{k}.or") else "pending"
            ax.text(1 + 0.08 / w, yc, text, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=SMALL,
                    color=INK if v.has(f"{k}.or") else MUTED, fontweight="bold" if first else "normal")
    fig.legend(handles=sample_handles(), loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.9,
               borderaxespad=0.2)
    return fig


def fig10_records(v: Values, main: str = "conf") -> Figure:
    """Why the followers must be recorded alike: how long cutters stay on record, and cut-ins by the follower's place."""
    fig = canvas(ONE, 4.12)
    a = axes(fig, 0.46, 2.52, 2.98, 1.26, xlim=(0, 6.05), ylim=(0, 102))
    b = axes(fig, 0.46, 0.52, 2.98, 1.28, xlim=(-0.6, 6.6))
    if v.has(f"kept.{main}.sdc.t1"):
        t = np.arange(7)
        for g, (name, color, line, mark) in FOLLOWER.items():
            share = np.concatenate([[100.0], 100 * v.series(f"kept.{main}.{g}", [f"t{k}" for k in t[1:]])])
            a.plot(t, share, color=color, ls=line, lw=1.3, marker=mark, ms=3.4, mfc=color, mec=color, label=name, clip_on=False)
        a.legend(loc="lower left", handlelength=1.8, borderaxespad=0.1, labelspacing=0.15)
        a.set_xlabel("time after the opportunity (s)")
        a.set_ylabel("still on record (%)")
        hgrid(a)
    else:
        pending(a, "deviation D4")
    title(a, "a", "Cutters still on record, by follower", dx=-30)
    if v.has(f"place.{main}.out.sdc.or"):
        ends = []
        for dx, o, name, color, fill in ((-0.12, "", "completed cut-ins", INK, INK), (0.12, ".try", "attempts", INK, "white")):
            for i, (k, _) in enumerate(PLACES):
                key = f"place.{main}.out.{k}{o}"
                if k is not None and v.has(f"{key}.or") and v(f"{key}.n") >= FEWEST:
                    ends += v(f"{key}.ci")
                    b.vlines(i + dx, *v(f"{key}.ci"), color=color, lw=1.0, zorder=4)
                    b.plot(i + dx, v(f"{key}.or"), ls="none", marker="s", ms=4.6, mfc=HUMAN if fill == INK else "white", mec=HUMAN, mew=1.0, zorder=5,
                           label=name if i == 0 else None)
            key = f"place.{main}.out.sdc{o}"
            ends += v(f"{key}.ci")
            b.vlines(3 + dx, *v(f"{key}.ci"), color=color, lw=1.0, zorder=4)
            b.plot(3 + dx, v(f"{key}.or"), ls="none", marker="o", ms=5.2, mfc=SDC if fill == INK else "white", mec=SDC_LINE, mew=1.0, zorder=5)
        b.set_yscale("log")
        b.set_ylim(min(0.45, 0.94 * min(ends)), 1.45 * max(1.5, *ends))                  # room for the legend
        b.minorticks_off()
        ticks = [t for t in (0.25, 0.35, 0.5, 0.7, 1, 1.4, 2) if t >= b.get_ylim()[0]]
        b.set_yticks(ticks, [f"{t:g}" for t in ticks])
        b.axhline(1, color=INK, lw=0.7, zorder=1)
        b.set_xticks(range(len(PLACES)), [name for _, name in PLACES])
        for i, side in ((1, "behind the SDC (m)"), (5, "ahead of the SDC (m)")):
            b.text(i, -0.27, side, transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=PT)
        b.set_ylabel("odds vs. human beside")
        b.annotate("SDC", (3 - 0.12, v(f"place.{main}.out.sdc.or")), (-5, 0), textcoords="offset points", ha="right", va="center", fontsize=SMALL)
        b.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2, ncol=2, columnspacing=0.8)
        hgrid(b)
    else:
        pending(b, "deviation D4")
    title(b, "b", "Cut-ins by the place of the follower", dx=-30)
    return fig


EGO, EGO_LINE = "#4F9D83", "#2F6B57"       # green: nuPlan's sensor vehicle, driven by hand
SOURCES = {"womd": ("WOMD, the SDC", SDC, SDC_LINE, "o"), "nuplan": ("nuPlan, driven by hand", EGO, EGO_LINE, "D"),
           "tgsim": (None, "white", INK, "^")}
OUTSIDE = (                                # (row, key, source); a row without a key is a heading
    ("a", "Cut-ins ahead of the recording vehicle", (
        ("Against followers beside it, recorded alike", None, None),
        ("WOMD", "like.conf.out.beside", "womd"), ("nuPlan", "like.nu.out.beside", "nuplan"),
        ("Its lane against others, without it", None, None),
        ("WOMD", "like.conf.out.lane", "womd"), ("nuPlan", "like.nu.out.lane", "nuplan"),
        ("H1 as registered: every follower", None, None),
        ("WOMD", "H1.conf", "womd"), ("nuPlan", "nu.H1", "nuplan"))),
    ("b", "Factor that the viewpoint adds (TGSIM)", (
        ("Against followers beside it, recorded alike", None, None),
        ("losses near WOMD's", "tg.womd.beside.B", "tgsim"), ("heavier losses", "tg.published.beside.B", "tgsim"),
        ("H1 as registered: every follower", None, None),
        ("losses near WOMD's", "tg.womd.registered.B", "tgsim"), ("heavier losses", "tg.published.registered.B", "tgsim"))),
)


def fig11_external(v: Values) -> Figure:
    """The checks outside WOMD: the ego of nuPlan in the place of the SDC, and the odds ratio that the view from one car creates in TGSIM."""
    step, head, top, gap, bottom = 0.158, 0.215, 0.24, 0.56, 0.42
    heights = {letter: [head if key is None else step for _, key, _ in rows] for letter, _, rows in OUTSIDE}
    fig = canvas(ONE, top + sum(sum(h) for h in heights.values()) + gap + bottom)
    x0, w, y0 = 1.24, 1.30, fig.get_size_inches()[1] - top
    ends = [e for _, _, rows in OUTSIDE for _, key, _ in rows if key and v.has(f"{key}.ci") for e in v(f"{key}.ci")]
    low, high = min(0.62, 0.96 * min(ends, default=0.62)), max(2.5, 1.04 * max(ends, default=2.5))
    lo, hi = v("H1.bounds")
    for letter, name, rows in OUTSIDE:
        h = sum(heights[letter])
        ax = axes(fig, x0, y0 - h, w, h, ylim=(h, 0))
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ticks = [t for t in ((0.7, 1, 1.4, 2, 2.8) if high / low < 6 else (0.25, 0.5, 1, 2, 4)) if low <= t <= high]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axvspan(lo, hi, color=SHADE, lw=0, zorder=0)
        ax.axvline(1, color=INK, lw=0.7, zorder=1)
        ax.annotate(f"({letter}) {name}", (0.02 / ONE, (y0 + 0.05) / fig.get_size_inches()[1]), xycoords="figure fraction", ha="left", va="bottom", fontsize=PT)
        y = 0.0
        for (label, key, source), dy in zip(rows, heights[letter], strict=True):
            yc = y + dy - step / 2
            y += dy
            ax.text(((0.04 if key is None else 0.14) - x0) / w, yc, label, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=SMALL,
                    fontweight="bold" if key is None else "normal", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6} if key is None else None, zorder=6)
            if key is None:
                continue
            known = v.has(f"{key}.or")
            if known:
                _, fill, edge, mark = SOURCES[source]
                whisker(ax, yc, v(f"{key}.ci"), "conf")
                ax.plot(v(f"{key}.or"), yc, ls="none", marker=mark, ms=5.0, mfc=fill, mec=edge, mew=1.0, zorder=5)
            ax.text(1 + 0.08 / w, yc, f"{v.plain(f'{key}.or')}{NBSP}{v.plain(f'{key}.ci')}" if known else "pending", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=SMALL, color=INK if known else MUTED)
        y0 -= h + gap
    ax.set_xlabel("odds ratio; in (b), odds ratio over the true one")
    return fig


FIGURES = {f.__name__: f for f in (fig2_flow, fig3_h1_forest, fig4_gap_bands, fig5_responses, fig6_event_time, fig7_headway, fig8_selection, fig9_alike, fig10_records,
                                   fig11_external)}


def save(fig: Figure, path: Path) -> None:
    """The figure at its exact size; no creation date, so that an unchanged figure is an unchanged file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "Title": path.stem})
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("figures", nargs="*", help="figN or the full name; default all")
    ap.add_argument("--out", type=Path, help="write to this directory only")
    a = ap.parse_args(argv)
    names = [n for n in FIGURES if not a.figures or n in a.figures or n.split("_")[0] in a.figures]
    unknown = [f for f in a.figures if f not in FIGURES and f not in {n.split("_")[0] for n in FIGURES}]
    if unknown:
        ap.error(f"unknown figure {', '.join(unknown)}; choose from {', '.join(FIGURES)}")
    style()
    v = Values(pn.build())
    for name in names:
        path = (a.out or OUT) / f"{name}.pdf"
        save(FIGURES[name](v), path)
        print(path)
        if a.out is None and PAPER.parent.is_dir():
            PAPER.mkdir(exist_ok=True)
            shutil.copyfile(path, PAPER / path.name)
    for p in v.n.pending:
        print("pending:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
