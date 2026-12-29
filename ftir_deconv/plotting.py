"""Matplotlib figures shared by the CLI and the Streamlit app (light and dark themes)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .core import FitResult, PipelineOutput  # noqa: E402

THEMES = {
    "light": dict(bg="#FFFFFF", fg="#1B2240", muted="#888888", spine="#444444", data="#888888",
                  fit="#1E2761", total="#444444", raw="#999999", smooth="#1E2761", base="#D4AF37",
                  corr="#1E2761", zero="#bbbbbb", box="#FFFFFF",
                  comps=["#D4AF37", "#A7BEAE", "#B85042", "#6C8EBF", "#8E6C8A"]),
    "dark": dict(bg="#0F1630", fg="#DCE3F8", muted="#7E8BB5", spine="#3A4672", data="#7E8BB5",
                 fit="#22D3EE", total="#CBD5E1", raw="#7E8BB5", smooth="#22D3EE", base="#FBBF24",
                 corr="#34D399", zero="#3A4672", box="#0F1630",
                 comps=["#FBBF24", "#F472B6", "#34D399", "#A78BFA", "#FB923C"]),
}

# kept for backwards compatibility
NAVY, GOLD, SAGE, BRICK = "#1E2761", "#D4AF37", "#A7BEAE", "#B85042"


def _theme(name: str) -> dict:
    return THEMES.get(name, THEMES["light"])


def _style(fig, ax, t):
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["spine"])
    ax.tick_params(colors=t["fg"])
    ax.xaxis.label.set_color(t["fg"])
    ax.yaxis.label.set_color(t["fg"])
    ax.title.set_color(t["fg"])
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    if not ax.xaxis_inverted():
        ax.invert_xaxis()


def _legend(ax, t, **kw):
    if ax.get_legend_handles_labels()[0]:
        leg = ax.legend(frameon=False, fontsize=8, **kw)
        for txt in leg.get_texts():
            txt.set_color(t["fg"])


LEGEND_POSITIONS = {
    "right": "Outside, right", "below": "Outside, below the plot", "best": "Inside, best free spot",
    "upper right": "Inside, top right", "upper left": "Inside, top left", "lower right": "Inside, bottom right",
    "lower left": "Inside, bottom left", "center right": "Inside, middle right", "upper center": "Inside, top middle",
    "custom": "Custom position (sliders)", "hidden": "Hidden",
}


def _place_legend(ax, t, opts=None):
    """Legend placed from user options: {'pos', 'ncol' (0 = auto), 'size', 'frame', 'x', 'y'}.
    'custom' puts the legend's top-left corner at (x, y) in axes fractions (0..1 = inside the plot)."""
    import math
    o = {"pos": "right", "ncol": 0, "size": 8.0, "frame": None, "x": 1.02, "y": 1.0, **(opts or {})}
    handles, labels = ax.get_legend_handles_labels()
    if not handles or o["pos"] == "hidden":
        return None
    n = len(handles)
    pos = o["pos"] if o["pos"] in LEGEND_POSITIONS else "right"
    if pos == "right":
        kw = dict(loc="center left", bbox_to_anchor=(1.01, 0.5))
        auto = max(1, math.ceil(n / 14))
    elif pos == "below":
        kw = dict(loc="upper center", bbox_to_anchor=(0.5, -0.13))
        auto = min(n, 3)
    elif pos == "custom":
        kw = dict(loc="upper left", bbox_to_anchor=(float(o["x"]), float(o["y"])))
        auto = 1
    else:
        kw = dict(loc=pos)
        auto = max(1, math.ceil(n / 10))
    ncol = int(o["ncol"]) if o["ncol"] else auto
    frame = o["frame"] if o["frame"] is not None else pos not in ("right", "below")
    leg = ax.legend(handles, labels, fontsize=float(o["size"]), ncol=ncol, frameon=bool(frame),
                    columnspacing=1.2, handlelength=2.2, **kw)
    if frame:
        leg.get_frame().set_facecolor(t["bg"])
        leg.get_frame().set_edgecolor(t["spine"])
        leg.get_frame().set_alpha(0.9)
    for txt in leg.get_texts():
        txt.set_color(t["fg"])
    leg.set_zorder(7)
    return leg


def _shade(ax, regions, t, label="Anchor regions"):
    for i, (a, b) in enumerate(regions):
        ax.axvspan(min(a, b), max(a, b), color=t["base"], alpha=0.18, lw=0, label=label if i == 0 else None)


def _apply_limits(ax, xlim=None, ylim=None):
    """User axis limits; None entries stay automatic. The wavenumber axis keeps its right-to-left orientation."""
    if xlim and any(v is not None for v in xlim):
        a, b = ax.get_xlim()
        lo = min(a, b) if xlim[0] is None else float(xlim[0])
        hi = max(a, b) if xlim[1] is None else float(xlim[1])
        ax.set_xlim(max(lo, hi), min(lo, hi))
    if ylim and any(v is not None for v in ylim):
        ax.set_ylim(bottom=None if ylim[0] is None else float(ylim[0]), top=None if ylim[1] is None else float(ylim[1]))


def _stack_boxes(cx, w, h, base, gap_x, gap_y):
    """Vertical placement of label boxes that stay centred on their peaks (cx, w in px; h, base, gap_y in pt).
    Each box is lifted just above the boxes it would touch horizontally, so every box gets its own height.
    Boxes that cover fewer neighbouring peak centres are placed first (lower), so a leader rarely runs
    behind another box. Returns the bottom (pt above the axes) of each box."""
    n = len(cx)
    covers = [sum(1 for j in range(n) if j != i and abs(cx[j] - cx[i]) < w[i] / 2) for i in range(n)]
    order = sorted(range(n), key=lambda i: (covers[i], h[i], cx[i]))
    bottom, placed = [0.0] * n, []
    for i in order:
        lo, hi = cx[i] - w[i] / 2, cx[i] + w[i] / 2
        y = base
        clash = True
        while clash:                                   # lowest level free over this box's width
            clash = False
            for j in placed:
                if lo < cx[j] + w[j] / 2 + gap_x and hi > cx[j] - w[j] / 2 - gap_x \
                        and y < bottom[j] + h[j] + gap_y and y + h[i] + gap_y > bottom[j]:
                    y = bottom[j] + h[j] + gap_y
                    clash = True
        bottom[i] = y
        placed.append(i)
    return bottom


def _mark_peaks(ax, items, t):
    """Boxed labels above the axes ('P<n> · name' over '<centre> cm-1'), each centred over its peak and joined
    to it by a straight dotted leader. items = [(number, name, centre, y_on_curve, colour)].
    Call after the layout and axis limits are final. Returns the height of the label stack in points.

    Every box is measured and lifted only as far as needed to clear the boxes beside it, so box heights vary
    with the number of lines in each label and boxes never overlap, however many peaks there are. Positions
    are offset in points from the top of the axes, so later changes to the axes height cannot squash them."""
    import textwrap
    from matplotlib.transforms import ScaledTranslation
    fig = ax.figure
    base_pt, gap_y, gap_x = 6.0, 4.0, 4.0              # lift of the lowest boxes, vertical / horizontal clearance

    def _at(dy_pt):                                    # x in data, y = top of axes + dy points
        return ax.get_xaxis_transform() + ScaledTranslation(0, dy_pt / 72.0, fig.dpi_scale_trans)

    if not items:
        return 0.0
    boxes = []
    for n, name, cx, yy, col in items:
        label = "\n".join(textwrap.wrap(f"P{int(n)} · {name}", 22) or [""]) + f"\n{cx:.0f} cm$^{{-1}}$"
        ann = ax.annotate(label, xy=(cx, 1.0), xycoords=_at(base_pt), ha="center", va="bottom", fontsize=9,
                          fontweight="bold", color=t["fg"], annotation_clip=False, zorder=6,
                          bbox=dict(boxstyle="round,pad=0.25", fc=t["box"], ec=col, lw=1.2))
        ann.set_clip_on(False)
        ax.plot([cx], [yy], "o", color=col, mec=t["fg"], ms=6, zorder=5)
        boxes.append((ann, float(cx), float(yy), col))
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    px2pt = 72.0 / fig.dpi
    cxs, ws, hs, drops = [], [], [], []
    for ann, cx, _, _ in boxes:
        bb = ann.get_bbox_patch().get_window_extent(rend)
        cxs.append(ax.transData.transform((cx, 0))[0])
        ws.append(bb.width)
        hs.append(bb.height * px2pt)
        drops.append((ann.get_window_extent(rend).y0 - bb.y0) * px2pt)   # border hangs below the text anchor
    bottoms = _stack_boxes(cxs, ws, hs, base_pt, gap_x, gap_y)
    for (ann, cx, yy, col), b, d in zip(boxes, bottoms, drops):
        ann.set_position((cx, 1.0))
        ann.set_anncoords(_at(b + d))                  # box border bottom sits exactly at b
        ax.annotate("", xy=(cx, yy), xycoords="data", xytext=(cx, 1.0), textcoords=_at(b), annotation_clip=False,
                    zorder=4, arrowprops=dict(arrowstyle="-", color=col, lw=1, ls=":", shrinkA=0, shrinkB=0))
    return max(b + h for b, h in zip(bottoms, hs)) + 4.0


def fit_figure(fit: FitResult, title: str | None = None, show_literature: bool = True,
               show_data: bool = True, show_fit: bool = True, show_components=None,
               show_labels: bool = True, show_selected_sum: bool = False, theme: str = "light",
               xlim=None, ylim=None, texts=None, legend=None):
    """Fit plot with every layer switchable.

    show_components: None -> all peaks, otherwise an iterable of peak indices (0-based) to draw.
    show_labels / show_literature apply to the drawn peaks only.
    legend: placement options for the legend (see _place_legend), default outside right.
    """
    t = _theme(theme)
    comp_cols = t["comps"]
    n = len(fit.components)
    chosen = list(range(n)) if show_components is None else sorted(set(show_components))
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ymax = float(max(fit.y.max(), fit.best_fit.max()))
    if show_data:
        ax.plot(fit.x, fit.y, ls="none", marker=".", ms=3, color=t["data"], label="Data (smoothed, baseline-corrected)")
    if show_fit:
        ax.plot(fit.x, fit.best_fit, color=t["fit"], lw=2.6, label="Cumulative fit")
    if show_selected_sum and chosen:
        ax.plot(fit.x, sum(fit.components[i] for i in chosen), color=t["total"], lw=1.8, ls="-.",
                label="Sum of selected peaks")
    rows = fit.peaks.reset_index(drop=True)
    for i in chosen:
        col = comp_cols[i % len(comp_cols)]
        cx, name, lit = rows.at[i, "center_cm-1"], rows.at[i, "peak"], rows.at[i, "literature_cm-1"]
        ax.fill_between(fit.x, fit.components[i], color=col, alpha=0.12 if theme == "dark" else 0.0)
        ax.plot(fit.x, fit.components[i], "--", color=col, lw=2, label=f"P{i + 1} {name}: {cx:.0f} cm$^{{-1}}$")
        if show_literature:
            ax.axvline(lit, color=col, lw=1, ls=":", alpha=0.8)
        j = abs(fit.x - cx).argmin()
        ax.plot([cx], [fit.components[i][j]], "o", color=col, mec=t["fg"], ms=7, zorder=5)
    if show_labels and chosen:
        ax.set_ylim(top=ymax * 1.12)
    texts = texts or {}
    ax.set_ylabel(texts.get("ylabel") or "Absorbance")
    ax.set_title(texts.get("title") or title or f"{fit.k}-component Gaussian fit (R$^2$={fit.r2:.3f})", pad=12)
    _style(fig, ax, t)
    if texts.get("xlabel"):
        ax.set_xlabel(texts["xlabel"])
    _apply_limits(ax, xlim, ylim)
    _place_legend(ax, t, legend)
    fig.tight_layout()
    if show_labels and chosen:
        items = [(i + 1, rows.at[i, "peak"], float(rows.at[i, "center_cm-1"]),
                  float(fit.components[i][abs(fit.x - rows.at[i, "center_cm-1"]).argmin()]),
                  comp_cols[i % len(comp_cols)]) for i in chosen]
        need = _mark_peaks(ax, items, t)
        ax.set_title(ax.get_title(), pad=need + 8)
        # grow the figure by the label stack so the plot area keeps its height, keeping the bottom margin in inches
        w_in, h_in = fig.get_size_inches()
        sp = fig.subplotpars
        bottom_in, top_gap_in = sp.bottom * h_in, (1 - sp.top) * h_in
        extra_in = max(0.0, (need + 40) / 72.0 - top_gap_in)
        new_h = h_in + extra_in
        fig.set_size_inches(w_in, new_h)
        fig.subplots_adjust(bottom=bottom_in / new_h, top=1 - max(top_gap_in, (need + 40) / 72.0) / new_h)
    return fig


def _shade_touchups(ax, touchups, t):
    for i, tu in enumerate(touchups or []):
        a, b = sorted((float(tu[0]), float(tu[1])))
        ax.axvspan(a, b, facecolor="none", edgecolor=t["comps"][2], hatch="///", alpha=0.6, lw=0,
                   label="Manual touch-up" if i == 0 else None)


def processing_figure(out: PipelineOutput, show_raw: bool = True, show_smooth: bool = True,
                      show_baseline: bool = True, show_corrected: bool = True, theme: str = "light",
                      marks=None, xlim=None, ylim_top=None, ylim_bottom=None, texts=None):
    """Pre-processing view; every curve is switchable. Returns None if nothing is selected."""
    t = _theme(theme)
    top = show_raw or show_smooth or show_baseline
    if not (top or show_corrected):
        return None
    panels = int(top) + int(show_corrected)
    marks = list(marks or []) if show_corrected else []
    fig, axs = plt.subplots(panels, 1, figsize=(9, 3.6 * panels + 0.6 + (0.9 if marks else 0)), sharex=True,
                            squeeze=False)
    axs = axs[:, 0]
    k = 0
    if top:
        ax = axs[k]; k += 1
        for _, _, cx in marks:
            ax.axvline(cx, color=t["muted"], lw=0.8, ls=":", alpha=0.6)
        if show_raw:
            ax.plot(out.x_view, out.y_raw, color=t["raw"], lw=1, label="Raw")
        if show_smooth:
            ax.plot(out.x_view, out.y_smooth, color=t["smooth"], lw=1.5, label="Savitzky-Golay smoothed")
        if show_baseline:
            ax.plot(out.x_view, out.baseline, color=t["base"], lw=2, label="Baseline")
        ax.set_ylabel("Absorbance")
        if show_baseline and getattr(out, "anchors", None):
            _shade(ax, out.anchors, t, label="Anchor regions")
        if show_baseline:
            _shade_touchups(ax, getattr(out, "touchups", None), t)
            for i, pn in enumerate(getattr(out, "pins", None) or []):
                ax.plot([pn[0]], [pn[1]], "o", ms=7, color=t["comps"][2], mec=t["fg"], zorder=6,
                        label="Baseline pin" if i == 0 else None)
    if show_corrected:
        ax = axs[k]
        ax.plot(out.x_view, out.y_corrected, color=t["corr"], lw=1.5, label="Baseline-corrected")
        ax.axhline(0, color=t["zero"], lw=0.8)
        ax.set_ylabel("Corrected absorbance")
        if getattr(out, "anchors", None):
            _shade(ax, out.anchors, t, label="Anchor regions")
        _shade_touchups(ax, getattr(out, "touchups", None), t)
    for ax in axs:
        _style(fig, ax, t)
        ax.set_xlabel("")
        _legend(ax, t)
    axs[-1].set_xlabel(texts.get("xlabel") or "Wavenumber (cm$^{-1}$)" if texts else "Wavenumber (cm$^{-1}$)")
    if texts:
        if top and texts.get("ylabel_top"):
            axs[0].set_ylabel(texts["ylabel_top"])
        if show_corrected and texts.get("ylabel_bottom"):
            axs[-1].set_ylabel(texts["ylabel_bottom"])
        if texts.get("title"):
            axs[0].set_title(texts["title"], pad=10)
    _apply_limits(axs[0], xlim, ylim_top if top else ylim_bottom)
    if top and show_corrected:
        _apply_limits(axs[-1], xlim, ylim_bottom)
    fig.tight_layout()
    if marks:
        import numpy as np
        ax = axs[-1]
        xs, ys = np.asarray(out.x_view), np.asarray(out.y_corrected)
        o = np.argsort(xs)
        cols = t["comps"]
        items = [(n, nm, cx, float(np.interp(cx, xs[o], ys[o])), cols[(int(n) - 1) % len(cols)]) for n, nm, cx in marks]
        need = _mark_peaks(ax, items, t)
        fh = fig.get_size_inches()[1] * 72
        if panels > 1:
            ah = axs[0].get_window_extent().height * 72 / fig.dpi
            fig.subplots_adjust(hspace=(need + 30) / ah)
        else:
            fig.subplots_adjust(top=min(0.9, 1 - (need + 14) / fh))
    return fig


def survey_figure(res, show_raw=True, show_smooth=True, show_baseline=True, show_corrected=True,
                  show_bands=True, show_peak_labels=True, theme: str = "light"):
    """Whole-spectrum view: raw/smoothed/baseline on top, corrected + band shading + labelled peaks below."""
    t = _theme(theme)
    top = show_raw or show_smooth or show_baseline
    if not (top or show_corrected):
        return None
    panels = int(top) + int(show_corrected)
    fig, axs = plt.subplots(panels, 1, figsize=(11, 3.8 * panels + 0.6), sharex=True, squeeze=False)
    axs = axs[:, 0]
    k = 0
    if top:
        ax = axs[k]; k += 1
        if show_raw:
            ax.plot(res.x, res.y_raw, color=t["raw"], lw=0.8, label="Raw")
        if show_smooth:
            ax.plot(res.x, res.y_smooth, color=t["smooth"], lw=1.4, label="Smoothed")
        if show_baseline:
            ax.plot(res.x, res.baseline, color=t["base"], lw=2, label="Baseline")
        ax.set_ylabel("Absorbance")
    if show_corrected:
        ax = axs[k]
        ax.plot(res.x, res.y_corr, color=t["corr"], lw=1.4, label="Baseline-corrected")
        ax.axhline(0, color=t["zero"], lw=0.8)
        ax.set_ylabel("Corrected absorbance")
        ymax = float(res.y_corr.max()) or 1.0
        if show_bands and len(res.bands):
            for i, b in res.bands.iterrows():
                if not b["covered"]:
                    continue
                a, c = (float(v) for v in str(b["range_cm-1"]).replace("–", "-").split("-"))
                ax.axvspan(a, c, color=t["comps"][i % len(t["comps"])], alpha=0.10, lw=0)
                ax.text((a + c) / 2, ax.get_ylim()[0], b["band"], rotation=90, ha="center", va="bottom",
                        fontsize=7, color=t["muted"])
        if show_peak_labels and len(res.peaks):
            for r, (_, p) in enumerate(res.peaks.iterrows()):
                ax.plot([p["position_cm-1"]], [p["height"]], "o", color=t["fg"], ms=4, zorder=5)
                ax.annotate(f"{p['position_cm-1']:.0f}", xy=(p["position_cm-1"], p["height"]),
                            xytext=(0, 6 + 10 * (r % 2)), textcoords="offset points", ha="center",
                            fontsize=8, color=t["fg"])
        ax.set_ylim(top=ymax * 1.25 if ymax > 0 else None)
    for ax in axs:
        _style(fig, ax, t)
        ax.set_xlabel("")
        _legend(ax, t, loc="upper right")
    axs[-1].set_xlabel("Wavenumber (cm$^{-1}$)")
    fig.tight_layout()
    return fig


def interactive_baseline_figure(out, zoom_lo: float, zoom_hi: float, pins=None, theme: str = "dark", texts=None):
    """Plotly chart for click-to-place baseline pins.

    A grid of invisible markers covers the plot area, so a click anywhere returns the (wavenumber, absorbance) of
    the nearest grid point. Returns (figure, y_lo, y_hi).
    """
    import numpy as np
    import plotly.graph_objects as go

    t = _theme(theme)
    m = (out.x_view >= zoom_lo) & (out.x_view <= zoom_hi)
    if m.sum() < 5:
        m = np.ones_like(out.x_view, bool)
    x, ys, base, raw = out.x_view[m], out.y_smooth[m], out.baseline[m], out.y_raw[m]
    lo, hi = float(min(ys.min(), base.min())), float(max(ys.max(), base.max()))
    pad = 0.12 * (hi - lo or 1e-3)
    y_lo, y_hi = lo - pad, hi + pad
    gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), 160), np.linspace(y_lo, y_hi, 70))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=raw, mode="lines", name="Raw", line=dict(color=t["raw"], width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=ys, mode="lines", name="Smoothed", line=dict(color=t["smooth"], width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=base, mode="lines", name="Baseline", line=dict(color=t["base"], width=3), hoverinfo="skip"))
    if pins:
        fig.add_trace(go.Scatter(x=[p[0] for p in pins], y=[p[1] for p in pins], mode="markers+text", name="Pins",
                                 text=[str(i + 1) for i in range(len(pins))], textposition="top center",
                                 marker=dict(size=12, color=t["comps"][2], line=dict(color=t["fg"], width=1.5)),
                                 textfont=dict(color=t["fg"]), hoverinfo="skip"))
    fig.add_trace(go.Scattergl(x=gx.ravel(), y=gy.ravel(), mode="markers", name="click-grid", showlegend=False,
                               marker=dict(size=9, opacity=0.01, color=t["fg"]),
                               hovertemplate="%{x:.1f} cm⁻¹ · %{y:.5f}<extra>click to pin</extra>"))
    fig.update_layout(
        paper_bgcolor=t["bg"], plot_bgcolor=t["bg"], font=dict(color=t["fg"]), height=480, clickmode="event+select",
        margin=dict(l=60, r=20, t=20, b=50), hovermode="closest", dragmode="zoom",
        legend=dict(orientation="h", y=1.08, x=0),
        xaxis=dict(title=(texts or {}).get("xlabel") or "Wavenumber (cm⁻¹)", autorange="reversed", range=[x.max(), x.min()], gridcolor=t["spine"],
                   zeroline=False),
        yaxis=dict(title=(texts or {}).get("ylabel") or "Absorbance", range=[y_lo, y_hi], gridcolor=t["spine"], zeroline=False))
    return fig, y_lo, y_hi


def window_preview_figure(x, y, lo, hi, markers=(), theme: str = "dark"):
    """Corrected spectrum with the deconvolution window shaded and literature positions (name, cm-1) marked."""
    t = _theme(theme)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(x, y, color=t["corr"], lw=1.4, label="Baseline-corrected")
    ax.axhline(0, color=t["zero"], lw=0.8)
    ax.axvspan(min(lo, hi), max(lo, hi), color=t["base"], alpha=0.14, lw=0, label="Deconvolution window")
    for k, (name, pos) in enumerate(markers):
        c = t["comps"][k % len(t["comps"])]
        ax.axvline(pos, color=c, lw=1, ls=":")
        ax.annotate(name or f"{pos:g}", xy=(pos, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -4),
                    textcoords="offset points", rotation=90, va="top", ha="left", fontsize=8, color=c)
    ax.set_ylabel("Corrected absorbance")
    _style(fig, ax, t)
    _legend(ax, t, loc="upper left")
    fig.tight_layout()
    return fig


COMPARE_COLOURS = {
    "dark": ["#22D3EE", "#FBBF24", "#F472B6", "#34D399", "#A78BFA", "#FB923C", "#60A5FA", "#F87171", "#A3E635",
             "#E879F9", "#2DD4BF", "#FDE047"],
    "light": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
              "#17becf", "#1E2761", "#B85042"],
}


def compare_figure(spectra, mode: str = "overlay", offset: float = 0.0, theme: str = "light", legend=None,
                   xlim=None, ylim=None, texts=None, label_curves: bool = False, line_width: float = 1.4):
    """Several spectra in one plot. spectra = [(label, x, y)] (already cropped / processed by the caller).
    mode 'overlay' draws them on one axis; 'stacked' shifts spectrum i up by (n-1-i)*offset so the first one is
    on top, in the same order as the legend. Returns the figure."""
    import numpy as np
    t = _theme(theme)
    cols = COMPARE_COLOURS.get(theme, COMPARE_COLOURS["light"])
    fig, ax = plt.subplots(figsize=(10, 4.2 + (0.45 * len(spectra) if mode == "stacked" else 1.3)))
    n = len(spectra)
    for i, (lab, x, y) in enumerate(spectra):
        x, y = np.asarray(x, float), np.asarray(y, float)
        dy = (n - 1 - i) * offset if mode == "stacked" else 0.0
        col = cols[i % len(cols)]
        ax.plot(x, y + dy, color=col, lw=line_width, label=str(lab))
        if mode == "stacked":
            ax.axhline(dy, color=t["zero"], lw=0.6, ls=":", zorder=0)
        if label_curves and len(x):
            j = int(np.argmax(x))                      # high-wavenumber end = left edge of the inverted axis
            ax.annotate(str(lab), xy=(x[j], y[j] + dy), xytext=(4, 3), textcoords="offset points", ha="left",
                        va="bottom", fontsize=8, fontweight="bold", color=col, annotation_clip=False)
    if mode != "stacked":
        ax.axhline(0, color=t["zero"], lw=0.8, zorder=0)
    texts = texts or {}
    ax.set_ylabel(texts.get("ylabel") or ("Absorbance (offset for clarity)" if mode == "stacked" else "Absorbance"))
    if texts.get("title"):
        ax.set_title(texts["title"], pad=10)
    _style(fig, ax, t)
    if texts.get("xlabel"):
        ax.set_xlabel(texts["xlabel"])
    _apply_limits(ax, xlim, ylim)
    _place_legend(ax, t, legend)
    fig.tight_layout()
    return fig


_PEAK_DASHES = ["--", "-.", (0, (1, 1.5)), (0, (6, 2, 1, 2)), (0, (3, 1, 1, 1, 1, 1)), (0, (8, 3))]


def fit_overlay_figure(items, show_data: bool = True, show_total: bool = True, peaks=(), mode: str = "overlay",
                       offset: float = 0.0, theme: str = "light", legend=None, xlim=None, ylim=None, texts=None,
                       label_curves: bool = False):
    """Fits from several measurements in one plot. items = [(label, curves DataFrame)] with columns
    wavenumber_cm-1, data, cumulative_fit and 'peak: <name>'. One colour per measurement: total fit solid,
    data thin dotted, the chosen peaks dashed (a different dash per peak). 'stacked' shifts measurement i up
    by (n-1-i)*offset so the first one is on top."""
    import numpy as np
    t = _theme(theme)
    cols = COMPARE_COLOURS.get(theme, COMPARE_COLOURS["light"])
    n = len(items)
    fig, ax = plt.subplots(figsize=(10, 4.4 + (0.45 * n if mode == "stacked" else 1.2)))
    for i, (lab, cv) in enumerate(items):
        col = cols[i % len(cols)]
        dy = (n - 1 - i) * offset if mode == "stacked" else 0.0
        x = cv["wavenumber_cm-1"].to_numpy(float)
        if show_data and "data" in cv and np.isfinite(cv["data"]).any():
            ax.plot(x, cv["data"].to_numpy(float) + dy, color=col, lw=0.9, ls=":", alpha=0.85, label=f"{lab} · data")
        if show_total and "cumulative_fit" in cv:
            ax.plot(x, cv["cumulative_fit"].to_numpy(float) + dy, color=col, lw=2.0, label=f"{lab} · total fit")
        for j, pk in enumerate(peaks):
            c = "peak: " + pk
            if c in cv:
                y = cv[c].to_numpy(float) + dy
                ax.plot(x, y, color=col, lw=1.3, ls=_PEAK_DASHES[j % len(_PEAK_DASHES)], label=f"{lab} · {pk}")
                ax.fill_between(x, dy, y, color=col, alpha=0.06, lw=0)
        if mode == "stacked":
            ax.axhline(dy, color=t["zero"], lw=0.6, ls=":", zorder=0)
        if label_curves and len(x):
            ref = cv["cumulative_fit"].to_numpy(float) if "cumulative_fit" in cv else np.zeros(len(x))
            j = int(np.argmax(ref))
            ax.annotate(str(lab), xy=(x[j], ref[j] + dy), xytext=(0, 5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8, fontweight="bold", color=col, annotation_clip=False)
    if mode != "stacked":
        ax.axhline(0, color=t["zero"], lw=0.8, zorder=0)
    texts = texts or {}
    ax.set_ylabel(texts.get("ylabel") or ("Absorbance (offset for clarity)" if mode == "stacked" else "Absorbance"))
    if texts.get("title"):
        ax.set_title(texts["title"], pad=10)
    _style(fig, ax, t)
    if texts.get("xlabel"):
        ax.set_xlabel(texts["xlabel"])
    _apply_limits(ax, xlim, ylim)
    _place_legend(ax, t, legend)
    fig.tight_layout()
    return fig


def trend_figure(long_df, param: str, peaks=None, theme: str = "light", legend=None, ylabel: str | None = None,
                 title: str | None = None):
    """One peak parameter across measurements: x = measurement (in table order), one line per peak.
    Area gets error bars from area_unc_pct when present."""
    import numpy as np
    t = _theme(theme)
    cols = t["comps"] + COMPARE_COLOURS.get(theme, COMPARE_COLOURS["light"])
    order = long_df.drop_duplicates("order").sort_values("order")
    labels = order["dataset"].tolist()
    pos = {o: k for k, o in enumerate(order["order"])}
    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(labels) + 4), 4.2))
    names = peaks if peaks is not None else list(dict.fromkeys(long_df["peak"]))
    for j, pk in enumerate(names):
        d = long_df[long_df["peak"] == pk].sort_values("order")
        if d.empty or param not in d:
            continue
        xs = [pos[o] for o in d["order"]]
        ys = d[param].to_numpy(float)
        err = None
        if param == "area" and "area_unc_pct" in d:
            err = np.abs(ys) * d["area_unc_pct"].to_numpy(float) / 100.0
        ax.errorbar(xs, ys, yerr=err, color=cols[j % len(cols)], marker="o", ms=6, lw=1.6, capsize=3, label=pk)
    _style(fig, ax, t)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30 if len(labels) > 4 else 0, ha="right" if len(labels) > 4 else "center")
    ax.set_xlim(-0.5, len(labels) - 0.5)               # ascending limits: undo _style's wavenumber flip
    ax.set_xlabel("Measurement")
    ax.set_ylabel(ylabel or param)
    if title:
        ax.set_title(title, pad=10)
    _place_legend(ax, t, legend)
    fig.tight_layout()
    return fig
