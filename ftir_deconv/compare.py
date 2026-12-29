"""Read saved deconvolution results (the results ZIP, peaks.csv or fit_curves.csv) so fits from different
measurement days can be overlaid and their peak parameters compared."""
from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PEAK_PREFIX = "peak: "                       # fit_curves.csv column prefix for one fitted component
TREND_PARAMS = {"area": "Area (abs·cm⁻¹)", "area_pct": "Area share (%)", "center_cm-1": "Centre (cm⁻¹)",
                "fwhm_cm-1": "FWHM (cm⁻¹)"}


@dataclass
class SavedFit:
    name: str                         # uploaded file name
    label: str                        # default legend label (the measurement date when known)
    date: str | None                  # ISO date (YYYY-MM-DD) when known
    peaks: pd.DataFrame               # peaks.csv (may be empty for a curves-only upload)
    curves: pd.DataFrame              # wavenumber_cm-1, data (NaN if unknown), cumulative_fit, 'peak: <name>' ...
    summary: dict = field(default_factory=dict)
    rebuilt: bool = False             # True when curves were rebuilt from the peak table (no fit_curves.csv)

    def peak_names(self) -> list[str]:
        return [c[len(PEAK_PREFIX):] for c in self.curves.columns if c.startswith(PEAK_PREFIX)]


def _unique(names) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        n = str(n)
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return out


def fit_curves_frame(fit) -> pd.DataFrame:
    """The fitted curves of one result: x, data, cumulative fit and every component (for fit_curves.csv)."""
    cols = {"wavenumber_cm-1": np.asarray(fit.x, float), "data": np.asarray(fit.y, float),
            "cumulative_fit": np.asarray(fit.best_fit, float)}
    for name, comp in zip(_unique(fit.peaks["peak"]), fit.components):
        cols[PEAK_PREFIX + name] = np.asarray(comp, float)
    return pd.DataFrame(cols).sort_values("wavenumber_cm-1").reset_index(drop=True)


def curves_from_peaks(peaks: pd.DataFrame, x=None, window=None) -> pd.DataFrame:
    """Rebuild the Gaussian curves from a peak table (area, centre, sigma) when no fit_curves.csv was saved."""
    c = peaks["center_cm-1"].to_numpy(float)
    s = peaks["sigma_cm-1"].to_numpy(float) if "sigma_cm-1" in peaks else peaks["fwhm_cm-1"].to_numpy(float) / 2.3548
    a = peaks["area"].to_numpy(float)
    if x is None:
        lo, hi = (min(window), max(window)) if window else (float(np.min(c - 4 * s)), float(np.max(c + 4 * s)))
        x = np.arange(lo, hi + 0.25, 0.5)
    x = np.asarray(x, float)
    cols = {"wavenumber_cm-1": x, "data": np.full(x.size, np.nan)}
    comps = [ai / (si * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - ci) / si) ** 2) for ai, ci, si in zip(a, c, s)]
    cols["cumulative_fit"] = np.sum(comps, axis=0) if comps else np.zeros(x.size)
    for name, comp in zip(_unique(peaks["peak"]), comps):
        cols[PEAK_PREFIX + name] = comp
    return pd.DataFrame(cols)


_DATE_PATTERNS = [(r"(20\d\d)[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])", (0, 1, 2)),     # 2026-12-11 / 20261211
                  (r"(0[1-9]|[12]\d|3[01])[-_.](0[1-9]|1[0-2])[-_.](20\d\d)", (2, 1, 0))]       # 11-12-2026


def date_from_name(name: str) -> str | None:
    for pat, (yi, mi, di) in _DATE_PATTERNS:
        m = re.search(pat, name or "")
        if m:
            g = m.groups()
            return f"{g[yi]}-{g[mi]}-{g[di]}"
    return None


def _read_csv(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw))


def load_saved_fit(raw: bytes, name: str) -> SavedFit:
    """Read one uploaded result: a results ZIP (peaks.csv + summary.json, fit_curves.csv when saved by this
    version), a peaks.csv or a fit_curves.csv. Raises ValueError for anything else."""
    peaks, curves, summary, prep = pd.DataFrame(), None, {}, None
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            files = {m.rsplit("/", 1)[-1]: m for m in z.namelist() if not m.endswith("/")}
            if "peaks.csv" in files:
                peaks = _read_csv(z.read(files["peaks.csv"]))
            if "fit_curves.csv" in files:
                curves = _read_csv(z.read(files["fit_curves.csv"]))
            if "summary.json" in files:
                summary = json.loads(z.read(files["summary.json"]).decode("utf-8"))
            pre = [m for b, m in files.items() if b.endswith("_preprocessing_data.csv")]
            if pre:
                prep = _read_csv(z.read(pre[0]))
        if peaks.empty and curves is None:
            raise ValueError("this ZIP has no peaks.csv or fit_curves.csv - use the 'Download everything' ZIP")
    else:
        df = _read_csv(raw)
        if "center_cm-1" in df.columns and "area" in df.columns:
            peaks = df
        elif "cumulative_fit" in df.columns:
            curves = df
        else:
            raise ValueError("not a peaks.csv or fit_curves.csv from this app")
    rebuilt = False
    if curves is None:
        window = (summary.get("settings") or {}).get("fit_window")
        curves = curves_from_peaks(peaks, window=window)
        rebuilt = True
        if prep is not None and "baseline_corrected" in prep:           # put the measured data back in
            xs = prep["wavenumber_cm-1"].to_numpy(float)
            o = np.argsort(xs)
            curves["data"] = np.interp(curves["wavenumber_cm-1"], xs[o], prep["baseline_corrected"].to_numpy(float)[o],
                                       left=np.nan, right=np.nan)
    curves = curves.sort_values("wavenumber_cm-1").reset_index(drop=True)
    date = summary.get("measured_on") or date_from_name(name) or date_from_name(str(summary.get("file", "")))
    stem = re.sub(r"(_ftir_results)?\.(zip|csv)$", "", name.rsplit("/", 1)[-1], flags=re.I)
    label = date or stem
    return SavedFit(name=name, label=label, date=date, peaks=peaks, curves=curves, summary=summary, rebuilt=rebuilt)


def peaks_long(items) -> pd.DataFrame:
    """Peak parameters of several results in one long table. items = [(label, date, SavedFit)]."""
    rows = []
    for order, (label, date, sf) in enumerate(items):
        if sf.peaks.empty:
            continue
        p = sf.peaks.copy()
        p["peak"] = _unique(p["peak"])
        p.insert(0, "measured_on", date or "")
        p.insert(0, "dataset", label)
        p.insert(0, "order", order)
        rows.append(p)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
