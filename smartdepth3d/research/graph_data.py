"""Tabular exports of the numerical series represented by the nine Research graphs."""
import os
import tempfile
import zipfile
import io

import numpy as np
import pandas as pd

from . import graphs


def _append(rows, name, x, y, minimum=0):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = min(len(x), len(y))
    if n == 0:
        return
    x, y = x[:n], y[:n]
    if minimum and n < minimum:
        # Interpolate the plotted analytical curve / histogram profile to a denser,
        # evenly spaced representation; this is explicitly marked in the series name.
        xi = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), minimum)
        yi = np.interp(xi, x, y)
        x, y = xi, yi
        name = name + " (interpolated to 201 samples)"
    for i, (xv, yv) in enumerate(zip(x, y), 1):
        if np.isfinite(xv) and np.isfinite(yv):
            rows.append((name, i, float(xv), float(yv)))


def _hist_series(rows, name, values, bins=201, value_range=None):
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    counts, edges = np.histogram(values, bins=bins, range=value_range)
    _append(rows, name, (edges[:-1] + edges[1:]) / 2, counts)


def graph_dataframe(name, cfg, result=None, seq=None, ctx=None):
    """Return long-form X/Y rows based on fig._sd data for one graph."""
    fig = graphs.make_graph(name, cfg, result, seq, ctx)
    sd = fig._sd
    rows = []
    gid = graphs.NAME_TO_ID[name]

    if gid == "depth_disparity":
        _append(rows, "Current configuration", sd["x"], sd["current"])
    elif gid in ("exponent", "convergence"):
        for parameter, values in sd["curves"].items():
            _append(rows, f"Parameter={parameter:g}", sd["x"], values)
    elif gid == "gaussian":
        for k, values in sd.get("kernels", {}).items():
            x = np.arange(len(values)) - len(values) // 2
            _append(rows, f"Gaussian kernel k={k}", x, values, minimum=201)
        if "cascade" in sd:
            x = np.arange(len(sd["cascade"])) - len(sd["cascade"]) // 2
            _append(rows, "Gaussian cascade", x, sd["cascade"], minimum=201)
        if "bil_space" in sd:
            _append(rows, "Bilateral spatial weight", *sd["bil_space"], minimum=201)
        if "bil_range" in sd:
            _append(rows, "Bilateral range weight", *sd["bil_range"])
        if "splat_taps" in sd:
            _append(rows, "Splat tap weights", *sd["splat_taps"], minimum=201)
    elif gid == "splat":
        s = cfg.stereo
        x = np.linspace(-s.splat_radius - 0.5, s.splat_radius + 0.5, 201)
        y = np.exp(-x ** 2 / (2 * s.splat_sigma ** 2))
        norm = np.exp(-(np.arange(-s.splat_radius, s.splat_radius + 1) ** 2) /
                      (2 * s.splat_sigma ** 2)).sum()
        _append(rows, "Continuous Gaussian splat profile", x, y / norm)
        _append(rows, "Legacy depth weight", graphs.X, sd["w_legacy"])
        _append(rows, "Z-weighted depth weight", graphs.X, sd["w_z"])
        dist, cov = sd["coverage"]
        _append(rows, "Coverage vs gap", dist, cov, minimum=201)
    elif gid == "depth_hist":
        _hist_series(rows, "Raw depth histogram", result.depth_raw, value_range=(0, 1))
        _hist_series(rows, "Normalized depth histogram", result.depth_normalized, value_range=(0, 1))
        _hist_series(rows, "Final depth histogram", result.depth_final, value_range=(0, 1))
    elif gid == "disp_hist":
        _hist_series(rows, "Relative disparity histogram", sd["rel"], bins=201)
    elif gid == "foreground":
        threshold = float(sd["thr"])
        x = np.linspace(0, 1, 501)
        _append(rows, "Identity transfer", x, x)
        _append(rows, "Foreground enhancement transfer", x, sd["curve"])
        _hist_series(rows, "Depth histogram before enhancement", result.depth_normalized, bins=60, value_range=(0, 1))
        _hist_series(rows, "Depth histogram after enhancement", result.depth_foreground, bins=60, value_range=(0, 1))
    elif gid == "temporal":
        _append(rows, "EMA input depth signal", np.arange(len(sd["x"])), sd["x"], minimum=201)
        _append(rows, "EMA output depth signal", np.arange(len(sd["y"])), sd["y"], minimum=201)
        if "step" in sd:
            _append(rows, "Analytical EMA step response", np.arange(len(sd["step"])), sd["step"], minimum=201)
        if len(sd.get("flicker_in", [])):
            _append(rows, "Input frame-to-frame flicker", np.arange(len(sd["flicker_in"])), sd["flicker_in"], minimum=201)
            _append(rows, "Output frame-to-frame flicker", np.arange(len(sd["flicker_out"])), sd["flicker_out"], minimum=201)

    import matplotlib.pyplot as plt
    plt.close(fig)
    return pd.DataFrame(rows, columns=["Series", "Data point", "X value", "Y value"])


def export_all_graphs(cfg, result=None, seq=None, ctx=None):
    """Write one worksheet per research graph plus a parameter metadata worksheet."""
    fd, path = tempfile.mkstemp(prefix="smartdepth3d_graph_data_", suffix=".xlsx")
    os.close(fd)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        def flatten(mapping, prefix=""):
            items = []
            for key, value in mapping.items():
                full_key = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(value, dict):
                    items.extend(flatten(value, full_key))
                else:
                    items.append({"Parameter": full_key, "Value": str(value)})
            return items

        metadata = pd.DataFrame(flatten(cfg.to_dict()))
        metadata.to_excel(writer, sheet_name="Parameters", index=False)
        for index, name in enumerate(graphs.GRAPHS, 1):
            table = graph_dataframe(name, cfg, result, seq, ctx)
            sheet = f"Graph {index}"
            table.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col, width in {"A": 38, "B": 14, "C": 18, "D": 18}.items():
                ws.column_dimensions[col].width = width
        ws = writer.sheets["Parameters"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        ws.column_dimensions["A"].width = 34
        ws.column_dimensions["B"].width = 48
    return path


def export_all_graphs_png(cfg, result=None, seq=None, ctx=None, dpi=180):
    """Export all nine research plots as high-resolution white-background PNGs in one ZIP."""
    fd, path = tempfile.mkstemp(prefix="smartdepth3d_graphs_", suffix=".zip")
    os.close(fd)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, name in enumerate(graphs.GRAPHS, 1):
            fig = graphs.make_graph(name, cfg, result, seq, ctx)
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=dpi, facecolor="#ffffff", edgecolor="#ffffff", bbox_inches="tight")
            import matplotlib.pyplot as plt
            plt.close(fig)
            safe_name = "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")
            archive.writestr("Graph_%d_%s.png" % (index, safe_name), buffer.getvalue())
    return path
