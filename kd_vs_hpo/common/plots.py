"""Plotting helpers for comparing knowledge-distillation experiments."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from kd_vs_hpo.common.analyze_new import confidence_interval, to_dataframe

DEFAULT_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]

STUDENT_SYMBOLS = [
    "circle",
    "diamond",
    "square",
    "triangle-up",
    "pentagon",
    "hexagon",
    "cross",
    "x",
]
ENSEMBLE_SYMBOLS = [
    "star",
    "star-diamond",
    "star-square",
    "star-triangle-up",
    "star-triangle-down",
]

XData = Iterable[tuple[Any, pd.DataFrame]]


def _shade(hex_color: str, factor: float = 0.55) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"#{int(r * factor):02x}{int(g * factor):02x}{int(b * factor):02x}"


def _rgba(hex_color: str, alpha: float = 0.5) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _ci_frame(x_dfs: XData) -> pd.DataFrame:
    frames = []
    for x, df in x_dfs:
        if df.empty:
            continue
        conf = confidence_interval(
            df.groupby("student_arch_idx").student_test_acc
        ).reset_index()
        conf["x"] = x
        frames.append(conf)
    if not frames:
        return pd.DataFrame()
    out = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates()
        .sort_values("x", kind="stable")
    )
    out["err_low"] = out["mean"] - out["ci_low"]
    out["err_high"] = out["ci_high"] - out["mean"]
    return out


def _single_teacher_acc(values: Any) -> float:
    if isinstance(values, (list, tuple, np.ndarray)) and len(values) == 1:
        return float(values[0])
    return np.nan


def _ensemble_accuracy(df: pd.DataFrame) -> pd.Series:
    if "ensemble_test_acc" in df.columns:
        acc = pd.to_numeric(df["ensemble_test_acc"], errors="coerce")
    else:
        acc = pd.Series(np.nan, index=df.index, dtype=float)
    if "teacher_test_accs" in df.columns:
        fallback = df["teacher_test_accs"].apply(_single_teacher_acc)
        acc = acc.fillna(fallback)
    return acc


def _ensemble_frame(x_dfs: XData) -> pd.DataFrame:
    frames = []
    for x, df in x_dfs:
        if df.empty:
            continue
        ens = pd.DataFrame(
            {
                "student_arch_idx": df["student_arch_idx"],
                "ensemble_test_acc": _ensemble_accuracy(df),
            }
        ).dropna()
        if ens.empty:
            continue
        ens = (
            ens.groupby("student_arch_idx", as_index=False)
            .ensemble_test_acc.mean()
            .rename(
                columns={
                    "student_arch_idx": "arch",
                    "ensemble_test_acc": "ensemble_acc",
                }
            )
        )
        ens["x"] = x
        frames.append(ens)
    if not frames:
        return pd.DataFrame(columns=["arch", "x", "ensemble_acc"])
    return pd.concat(frames, ignore_index=True)


def _collect_ticks(*x_dfs: XData | None) -> list[Any]:
    values: set[Any] = set()
    for frames in x_dfs:
        if frames is None:
            continue
        values.update(x for x, _ in frames)
    return sorted(values)


def _tick_text(ticks: list[Any], ticktext: list[str] | None) -> list[str]:
    if ticktext is not None:
        return list(ticktext)
    return [str(value) for value in ticks]


def plot_ci_vs(
    x_dfs: XData,
    base_x_dfs: XData | None = None,
    base_acc: Mapping[Any, float] | None = None,
    *,
    x_title: str = "x",
    x_label: str = "x",
    x_unit: str = "",
    xticks: list[Any] | None = None,
    xticktext: list[str] | None = None,
    title: str = "Confidence intervals",
    facet: bool = False,
    connect_base: bool = False,
    kd_label: str = "KD student",
    base_label: str = "Simple training",
    ensemble_label: str = "Ensemble of",
    width: int = 1200,
    height: int = 1000,
) -> go.Figure:
    """Plot mean test accuracy +/- CI against an arbitrary x variable.

    ``x_dfs`` is an iterable of ``(x, dataframe)`` pairs. Each dataframe must
    contain ``student_arch_idx`` and ``student_test_acc`` and may contain
    ``ensemble_test_acc``. The same format is accepted by ``base_x_dfs`` for
    non-KD runs, so both the label-noise and teacher-count cases can use this
    function.
    """
    x_dfs = list(x_dfs)
    base_x_dfs = list(base_x_dfs) if base_x_dfs is not None else []

    df = _ci_frame(x_dfs)
    ens_df = _ensemble_frame(x_dfs)
    base_df = _ci_frame(base_x_dfs) if base_x_dfs else pd.DataFrame()

    archs: set[Any] = set()
    if not df.empty:
        archs |= set(df["student_arch_idx"])
    if not ens_df.empty:
        archs |= set(ens_df["arch"])
    if not base_df.empty:
        archs |= set(base_df["student_arch_idx"])
    if base_acc:
        archs |= set(base_acc)
    archs = sorted(archs)

    if not archs:
        return go.Figure().update_layout(title=title, template="plotly_white")

    arch_colors = {
        arch: DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)] for i, arch in enumerate(archs)
    }

    if facet:
        fig = make_subplots(
            rows=len(archs),
            cols=1,
            subplot_titles=[f"arch {int(arch)}" for arch in archs],
            shared_xaxes=True,
            vertical_spacing=0.08,
        )
    else:
        fig = go.Figure()

    ticks = xticks if xticks is not None else _collect_ticks(x_dfs, base_x_dfs)
    labels = _tick_text(ticks, xticktext)
    x_span = [min(ticks), max(ticks)] if ticks else [0, 1]
    hover_x = f"{x_label}: %{{x}}{x_unit}"

    def _add_arch(arch: Any, row: int | None = None, col: int | None = None) -> None:
        color = arch_colors[arch]
        legend = not facet
        where = {} if row is None else {"row": row, "col": col}

        sub = (
            df[df["student_arch_idx"] == arch].sort_values("x")
            if not df.empty
            else pd.DataFrame()
        )
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub["x"],
                    y=sub["ci_high"],
                    mode="lines",
                    line={"width": 0, "color": color},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                **where,
            )
            fig.add_trace(
                go.Scatter(
                    x=sub["x"],
                    y=sub["ci_low"],
                    mode="lines",
                    line={"width": 0, "color": color},
                    fill="tonexty",
                    fillcolor=_rgba(color, 0.5),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                **where,
            )
            sub = sub.copy()
            sub["arch"] = int(arch)
            fig.add_trace(
                go.Scatter(
                    x=sub["x"],
                    y=sub["mean"],
                    mode="lines+markers",
                    name=f"{kd_label} {int(arch)}",
                    line={"color": color, "width": 2},
                    marker={"color": color, "size": 8},
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": sub["err_high"],
                        "arrayminus": sub["err_low"],
                        "thickness": 1.5,
                        "width": 4,
                        "color": color,
                    },
                    customdata=sub[["arch", "std", "ci_low", "ci_high", "min", "max"]],
                    showlegend=legend,
                    hovertemplate=(
                        "<b>arch %{customdata[0]}</b><br>"
                        f"{hover_x}<br>"
                        "mean: %{y:.4f}<br>"
                        "CI: [%{customdata[2]:.4f}, %{customdata[3]:.4f}]<br>"
                        "std: %{customdata[1]:.4f}<br>"
                        "min/max: [%{customdata[4]:.4f}, %{customdata[5]:.4f}]"
                        "<extra></extra>"
                    ),
                ),
                **where,
            )

        ens_sub = ens_df[ens_df["arch"] == arch]
        if not ens_sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=ens_sub["x"],
                    y=ens_sub["ensemble_acc"],
                    mode="lines+markers",
                    name=f"{ensemble_label} {int(arch)}",
                    line={"color": color, "width": 1.5, "dash": "dot"},
                    marker={
                        "color": color,
                        "size": 9,
                        "symbol": "x-dot",
                        "opacity": 0.7,
                    },
                    customdata=ens_sub[["arch", "x"]],
                    showlegend=legend,
                    hovertemplate=(
                        "<b>arch %{customdata[0]}</b><br>"
                        f"{hover_x}<br>"
                        "ensemble: %{y:.4f}<extra></extra>"
                    ),
                ),
                **where,
            )

        base_sub = (
            base_df[base_df["student_arch_idx"] == arch].sort_values("x")
            if not base_df.empty
            else pd.DataFrame()
        )
        if not base_sub.empty:
            base_color = _shade(color)
            fig.add_trace(
                go.Scatter(
                    x=base_sub["x"],
                    y=base_sub["ci_high"],
                    mode="lines",
                    line={"width": 0, "color": base_color},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                **where,
            )
            fig.add_trace(
                go.Scatter(
                    x=base_sub["x"],
                    y=base_sub["ci_low"],
                    mode="lines",
                    line={"width": 0, "color": base_color},
                    fill="tonexty",
                    fillcolor=_rgba(base_color, 0.25),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                **where,
            )
            base_sub = base_sub.copy()
            base_sub["arch"] = int(arch)
            fig.add_trace(
                go.Scatter(
                    x=base_sub["x"],
                    y=base_sub["mean"],
                    mode="lines+markers",
                    name=f"{base_label} {int(arch)}",
                    line={"color": base_color, "width": 1.5, "dash": "dash"},
                    marker={"color": base_color, "size": 6, "symbol": "circle-open"},
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": base_sub["err_high"],
                        "arrayminus": base_sub["err_low"],
                        "thickness": 1.2,
                        "width": 3,
                        "color": base_color,
                    },
                    customdata=base_sub[
                        ["arch", "std", "ci_low", "ci_high", "min", "max"]
                    ],
                    showlegend=legend,
                    hovertemplate=(
                        "<b>arch %{customdata[0]} (solo)</b><br>"
                        f"{hover_x}<br>"
                        "mean: %{y:.4f}<br>"
                        "CI: [%{customdata[2]:.4f}, %{customdata[3]:.4f}]<br>"
                        "std: %{customdata[1]:.4f}<br>"
                        "min/max: [%{customdata[4]:.4f}, %{customdata[5]:.4f}]"
                        "<extra></extra>"
                    ),
                ),
                **where,
            )

        if connect_base and not sub.empty and not base_sub.empty:
            kd_first = sub.sort_values("x").iloc[0]
            base_last = base_sub.sort_values("x").iloc[-1]
            if kd_first["x"] > base_last["x"]:
                conn_color = color
                fig.add_trace(
                    go.Scatter(
                        x=[base_last["x"], kd_first["x"]],
                        y=[base_last["ci_high"], kd_first["ci_high"]],
                        mode="lines",
                        line={"width": 0, "color": conn_color},
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    **where,
                )
                fig.add_trace(
                    go.Scatter(
                        x=[base_last["x"], kd_first["x"]],
                        y=[base_last["ci_low"], kd_first["ci_low"]],
                        mode="lines",
                        line={"width": 0, "color": conn_color},
                        fill="tonexty",
                        fillcolor=_rgba(conn_color, 0.5),
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    **where,
                )
                fig.add_trace(
                    go.Scatter(
                        x=[base_last["x"], kd_first["x"]],
                        y=[base_last["mean"], kd_first["mean"]],
                        mode="lines",
                        name=f"{base_label} {int(arch)} -> {kd_label}",
                        line={"color": conn_color, "width": 1.5},
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    **where,
                )

        if base_acc and arch in base_acc:
            fig.add_trace(
                go.Scatter(
                    x=x_span,
                    y=[base_acc[arch], base_acc[arch]],
                    mode="lines",
                    name=f"{base_label} {int(arch)} (reference)",
                    line={"color": _shade(color), "width": 1.5, "dash": "dash"},
                    showlegend=legend,
                    hoverinfo="skip",
                ),
                **where,
            )

    if facet:
        for row, arch in enumerate(archs, start=1):
            _add_arch(arch, row=row, col=1)
        fig.update_yaxes(title_text="Accuracy on test set", row=1, col=1)
        fig.update_xaxes(title_text=x_title, row=len(archs), col=1)
    else:
        for arch in archs:
            _add_arch(arch)
        fig.update_layout(
            xaxis_title=x_title,
            yaxis_title="Accuracy on test set",
        )

    if ticks:
        fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=labels)

    fig.update_layout(
        title=title,
        template="plotly_white",
        width=width,
        height=height,
        title_x=0.5,
    )
    return fig


def plot_ci_vs_noise(
    noise_dfs: XData,
    base_noise_dfs: XData | None = None,
    base_acc: Mapping[Any, float] | None = None,
    title: str = "Knowledge distillation depending on label noise",
    facet: bool = False,
) -> go.Figure:
    """Plot KD accuracy against label noise, with optional non-KD baselines."""
    noise_dfs = list(noise_dfs)
    base_noise_dfs = list(base_noise_dfs) if base_noise_dfs is not None else []
    ticks = _collect_ticks(noise_dfs, base_noise_dfs) or [0, 10, 20, 30]
    return plot_ci_vs(
        noise_dfs,
        base_x_dfs=base_noise_dfs,
        base_acc=base_acc,
        x_title="Label noise (%)",
        x_label="noise",
        x_unit="%",
        xticks=ticks,
        xticktext=[f"{tick:g}%" for tick in ticks],
        title=title,
        facet=facet,
    )


def plot_ci_vs_teachers(
    teacher_dfs: XData,
    base_x_dfs: XData | None = None,
    base_acc: Mapping[Any, float] | None = None,
    title: str = "Knowledge distillation depending on the number of teachers",
    facet: bool = False,
) -> go.Figure:
    """Plot KD accuracy against the number of teachers.

    Pass the solo/non-KD baseline as ``base_x_dfs=[(0, base_df)]`` to place it
    at zero teachers, or use ``base_acc`` for horizontal reference lines. The
    solo result is always connected to the first KD point with a filled CI band.
    """
    teacher_dfs = list(teacher_dfs)
    base_x_dfs = list(base_x_dfs) if base_x_dfs is not None else []
    ticks = _collect_ticks(teacher_dfs, base_x_dfs)
    ticktext = ["0 (solo)" if tick == 0 else f"{tick:g}" for tick in ticks]
    return plot_ci_vs(
        teacher_dfs,
        base_x_dfs=base_x_dfs,
        base_acc=base_acc,
        x_title="Number of teachers",
        x_label="teachers",
        xticks=ticks,
        xticktext=ticktext,
        title=title,
        facet=facet,
        connect_base=True,
    )


def _sum_optional_flops(values: Any) -> float:
    if values is None:
        return 0.0
    if isinstance(values, (int, float, np.integer, np.floating)):
        return 0.0 if pd.isna(values) else float(values)
    try:
        iterator = iter(values)
    except TypeError:
        return 0.0
    total = 0.0
    for value in iterator:
        if value is None or pd.isna(value):
            continue
        total += float(value)
    return total


def _as_flops_df(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return to_dataframe(list(data))


def _as_experiment_df(runs: Any) -> pd.DataFrame:
    if isinstance(runs, Mapping):
        frames = []
        for label, data in runs.items():
            df = _as_flops_df(data)
            df["_experiment"] = str(label)
            frames.append(df)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)
    return _as_flops_df(runs)


def _flops_axis_title(mode: str, scale: float) -> str:
    base = "Total FLOPs incl. teacher training" if mode == "total" else "Total FLOPs"
    if scale == 1:
        return base
    if scale == 1e9:
        return f"{base} (GFLOPs)"
    if scale == 1e12:
        return f"{base} (TFLOPs)"
    if scale == 1e15:
        return f"{base} (PFLOPs)"
    return f"{base} (x{scale:g} FLOPs)"


def plot_acc_vs_flops(
    runs: Any,
    *,
    flops_mode: str = "run",
    include_ensemble: bool = True,
    flops_scale: float = 1e12,
    x_title: str | None = None,
    title: str = "Accuracy vs total training FLOPs",
    facet: bool = False,
    log_x: bool = False,
    student_label: str = "student",
    ensemble_label: str = "ensemble",
    marker_size: int = 10,
    width: int = 1100,
    height: int = 700,
) -> go.Figure:
    """Plot student and teacher-ensemble accuracy against FLOPs.

    ``runs`` may be a list of :class:`RunResult` objects (for example the output
    of ``analyze_dir``), a dataframe produced by ``to_dataframe`` for one
    experiment, or a mapping ``{experiment_label: runs_or_dataframe}``. All
    architectures and all provided experiments are drawn on the same figure.
    The FLOPs come from each run's ``metrics.csv`` through ``spent_flops``.

    ``flops_mode`` selects the x-axis cost:

    - ``"run"`` (default): the run's cumulative FLOPs from ``metrics.csv``;
      the ensemble marker from that run is placed at the same x. For KD runs
      this value already includes the teacher forward passes done during
      training, so it is used as-is.
    - ``"total"``: student FLOPs plus the cost of training all its teachers;
      ensembles are placed at the teacher-training cost.
    - ``"student"``: alias for ``"run"``.
    """
    if flops_mode not in {"total", "student", "run"}:
        raise ValueError(
            f"flops_mode must be 'total', 'student' or 'run', got {flops_mode!r}"
        )

    df = _as_experiment_df(runs)
    if df.empty:
        return go.Figure().update_layout(title=title, template="plotly_white")
    if "spent_flops" not in df.columns:
        raise ValueError("runs must contain a 'spent_flops' column")

    has_experiments = "_experiment" in df.columns
    experiment_series = (
        df["_experiment"].astype(str)
        if has_experiments
        else pd.Series("", index=df.index, dtype=str)
    )

    student_flops = pd.to_numeric(df["spent_flops"], errors="coerce")
    if "teacher_spent_flops" in df.columns:
        teacher_flops = df["teacher_spent_flops"].apply(_sum_optional_flops)
    elif flops_mode == "total":
        raise ValueError(
            "flops_mode='total' requires 'teacher_spent_flops'; "
            "use flops_mode='run' for run-only FLOPs"
        )
    else:
        teacher_flops = pd.Series(0.0, index=df.index)

    if flops_mode in {"student", "run"}:
        student_x = student_flops
        ensemble_x = student_flops
    else:
        student_x = student_flops + teacher_flops
        ensemble_x = teacher_flops.where(teacher_flops > 0, student_flops)

    archs_series = pd.to_numeric(df["student_arch_idx"], errors="coerce")
    seeds_series = (
        df["student_seed"]
        if "student_seed" in df.columns
        else pd.Series([None] * len(df), index=df.index)
    )

    student = pd.DataFrame(
        {
            "arch": archs_series,
            "seed": seeds_series,
            "accuracy": pd.to_numeric(df["student_test_acc"], errors="coerce"),
            "flops": student_x,
            "experiment": experiment_series,
        }
    ).dropna(subset=["arch", "accuracy", "flops"])
    student["arch"] = student["arch"].astype(int)

    if include_ensemble:
        ensemble = pd.DataFrame(
            {
                "arch": archs_series,
                "accuracy": _ensemble_accuracy(df),
                "flops": ensemble_x,
                "experiment": experiment_series,
            }
        ).dropna(subset=["arch", "accuracy", "flops"])
        ensemble["arch"] = ensemble["arch"].astype(int)
        ensemble = ensemble.drop_duplicates(
            subset=["arch", "accuracy", "flops", "experiment"]
        )
    else:
        ensemble = pd.DataFrame(columns=["arch", "accuracy", "flops", "experiment"])

    archs = sorted(set(student["arch"]) | set(ensemble["arch"]))
    if not archs:
        return go.Figure().update_layout(title=title, template="plotly_white")

    axis_title = x_title or _flops_axis_title(flops_mode, flops_scale)
    arch_colors = {
        arch: DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)] for i, arch in enumerate(archs)
    }
    experiments = (
        list(dict.fromkeys(experiment_series.tolist())) if has_experiments else [None]
    )

    if facet:
        fig = make_subplots(
            rows=len(archs),
            cols=1,
            subplot_titles=[f"arch {int(arch)}" for arch in archs],
            shared_xaxes=True,
            vertical_spacing=0.08,
        )
    else:
        fig = go.Figure()

    def _add_arch(arch: Any, row: int | None = None, col: int | None = None) -> None:
        color = arch_colors[arch]
        legend = not facet
        where = {} if row is None else {"row": row, "col": col}

        for exp_idx, experiment in enumerate(experiments):
            if experiment is None:
                sub = student[student["arch"] == arch]
                ens_sub = ensemble[ensemble["arch"] == arch]
                exp_suffix = ""
                student_symbol = "circle"
                ensemble_symbol = "star"
                student_exp_hover = ""
                ensemble_exp_hover = ""
            else:
                sub = student[
                    (student["arch"] == arch) & (student["experiment"] == experiment)
                ]
                ens_sub = ensemble[
                    (ensemble["arch"] == arch) & (ensemble["experiment"] == experiment)
                ]
                exp_suffix = f" | {experiment}"
                student_symbol = STUDENT_SYMBOLS[exp_idx % len(STUDENT_SYMBOLS)]
                ensemble_symbol = ENSEMBLE_SYMBOLS[exp_idx % len(ENSEMBLE_SYMBOLS)]
                student_exp_hover = "experiment: %{customdata[3]}<br>"
                ensemble_exp_hover = "experiment: %{customdata[2]}<br>"

            if not sub.empty:
                customdata = np.column_stack(
                    [sub["seed"], sub["flops"], sub["arch"], sub["experiment"]]
                )
                fig.add_trace(
                    go.Scatter(
                        x=sub["flops"] / flops_scale,
                        y=sub["accuracy"],
                        mode="markers",
                        name=f"{student_label} {int(arch)}{exp_suffix}",
                        marker={
                            "color": color,
                            "size": marker_size,
                            "symbol": student_symbol,
                        },
                        customdata=customdata,
                        showlegend=legend,
                        hovertemplate=(
                            "<b>student arch %{customdata[2]}</b><br>"
                            f"{student_exp_hover}"
                            "seed: %{customdata[0]}<br>"
                            "FLOPs: %{customdata[1]:.3e}<br>"
                            "accuracy: %{y:.4f}<extra></extra>"
                        ),
                    ),
                    **where,
                )

            if not ens_sub.empty:
                customdata = np.column_stack(
                    [ens_sub["flops"], ens_sub["arch"], ens_sub["experiment"]]
                )
                fig.add_trace(
                    go.Scatter(
                        x=ens_sub["flops"] / flops_scale,
                        y=ens_sub["accuracy"],
                        mode="markers",
                        name=f"{ensemble_label} {int(arch)}{exp_suffix}",
                        marker={
                            "color": color,
                            "size": marker_size + 3,
                            "symbol": ensemble_symbol,
                            "line": {"width": 1, "color": "black"},
                        },
                        customdata=customdata,
                        showlegend=legend,
                        hovertemplate=(
                            "<b>ensemble arch %{customdata[1]}</b><br>"
                            f"{ensemble_exp_hover}"
                            "FLOPs: %{customdata[0]:.3e}<br>"
                            "accuracy: %{y:.4f}<extra></extra>"
                        ),
                    ),
                    **where,
                )

    if facet:
        for row, arch in enumerate(archs, start=1):
            _add_arch(arch, row=row, col=1)
        fig.update_yaxes(title_text="Accuracy on test set", row=1, col=1)
        fig.update_xaxes(title_text=axis_title, row=len(archs), col=1)
    else:
        for arch in archs:
            _add_arch(arch)

    fig.update_layout(
        title=title,
        template="plotly_white",
        width=width,
        height=height,
        title_x=0.5,
        xaxis_title=x_title or _flops_axis_title(flops_mode, flops_scale),
        yaxis_title="Accuracy on test set",
    )
    if log_x:
        fig.update_xaxes(type="log")
    return fig
