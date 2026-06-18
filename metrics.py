import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from pathlib import Path

FPS = 50

GITHUB_OWNER = "centralelyon"
GITHUB_REPO = "aquanote"
GITHUB_BRANCH = "dev"
GH_PAGES_BASE = "https://centralelyon.github.io/aquanote"
API_BASE = f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/contents/videos"

SWIMMING_TRACKING_COLUMNS = [
    "frameId", "swimmerId", "swimmerName", "lane", "cumul",
    "eventId", "eventX", "eventY", "event",
    "TempsVideo (s)", "Temps (s)", "distance (m)",
    "tempo (s)", "frequence (cylce/min)", "amplitude (m)", "vitesse (m/s)",
]
SWIMMING_BASIC_TRACKING_COLUMNS = [
    "frameId", "swimmerId", "eventId", "time", "distance",
]
CYCLE_COLS = [
    "tempo (s)", "frequence (cylce/min)", "amplitude (m)", "vitesse (m/s)"
]

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# CSV discovery from the Aquanote flat.json index
# ---------------------------------------------------------------------------

def _read_flat_json(source: str) -> dict:
    if source.startswith(("http://", "https://")):
        resp = requests.get(f"{source.rstrip('/')}/flat.json", timeout=15)
        resp.raise_for_status()
        return resp.json()
    p = Path(source) / "flat.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


def _list_csv_files(source: str, top_key: str, sub_key: str) -> list[dict]:
    files = []
    if source.startswith(("http://", "https://")):
        base = source.rstrip("/")
        try:
            resp = requests.get(f"{API_BASE}/{top_key}/{sub_key}?ref={GITHUB_BRANCH}", timeout=15)
            if resp.status_code != 200:
                return files
            for item in resp.json():
                if isinstance(item, dict) and item["name"].endswith(".csv"):
                    files.append({
                        "filename": item["name"],
                        "url": f"{base}/{top_key}/{sub_key}/{item['name']}",
                    })
        except requests.RequestException:
            pass
    else:
        folder = Path(source) / top_key / sub_key
        if not folder.is_dir():
            return files
        for f in sorted(folder.iterdir()):
            if f.suffix == ".csv":
                files.append({
                    "filename": f.name,
                    "url": str(f),
                })
    return files


def list_available_csvs(source: str = "") -> pd.DataFrame:
    columns = ["event", "subfolder", "filename", "url"]
    if not source:
        source = "https://raw.githubusercontent.com/centralelyon/aquanote/dev/videos"
    index = _read_flat_json(source)

    rows = []
    for top_key, subfolders in index.items():
        for sub_key in subfolders:
            for f in _list_csv_files(source, top_key, sub_key):
                rows.append({
                    "event": top_key,
                    "subfolder": sub_key,
                    "filename": f["filename"],
                    "url": f["url"],
                })

    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Format detection (based on sportsdata column definitions)
# https://github.com/centralelyon/sportsdata
# ---------------------------------------------------------------------------

def detect_format(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if cols.issuperset(SWIMMING_TRACKING_COLUMNS):
        return "swimming_tracking"
    if cols.issuperset(SWIMMING_BASIC_TRACKING_COLUMNS):
        return "swimming_basic_tracking"
    return "unknown"


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_csv(source: str | Path, fps: int = FPS) -> pd.DataFrame:
    df = pd.read_csv(source)
    fmt = detect_format(df)
    if fmt == "swimming_tracking" and "time" not in df.columns:
        df["time"] = df["frameId"] / fps
    elif fmt == "swimming_basic_tracking":
        pass
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def enrich_cycles(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    fmt = detect_format(df)

    if fmt == "swimming_tracking":
        df["eventX_diff"] = df["eventX"].diff()
        df["time_diff"] = df["time"].diff()
        df["speed"] = abs(df["eventX_diff"].shift(1) / df["time_diff"].shift(1))
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["speed"])

    elif fmt == "swimming_basic_tracking":
        df = df.sort_values(["swimmerId", "time"]).reset_index(drop=True)
        df["time_diff"] = df.groupby("swimmerId")["time"].diff()
        df["distance_diff"] = df.groupby("swimmerId")["distance"].diff()
        df["speed"] = df["distance_diff"] / df["time_diff"]
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["speed"])

    return df


def assign_laps(df: pd.DataFrame) -> pd.DataFrame:
    if "event" not in df.columns:
        return df
    df = df.copy()
    df["lap"] = -1
    df["cumul_id"] = -1
    lap_count = 0
    cumul_id = 0
    for idx, row in df.iterrows():
        cumul_id += 1
        df.at[idx, "cumul_id"] = int(cumul_id)
        if row["event"] == "turn":
            lap_count += 1
            cumul_id = -2
        df.at[idx, "lap"] = int(lap_count)
    return df


def cycle_data(df: pd.DataFrame) -> pd.DataFrame:
    if "event" in df.columns:
        return df[df["event"] == "cycle"].reset_index(drop=True)
    return df.reset_index(drop=True)


def ensure_swimmer_name(df: pd.DataFrame) -> pd.DataFrame:
    if "swimmerName" not in df.columns:
        df = df.copy()
        df["swimmerName"] = df["swimmerId"].astype(str)
    return df


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def describe_cycles(df: pd.DataFrame) -> pd.DataFrame:
    cycle = cycle_data(df)
    if detect_format(df) == "swimming_tracking":
        return cycle[CYCLE_COLS].describe().T
    cols = [c for c in ["speed", "distance", "time"] if c in cycle.columns]
    return cycle[cols].describe().T


def per_swimmer_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_swimmer_name(df)
    cycle = cycle_data(df)
    metric_cols = CYCLE_COLS if detect_format(df) == "swimming_tracking" else ["speed"]
    existing = [c for c in metric_cols if c in cycle.columns]
    stats = cycle.groupby("swimmerName")[existing].agg(["mean", "std", "min", "max"])
    stats.columns = ["_".join(c) for c in stats.columns]
    return stats.round(2)


def per_lap_stats(df: pd.DataFrame) -> pd.DataFrame:
    cycle = cycle_data(df)
    if "lap" not in cycle.columns:
        cycle = assign_laps(cycle)
    if detect_format(df) == "swimming_tracking":
        return cycle.groupby("lap")[CYCLE_COLS].describe().T
    cols = [c for c in ["speed", "distance", "time"] if c in cycle.columns]
    return cycle.groupby("lap")[cols].describe().T


# ---------------------------------------------------------------------------
# Rankings
# ---------------------------------------------------------------------------

def race_result(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_swimmer_name(df)
    cycle = cycle_data(df)
    dist_col = "distance (m)" if "distance (m)" in cycle.columns else "distance"
    last_idx = cycle.groupby("swimmerName")[dist_col].idxmax()
    last = cycle.loc[last_idx, ["swimmerName", dist_col, "time"]].reset_index(drop=True)
    last = last.sort_values([dist_col, "time"], ascending=[False, True])
    last = last.rename(columns={dist_col: "final_distance"}).reset_index(drop=True)
    last["rank"] = range(1, len(last) + 1)
    return last[["rank", "swimmerName", "final_distance", "time"]]


def rank_swimmers(df: pd.DataFrame, metric: str = "vitesse (m/s)") -> pd.DataFrame:
    df = ensure_swimmer_name(df)
    cycle = cycle_data(df)
    if metric not in cycle.columns:
        metric = "speed"
    avg = cycle.groupby("swimmerName")[metric].mean().sort_values(ascending=False)
    rank = avg.reset_index()
    rank.columns = ["swimmerName", metric]
    rank["rank"] = range(1, len(rank) + 1)
    return rank


def rank_laps(df: pd.DataFrame, metric: str = "vitesse (m/s)") -> pd.DataFrame:
    cycle = cycle_data(df)
    if "lap" not in cycle.columns:
        cycle = assign_laps(cycle)
    if "lap" not in cycle.columns or cycle["lap"].nunique() < 2:
        return pd.DataFrame({"lap": [0], metric: [cycle[metric].mean()], "rank": [1]})
    if metric not in cycle.columns:
        metric = "speed"
    avg = cycle.groupby("lap")[metric].mean().sort_values(ascending=False)
    rank = avg.reset_index()
    rank.columns = ["lap", metric]
    rank["rank"] = range(1, len(rank) + 1)
    return rank


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_cycle_metric(
    df: pd.DataFrame,
    metric: str = "speed",
    title: str | None = None,
    figsize: tuple = (10, 5),
) -> plt.Figure:
    cycle = cycle_data(df)
    fig, ax = plt.subplots(figsize=figsize)
    if metric not in cycle.columns:
        metric = "speed"
    cycle[metric].plot(kind="bar", ax=ax, color="steelblue")
    ax.set_xlabel("Cycle index")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} per cycle")
    fig.tight_layout()
    return fig


def plot_swimmer_comparison(
    df: pd.DataFrame,
    metric: str = "vitesse (m/s)",
    figsize: tuple = (10, 5),
) -> plt.Figure:
    df = ensure_swimmer_name(df)
    cycle = cycle_data(df)
    if metric not in cycle.columns:
        metric = "speed"
    fig, ax = plt.subplots(figsize=figsize)
    order = cycle.groupby("swimmerName")[metric].mean().sort_values(ascending=False).index
    sns.boxplot(data=cycle, x="swimmerName", y=metric, order=order, ax=ax)
    ax.set_title(f"{metric} by swimmer")
    fig.tight_layout()
    return fig


def plot_ranking(
    df: pd.DataFrame,
    metric: str = "vitesse (m/s)",
    figsize: tuple = (8, 5),
) -> plt.Figure:
    ranked = rank_swimmers(df, metric)
    col = metric if metric in ranked.columns else "speed"
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(range(len(ranked)), ranked[col], color="steelblue")
    ax.set_yticks(range(len(ranked)))
    ax.set_yticklabels(ranked["swimmerName"])
    ax.invert_yaxis()
    ax.set_xlabel(col)
    ax.set_title(f"Swimmer ranking by {col}")
    for bar, val in zip(bars, ranked[col]):
        ax.text(bar.get_width() + 0.01 * ranked[col].max(),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", fontsize=9)
    fig.tight_layout()
    return fig


def plot_cumulative_distance(
    df: pd.DataFrame,
    figsize: tuple = (10, 5),
) -> plt.Figure:
    df = ensure_swimmer_name(df)
    cycle = cycle_data(df)
    dist_col = "distance (m)" if "distance (m)" in cycle.columns else "distance"
    fig, ax = plt.subplots(figsize=figsize)
    for name, grp in cycle.groupby("swimmerName"):
        grp = grp.sort_values("time")
        ax.plot(grp["time"], grp[dist_col], marker="", label=name, linewidth=2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Distance ({'m' if dist_col == 'distance (m)' else 'm'})")
    ax.set_title("Cumulative distance over time")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_rankings_over_distance(
    df: pd.DataFrame,
    figsize: tuple = (10, 5),
    n_interp: int = 100,
) -> plt.Figure:
    df = ensure_swimmer_name(df)
    cycle = cycle_data(df).sort_values(["swimmerName", "time"]).reset_index(drop=True)
    dist_col = "distance (m)" if "distance (m)" in cycle.columns else "distance"
    names = cycle["swimmerName"].unique()
    n_swimmers = len(names)

    d_min = cycle[dist_col].min()
    d_max = cycle[dist_col].max()
    d_grid = np.linspace(d_min, d_max, n_interp)

    times = {}
    for name in names:
        grp = cycle[cycle["swimmerName"] == name].sort_values(dist_col)
        t_interp = np.interp(d_grid, grp[dist_col], grp["time"])
        times[name] = t_interp

    rank_at_d = []
    for i in range(n_interp):
        d_times = {name: times[name][i] for name in names}
        sorted_names = sorted(d_times, key=d_times.get)
        ranks = {name: idx + 1 for idx, name in enumerate(sorted_names)}
        rank_at_d.append(ranks)

    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.Set1(np.linspace(0, 1, n_swimmers))
    for idx, name in enumerate(names):
        ranks = [rank_at_d[i][name] for i in range(n_interp)]
        ax.plot(d_grid, ranks, marker="", label=name, color=colors[idx], linewidth=2)

    ax.set_xlabel(f"Distance ({'m' if dist_col == 'distance (m)' else 'm'})")
    ax.set_ylabel("Rank")
    ax.set_title("Swimmer rankings over distance (by elapsed time)")
    ax.invert_yaxis()
    ax.set_yticks(range(1, n_swimmers + 1))
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_rankings_over_time(
    df: pd.DataFrame,
    figsize: tuple = (10, 5),
    n_interp: int = 100,
) -> plt.Figure:
    df = ensure_swimmer_name(df)
    cycle = cycle_data(df).sort_values(["swimmerName", "time"]).reset_index(drop=True)
    dist_col = "distance (m)" if "distance (m)" in cycle.columns else "distance"
    names = cycle["swimmerName"].unique()
    n_swimmers = len(names)

    t_min = cycle["time"].min()
    t_max = cycle["time"].max()
    t_grid = np.linspace(t_min, t_max, n_interp)

    rankings = {}
    for name in names:
        grp = cycle[cycle["swimmerName"] == name].sort_values("time")
        dist_interp = np.interp(t_grid, grp["time"], grp[dist_col])
        rankings[name] = dist_interp

    rank_at_t = []
    for i in range(n_interp):
        dists = {name: rankings[name][i] for name in names}
        sorted_names = sorted(dists, key=dists.get, reverse=True)
        ranks = {name: idx + 1 for idx, name in enumerate(sorted_names)}
        rank_at_t.append(ranks)

    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.Set1(np.linspace(0, 1, n_swimmers))
    for idx, name in enumerate(names):
        ranks = [rank_at_t[i][name] for i in range(n_interp)]
        ax.plot(t_grid, ranks, marker="", label=name, color=colors[idx], linewidth=2)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Rank")
    ax.set_title("Swimmer rankings over time (by distance swum)")
    ax.invert_yaxis()
    ax.set_yticks(range(1, n_swimmers + 1))
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_lap_comparison(
    df: pd.DataFrame,
    metric: str = "speed",
    figsize: tuple = (10, 5),
) -> plt.Figure:
    cycle = cycle_data(df)
    if "lap" not in cycle.columns:
        cycle = assign_laps(cycle)
    if "lap" not in cycle.columns or cycle["lap"].nunique() < 2:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No lap data available", ha="center", va="center", transform=ax.transAxes)
        return fig
    if metric not in cycle.columns:
        metric = "speed"
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        x=cycle.index, y=metric, data=cycle,
        hue="lap", palette="Set2", ax=ax,
    )
    ax.set_xlabel("Cycle index")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} per cycle by lap")
    ax.legend(title="Lap")
    fig.tight_layout()
    return fig
