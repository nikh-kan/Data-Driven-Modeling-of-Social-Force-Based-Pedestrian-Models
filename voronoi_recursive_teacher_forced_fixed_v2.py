#!/usr/bin/env python3
from __future__ import annotations

"""
Script Name: voronoi_recursive_teacher_forced_fixed_v2.py
Description:
    Implements a recursive rollout validation test using closed-loop neighborhood tracking.
    For each simulation step, it computes agent interactions based on current predicted 
    positions. It extracts dynamic adjacencies via Voronoi spatial ridge tessellation 
    to calculate interactive forces. This evaluates model stability and uncovers 
    compounding error growth across multi-agent systems over time.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi

FPS = 16.0

BASE_TERMS = [
    "drive",
    "velocity",
    "alignment",
    "repulsion",
    "contact_repulsion",
    "helbing_repulsion",
    "phi",
    "rho_drive",
    "rho_velocity",
    "rho_alignment",
    "rho_repulsion",
    "rho_contact_repulsion",
    "rho_helbing_repulsion",
    "rho_phi",
]

# ==========================================
# Data Handlers & Spatial Scales
# ==========================================

def ensure_directory_exists(path: Path) -> Path:
    """Validates and creates missing path directory structures."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_filename_tag(text: object) -> str:
    """Cleans up text into an alphanumeric string safe for filenames."""
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(text))


def read_comment_header(file_path: str) -> List[str]:
    """Reads comment headers (#) at the beginning of data files."""
    headers = []
    with open(file_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("#"):
                break
            headers.append(line.strip())
    return headers


def infer_dataset_position_scale(headers: Sequence[str], raw_xy: Optional[np.ndarray] = None, default: float = 0.01) -> float:
    """
    Infers whether the spatial coordinate logs are in centimeters (0.01) or 
    meters (1.0) by inspecting file header strings and distribution metrics.
    """
    text = "\n".join(headers).lower()
    if "/cm" in text or " cm" in text or "centimeter" in text or "centimetre" in text:
        return 0.01
    if "/m" in text or " meter" in text or " metres" in text or " meters" in text:
        return 1.0
    if raw_xy is not None and raw_xy.size:
        arr = np.asarray(raw_xy, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            p95 = float(np.percentile(np.abs(arr), 95))
            p50 = float(np.percentile(np.abs(arr), 50))
            if p95 >= 50.0 or p50 >= 10.0:
                return 0.01
    return float(default)


def load_trajectory_dataset(file_path: str, position_scale: Optional[float] = None) -> pd.DataFrame:
    """Parses data columns, strips out invalid coordinates, and standardizes tracking units to meters."""
    raw = pd.read_csv(file_path, sep=r"\s+", comment="#", header=None, engine="python")
    if raw.shape[1] < 4:
        raise ValueError(f"Expected at least 4 columns in {file_path}, found {raw.shape[1]}")
    ncols = raw.shape[1]
    base_cols = ["id", "frame", "x", "y", "z"]
    cols = base_cols[: min(5, ncols)] + [f"extra_{i}" for i in range(1, max(0, ncols - 5) + 1)]
    raw = raw.iloc[:, : len(cols)].copy()
    raw.columns = cols
    for c in ["id", "frame", "x", "y"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=["id", "frame", "x", "y"]).copy()
    raw["id"] = raw["id"].astype(int)
    raw["frame"] = raw["frame"].astype(int)

    headers = read_comment_header(file_path)
    if position_scale is None:
        position_scale = infer_dataset_position_scale(headers, raw[["x", "y"]].to_numpy(dtype=float), default=0.01)
    raw["x"] = raw["x"] * float(position_scale)
    raw["y"] = raw["y"] * float(position_scale)
    return raw.sort_values(["id", "frame"]).reset_index(drop=True)


def compute_agent_velocities(df: pd.DataFrame) -> pd.DataFrame:
    """Estimates smoothed components of instantaneous tracking velocities across frames."""
    out = df.copy()
    out["vx"] = np.nan
    out["vy"] = np.nan
    for pid, g in out.groupby("id", sort=False):
        g = g.sort_values("frame")
        idx = g.index.to_numpy()
        pos = g[["x", "y"]].to_numpy(dtype=float)
        frames = g["frame"].to_numpy(dtype=int)
        if len(g) < 7:
            continue
        for i in range(3, len(g) - 3):
            dt = (frames[i + 3] - frames[i - 3]) / FPS
            if dt <= 0:
                continue
            dp = pos[i + 3] - pos[i - 3]
            out.loc[idx[i], ["vx", "vy"]] = dp / dt
    out = out.dropna(subset=["vx", "vy"]).reset_index(drop=True)
    out["speed"] = np.hypot(out["vx"], out["vy"])
    return out


def get_longest_contiguous_segment(track_df: pd.DataFrame) -> pd.DataFrame:
    """Filters track files to extract the longest sequence of consecutive frames."""
    if len(track_df) == 0:
        return track_df.copy()
    track_df = track_df.sort_values("frame").reset_index(drop=True)
    frames = track_df["frame"].to_numpy(dtype=int)
    best_start = 0
    best_len = 1
    start = 0
    for i in range(1, len(track_df)):
        if frames[i] != frames[i - 1] + 1:
            seg_len = i - start
            if seg_len > best_len:
                best_len = seg_len
                best_start = start
            start = i
    seg_len = len(track_df) - start
    if seg_len > best_len:
        best_len = seg_len
        best_start = start
    return track_df.iloc[best_start:best_start + best_len].copy().reset_index(drop=True)


def cardinalize_vector_direction(vec) -> np.ndarray:
    """Snaps a 2D orientation vector onto principal cardinal/diagonal paths."""
    vec = np.asarray(vec, dtype=float)
    n = np.linalg.norm(vec)
    if n < 1e-12 or not np.all(np.isfinite(vec)):
        return np.array([1.0, 0.0], dtype=float)
    dx, dy = float(vec[0]), float(vec[1])
    adx, ady = abs(dx), abs(dy)
    if adx >= 1.25 * ady:
        return np.array([np.sign(dx) if dx != 0 else 1.0, 0.0], dtype=float)
    if ady >= 1.25 * adx:
        return np.array([0.0, np.sign(dy) if dy != 0 else 1.0], dtype=float)
    return vec / n


def estimate_goal_from_track(track_df: pd.DataFrame) -> np.ndarray:
    """Estimates the general direction of an agent's destination goal."""
    pos = track_df[["x", "y"]].to_numpy(dtype=float)
    vel = track_df[["vx", "vy"]].to_numpy(dtype=float) if {"vx", "vy"}.issubset(track_df.columns) else None
    if len(pos) == 0:
        return np.array([1.0, 0.0], dtype=float)
    k = max(1, int(round(0.15 * len(pos))))
    start = np.nanmedian(pos[:k], axis=0)
    end = np.nanmedian(pos[-k:], axis=0)
    disp = end - start
    if not np.all(np.isfinite(disp)) or np.linalg.norm(disp) < 1e-8:
        if vel is not None and np.any(np.isfinite(vel)):
            vmean = np.nanmean(vel, axis=0)
            if np.linalg.norm(vmean) > 1e-8 and np.all(np.isfinite(vmean)):
                disp = vmean
            else:
                disp = np.array([1.0, 0.0], dtype=float)
        else:
            disp = np.array([1.0, 0.0], dtype=float)
    return cardinalize_vector_direction(disp)


def load_model_coefficients(coef_csv: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Loads configuration parameter weights for the models from a CSV file."""
    coef_df = pd.read_csv(coef_csv)
    if "model_name" not in coef_df.columns:
        raise ValueError("Coefficient CSV must contain a 'model_name' column.")
    coef_df = coef_df.set_index("model_name").fillna(0.0)
    if "learned" not in coef_df.index or "sfm" not in coef_df.index:
        raise ValueError("Coefficient CSV must contain rows named 'learned' and 'sfm'.")
    learned = {k: float(coef_df.loc["learned"].get(k, 0.0)) for k in BASE_TERMS}
    sfm = {k: float(coef_df.loc["sfm"].get(k, 0.0)) for k in BASE_TERMS}
    return learned, sfm

# ==========================================
# Dynamic Adjacency & Interaction Metrics
# ==========================================

def compute_voronoi_neighborhood_graph(points: np.ndarray) -> Dict[int, List[int]]:
    """
    Computes a topological adjacency map where agents are connected if they 
    share a Voronoi ridge interface. Falls back to a complete graph if triangulation fails.
    
    Parameters:
        points (np.ndarray): Shape (N, 2) matrix containing current agent positions.
    Returns:
        Dict[int, List[int]]: Index mapping of adjacency lists for each agent.
    """
    n = len(points)
    if n < 4:
        return {i: [j for j in range(n) if j != i] for i in range(n)}
    try:
        vor = Voronoi(points)
    except Exception:
        return {i: [j for j in range(n) if j != i] for i in range(n)}

    neigh = {i: set() for i in range(n)}
    for i, j in vor.ridge_points:
        i = int(i)
        j = int(j)
        neigh[i].add(j)
        neigh[j].add(i)
    return {k: sorted(v) for k, v in neigh.items()}


def compute_social_interaction_terms(
    ego_pos: np.ndarray, ego_vel: np.ndarray,
    neighbor_pos: np.ndarray, neighbor_vel: np.ndarray,
    goal_vec: np.ndarray, body_radius: float = 0.18,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Computes steering force terms using dynamically updated relative coordinates 
    rather than historical data.
    """
    drive = goal_vec - ego_vel
    velocity = -ego_vel
    speed_i = np.linalg.norm(ego_vel)
    vhat_ego = ego_vel / max(speed_i, 1e-9)

    alignment = np.zeros(2, dtype=float)
    if len(neighbor_vel):
        arr = []
        for v in neighbor_vel:
            nv = np.linalg.norm(v)
            if nv > 1e-9:
                arr.append(v / nv)
        if len(arr):
            alignment = np.mean(arr, axis=0) - vhat_ego

    contact_repulsion = np.zeros(2, dtype=float)
    helbing_repulsion = np.zeros(2, dtype=float)
    for p in neighbor_pos:
        r = ego_pos - p
        d = np.linalg.norm(r)
        if d < 1e-9:
            continue
        e = r / d
        gap = d - 2.0 * body_radius
        if gap <= 0:
            contact_repulsion += 10.0 * (-gap) * e
        helbing_repulsion += np.exp(-gap / 0.35) * e
    repulsion = contact_repulsion + helbing_repulsion

    phi = 0.0
    if len(neighbor_pos):
        vals = []
        for p, v in zip(neighbor_pos, neighbor_vel):
            r = ego_pos - p
            d = np.linalg.norm(r)
            if d < 1e-9:
                continue
            e = r / d
            vals.append(np.dot(ego_vel - v, e))
        if len(vals):
            phi = 1.5 * float(np.mean(vals))

    rho = float(len(neighbor_pos) / (np.pi * 1.0**2))

    terms = {
        "drive": drive, "velocity": velocity, "alignment": alignment,
        "repulsion": repulsion, "contact_repulsion": contact_repulsion,
        "helbing_repulsion": helbing_repulsion, "phi": np.array([phi, phi], dtype=float),
        "rho_drive": rho * drive, "rho_velocity": rho * velocity,
        "rho_alignment": rho * alignment, "rho_repulsion": rho * repulsion,
        "rho_contact_repulsion": rho * contact_repulsion,
        "rho_helbing_repulsion": rho * helbing_repulsion,
        "rho_phi": np.array([rho * phi, rho * phi], dtype=float),
    }
    return terms, rho


def apply_model_coefficients(terms: Dict[str, np.ndarray], coef: Dict[str, float]) -> np.ndarray:
    """Applies weight parameters to interactive force terms."""
    a = np.zeros(2, dtype=float)
    for term in BASE_TERMS:
        a += float(coef.get(term, 0.0)) * np.asarray(terms.get(term, np.zeros(2, dtype=float)), dtype=float)
    return a

# ==========================================
# Rollout Validation Engines
# ==========================================

def execute_recursive_rollout(
    track_df: pd.DataFrame, run_df: pd.DataFrame,
    coef: Dict[str, float], step_frames: int,
    horizon_frames: int, body_radius: float = 0.18,
) -> Optional[dict]:
    """
    Simulates pedestrian trajectories forward in time. Adjacencies are updated 
    dynamically at each step using current predicted coordinates.
    
    Parameters:
        track_df (pd.DataFrame): Target agent ground truth track data snippet.
        run_df (pd.DataFrame): Global coordinate tracking frame logs.
        coef (dict): Model parameter properties.
    Returns:
        dict, optional: Projected paths tracking position vectors, velocity vectors, and crowd density.
    """
    n_steps = horizon_frames // step_frames
    dt = step_frames / FPS
    if len(track_df) < n_steps + 1:
        return None

    start_frame = int(track_df.iloc[0]["frame"])
    ego_id = int(track_df.iloc[0]["id"])

    x = float(track_df.iloc[0]["x"])
    y = float(track_df.iloc[0]["y"])
    vx = float(track_df.iloc[0]["vx"])
    vy = float(track_df.iloc[0]["vy"])

    goal = np.array([
        float(track_df.iloc[-1]["x"] - track_df.iloc[0]["x"]),
        float(track_df.iloc[-1]["y"] - track_df.iloc[0]["y"]),
    ], dtype=float)
    ng = np.linalg.norm(goal)
    goal = goal / ng if ng > 1e-9 else np.array([1.0, 0.0], dtype=float)

    pred_xy = [np.array([x, y], dtype=float)]
    pred_v = [np.array([vx, vy], dtype=float)]
    rho_hist = []

    for step in range(n_steps):
        fr = start_frame + step * step_frames
        frame_df = run_df[run_df["frame"] == fr].copy()
        frame_df = frame_df[np.isfinite(frame_df["vx"]) & np.isfinite(frame_df["vy"])].copy()
        if len(frame_df) == 0:
            break

        pts = frame_df[["x", "y"]].to_numpy(dtype=float)
        ids = frame_df["id"].astype(int).tolist()
        if ego_id not in ids:
            break

        idx = ids.index(ego_id)
        
        # Insert current predicted coordinate state positions to evaluate updated neighbors
        pts[idx] = [x, y]
        
        neigh_map = compute_voronoi_neighborhood_graph(pts)
        neigh_idx = neigh_map.get(idx, [])

        neigh_pos, neigh_vel = [], []
        for j in neigh_idx:
            rr = frame_df.iloc[j]
            neigh_pos.append([float(rr["x"]), float(rr["y"])])
            neigh_vel.append([float(rr["vx"]), float(rr["vy"])])

        neigh_pos = np.asarray(neigh_pos, dtype=float)
        neigh_vel = np.asarray(neigh_vel, dtype=float)

        terms, rho = compute_social_interaction_terms(
            np.array([x, y], dtype=float), np.array([vx, vy], dtype=float),
            neigh_pos, neigh_vel, goal, body_radius=body_radius,
        )

        a = apply_model_coefficients(terms, coef)
        vx = vx + a[0] * dt
        vy = vy + a[1] * dt
        x = x + vx * dt
        y = y + vy * dt

        pred_xy.append(np.array([x, y], dtype=float))
        pred_v.append(np.array([vx, vy], dtype=float))
        rho_hist.append(rho)

    return {"xy": np.vstack(pred_xy), "v": np.vstack(pred_v), "rho": rho_hist}


def compute_coordinate_mse(pred: np.ndarray, gt: np.ndarray) -> float:
    """Calculates Mean Squared Error (MSE) between simulated and true coordinates."""
    n = min(len(pred), len(gt))
    if n == 0: return np.nan
    return float(np.mean(np.sum((pred[:n] - gt[:n]) ** 2, axis=1)))


def compute_heading_error(pred_v: np.ndarray, gt_v: np.ndarray) -> float:
    """Calculates mean heading direction discrepancy error metrics."""
    n = min(len(pred_v), len(gt_v))
    if n == 0: return np.nan
    p = np.arctan2(pred_v[:n, 1], pred_v[:n, 0])
    g = np.arctan2(gt_v[:n, 1], gt_v[:n, 0])
    d = np.arctan2(np.sin(p - g), np.cos(p - g))
    return float(np.mean(np.abs(d)))


def plot_trajectory_case(gt_xy, learned_xy, sfm_xy, out_path, title):
    """Generates trajectory validation charts comparing tracking pathways."""
    all_pts = np.vstack([gt_xy, learned_xy, sfm_xy])
    xmin, ymin = np.min(all_pts, axis=0)
    xmax, ymax = np.max(all_pts, axis=0)
    dx = xmax - xmin
    dy = ymax - ymin
    padx = 0.10 * max(dx, 1.0)
    pady = 0.10 * max(dy, 1.0)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], color="black", linewidth=3, label="Actual")
    ax.plot(learned_xy[:, 0], learned_xy[:, 1], linestyle="--", linewidth=2.5, label="Learned")
    ax.plot(sfm_xy[:, 0], sfm_xy[:, 1], linestyle=":", linewidth=3, label="SFM")
    ax.scatter(gt_xy[0, 0], gt_xy[0, 1], s=30, color="black")
    ax.set_xlim(xmin - padx, xmax + padx)
    ax.set_ylim(ymin - pady, ymax + pady)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-csv", required=True)
    parser.add_argument("--coef-csv", required=True)
    parser.add_argument("--out-dir", default="results_voronoi_recursive")
    parser.add_argument("--step-frames", type=int, default=6)
    parser.add_argument("--horizons", default="18,24,30")
    parser.add_argument("--n-runs", type=int, default=5)
    parser.add_argument("--n-agents", type=int, default=5)
    parser.add_argument("--body-radius", type=float, default=0.18)
    args = parser.parse_args()

    out_dir = ensure_directory_exists(Path(args.out_dir))
    plot_dir = ensure_directory_exists(out_dir / "plots")

    df = pd.read_csv(args.features_csv)
    learned_coef, sfm_coef = load_model_coefficients(args.coef_csv)

    horizons = sorted([int(x) for x in args.horizons.split(",") if str(x).strip()])
    run_names = sorted(df["run_name"].astype(str).unique().tolist())[: args.n_runs]

    rows = []

    for run_name in run_names:
        run_df = df[df["run_name"].astype(str) == run_name].copy()
        stats = run_df.groupby("id").size().reset_index(name="n").sort_values("n")
        agent_ids = stats["id"].head(args.n_agents).astype(int).tolist()

        print(f"\n[run] {run_name} | agents: {agent_ids}")

        for aid in agent_ids:
            track = run_df[run_df["id"] == aid].copy().sort_values("frame").reset_index(drop=True)
            if len(track) < 40:
                continue

            for H in horizons:
                learned = execute_recursive_rollout(track, run_df, learned_coef, args.step_frames, H, body_radius=args.body_radius)
                sfm = execute_recursive_rollout(track, run_df, sfm_coef, args.step_frames, H, body_radius=args.body_radius)
                if learned is None or sfm is None:
                    continue

                n_steps = H // args.step_frames
                frames = [int(track.iloc[0]["frame"] + i * args.step_frames) for i in range(n_steps + 1)]
                gt_track = track[track["frame"].isin(frames)].sort_values("frame").reset_index(drop=True)
                if len(gt_track) < n_steps + 1:
                    continue

                gt_xy = gt_track[["x", "y"]].to_numpy(dtype=float)
                gt_v = gt_track[["vx", "vy"]].to_numpy(dtype=float)

                n = min(len(gt_xy), len(learned["xy"]), len(sfm["xy"]))
                gt_xy = gt_xy[:n]
                gt_v = gt_v[:n]
                lxy = learned["xy"][:n]
                sxy = sfm["xy"][:n]
                lv = learned["v"][:n]
                sv = sfm["v"][:n]

                lmse = compute_coordinate_mse(lxy, gt_xy)
                smse = compute_coordinate_mse(sxy, gt_xy)
                lhead = compute_heading_error(lv, gt_v)
                shead = compute_heading_error(sv, gt_v)
                rho = np.asarray(learned["rho"], dtype=float)

                rows.append({
                    "run_name": run_name, "agent_id": aid, "horizon_frames": H,
                    "learned_mse": lmse, "sfm_mse": smse,
                    "learned_heading_error": lhead, "sfm_heading_error": shead,
                    "rho_mean": float(np.mean(rho)) if len(rho) else np.nan,
                    "rho_min": float(np.min(rho)) if len(rho) else np.nan,
                    "rho_max": float(np.max(rho)) if len(rho) else np.nan,
                })

                title = (f"{run_name} | agent {aid} | H={H} frames\n"
                         f"learned MSE={lmse:.4g} | SFM MSE={smse:.4g} | rho mean={np.mean(rho) if len(rho) else np.nan:.3f}")

                out_plot = plot_dir / f"{sanitize_filename_tag(run_name)}_agent_{aid}_H{H}.png"
                plot_trajectory_case(gt_xy, lxy, sxy, out_plot, title)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "recursive_voronoi_metrics.csv", index=False)

    if len(metrics):
        summary = metrics.groupby("horizon_frames", as_index=False).agg({
            "learned_mse": "mean", "sfm_mse": "mean",
            "learned_heading_error": "mean", "sfm_heading_error": "mean", "rho_mean": "mean",
        })
        summary.to_csv(out_dir / "recursive_voronoi_summary.csv", index=False)
    print("\nSaved recursive simulation results to:", out_dir)

if __name__ == "__main__":
    main()