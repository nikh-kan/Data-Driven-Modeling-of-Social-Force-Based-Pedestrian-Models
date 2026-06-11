#!/usr/bin/env python3
from __future__ import annotations

"""
Script Name: validate_model2.py
Description:
    Performs multi-step, recursive 'ego-rollout' simulations for specified target 
    agents within a pedestrian trajectory dataset. For each simulation step, the 
    script extracts background neighbor states from ground-truth data, builds local 
    Voronoi neighborhood graphs, and computes social force interaction terms. It then 
    forecasts the future path of the target agent over various horizons using either 
    a sparse learned model or a classical Social Force Model (SFM). 
    
    The resulting trajectories are evaluated against actual ground truth using metrics 
    such as Position Mean Squared Error (MSE), Heading Errors, Path Straightness, 
    Mean Acceleration, Jerk, and Collision Rates.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

# Frame-rate of the recorded trajectory datasets
FPS = 16.0

# System feature library terms for matching models and coefficient profiles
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
# Helpers & Kinematic Core Functions
# ==========================================

def ensure_directory_exists(path: Path) -> Path:
    """
    Validates the presence of a directory path on the filesystem, 
    automatically creating missing parent directories if necessary.
    
    Parameters:
        path (Path): The target filesystem path directory.
    Returns:
        Path: The confirmed existing directory path.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_filename_tag(text: object) -> str:
    """
    Filters and cleans arbitrary objects/strings to ensure safe compatibility 
    with filesystem string formats by keeping only alphanumeric characters, 
    hyphens, and underscores.
    
    Parameters:
        text (object): Input text or object descriptor to sanitize.
    Returns:
        str: A sanitized string safe for output filenames.
    """
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(text))


def normalize_coordinate_vector(vec, fallback=None) -> np.ndarray:
    """
    Converts an input sequence into a normalized 2D directional unit vector. 
    Handles zero-length arrays and infinite spatial coordinates by returning a 
    safe fallback vector.
    
    Parameters:
        vec (array-like): Input directional or speed vector.
        fallback (array-like, optional): Default orientation vector if normalization fails.
    Returns:
        np.ndarray: A 2D normalized unit vector [ux, uy].
    """
    vec = np.asarray(vec, dtype=float)
    if vec.shape[0] < 2 or not np.all(np.isfinite(vec[:2])):
        return np.array([1.0, 0.0], dtype=float) if fallback is None else np.asarray(fallback, dtype=float)
    n = np.linalg.norm(vec[:2])
    if n < 1e-12:
        return np.array([1.0, 0.0], dtype=float) if fallback is None else np.asarray(fallback, dtype=float)
    return vec[:2] / n


def load_trajectory_dataset(file_path: str, position_scale: float = 1.0) -> pd.DataFrame:
    """
    Reads a raw text or comma-separated trajectory data file containing agent logs, 
    parses column fields, maps scale transformations, and sorts entries into chronologically 
    ordered tracking segments.
    
    Parameters:
        file_path (str): File path to the trajectory data.
        position_scale (float): Scaling factor to adjust coordinate measurements.
    Returns:
        pd.DataFrame: Structured, clean trajectory tracking dataframe.
    """
    raw = pd.read_csv(file_path, sep=r",|\s+", comment="#", header=None, engine="python")
    if raw.shape[1] < 4:
        raise ValueError(f"Expected at least 4 columns in {file_path}, found {raw.shape[1]}")
    
    cols = ["id", "frame", "x", "y"] + [f"extra_{i}" for i in range(raw.shape[1] - 4)]
    raw.columns = cols
    
    for c in ["id", "frame", "x", "y"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    
    raw = raw.dropna(subset=["id", "frame", "x", "y"]).copy()
    raw["id"] = raw["id"].astype(int)
    raw["frame"] = raw["frame"].astype(int)
    
    # Apply position scaling conversion
    raw["x"] = raw["x"] * float(position_scale) / 100
    raw["y"] = raw["y"] * float(position_scale) / 100
    return raw.sort_values(["id", "frame"]).reset_index(drop=True)


def compute_agent_velocities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimates instantaneous agent velocities utilizing a 6-frame centered 
    difference window (t-3 to t+3) to smooth out numerical tracking noise.
    
    Parameters:
        df (pd.DataFrame): Track dataframe containing standard positioning history.
    Returns:
        pd.DataFrame: Dataframe filtered to include valid calculated velocity components ('vx', 'vy').
    """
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

    return out.dropna(subset=["vx", "vy"]).reset_index(drop=True)


def cardinalize_vector_direction(vec) -> np.ndarray:
    """
    Snaps an unconstrained directional orientation vector onto principal cardinal 
    axes or diagonal paths if it prominently exceeds thresholds along an axis.
    
    Parameters:
        vec (array-like): Input directional 2D vector.
    Returns:
        np.ndarray: Snapped directional vector or unitized vector.
    """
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
    """
    Infers the primary destination goal direction of a pedestrian by calculating the 
    median displacement vector between its initial tracking window and final tracking window.
    
    Parameters:
        track_df (pd.DataFrame): Coordinate history profile of a single agent track.
    Returns:
        np.ndarray: Slotted cardinal or diagonal unit vector towards target path goal.
    """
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
    """
    Loads empirical force parameters from a designated coefficients configuration map 
    and segregates the parameters into separate 'learned' and 'sfm' model containers.
    
    Parameters:
        coef_csv (str): Configuration path map containing target system parameters.
    Returns:
        Tuple[dict, dict]: Coefficient mapping records for both learned and SFM rules.
    """
    coef_df = pd.read_csv(coef_csv)
    if "model_name" not in coef_df.columns:
        raise ValueError("Coefficient CSV must contain a 'model_name' column.")
    coef_df = coef_df.set_index("model_name").fillna(0.0)
    if "learned" not in coef_df.index or "sfm" not in coef_df.index:
        raise ValueError("Coefficient CSV must contain rows named 'learned' and 'sfm'.")
    learned = {k: float(coef_df.loc["learned"].get(k, 0.0)) for k in BASE_TERMS}
    sfm = {k: float(coef_df.loc["sfm"].get(k, 0.0)) for k in BASE_TERMS}
    return learned, sfm


def get_voronoi_neighbors(pos: np.ndarray, ego_idx: int) -> List[int]:
    """
    Extracts the local topology of an agent utilizing a Delaunay triangulation 
    graph to gather spatial neighbors sharing adjacent Voronoi boundaries.
    
    Parameters:
        pos (np.ndarray): Spatial coordinates of all tracking agents in the current frame.
        ego_idx (int): Structural matrix index corresponding to the target validation agent.
    Returns:
        List[int]: Index references pointing to confirmed spatial neighbor locations.
    """
    n_points = len(pos)
    if n_points < 4:
        return [i for i in range(n_points) if i != ego_idx]
    
    try:
        tri = Delaunay(pos)
        indptr, indices = tri.vertex_neighbor_vertices
        neighbors = indices[indptr[ego_idx]:indptr[ego_idx+1]].tolist()
        return neighbors
    except Exception:
        return [i for i in range(n_points) if i != ego_idx]


def compute_social_features(
    p_i: np.ndarray, v_i: np.ndarray, goal: np.ndarray,
    neigh_pos: List[np.ndarray], neigh_vel: List[np.ndarray],
    density_radius: float, body_radius: float,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Computes mathematical social force terms, including navigation drive, 
    repulsion dynamics, velocity alignment behaviors, and local pedestrian crowd density.
    
    Parameters:
        p_i, v_i (np.ndarray): Position and velocity vectors of the ego agent.
        goal (np.ndarray): Target objective orientation path vector.
        neigh_pos, neigh_vel (List[np.ndarray]): State arrays of nearby crowd obstacles.
        density_radius (float): Spatial distance constraint for density evaluation.
        body_radius (float): Pedestrian boundary structural envelope.
    Returns:
        Tuple[dict, float]: Structured dictionary containing feature force metrics and crowd density scalar.
    """
    drive = goal - v_i
    velocity_term = -v_i
    speed_i = np.linalg.norm(v_i)
    vhat_i = normalize_coordinate_vector(v_i) if speed_i > 1e-12 else np.zeros(2, dtype=float)

    if len(neigh_pos) == 0 or speed_i < 1e-12:
        alignment = np.zeros(2, dtype=float)
    else:
        neigh_vhats = [normalize_coordinate_vector(v_j) for v_j in neigh_vel if np.linalg.norm(v_j) > 1e-12]
        alignment = (np.mean(neigh_vhats, axis=0) - vhat_i) if len(neigh_vhats) else np.zeros(2, dtype=float)

    contact_repulsion = np.zeros(2, dtype=float)
    helbing_repulsion = np.zeros(2, dtype=float)
    
    for p_j in neigh_pos:
        r_ij = p_i - p_j
        d = np.linalg.norm(r_ij)
        if d < 1e-12 or not np.isfinite(d):
            continue
        e_ij = r_ij / d
        gap = d - 2.0 * body_radius
        if gap <= 0:
            contact_repulsion += 10.0 * (-gap) * e_ij
        helbing_repulsion += 1.0 * np.exp((-gap) / max(0.35, 1e-9)) * e_ij

    repulsion = contact_repulsion + helbing_repulsion

    phi = 0.0
    if len(neigh_pos):
        vals = []
        for p_j, v_j in zip(neigh_pos, neigh_vel):
            r_ij = p_i - p_j
            d = np.linalg.norm(r_ij)
            if d < 1e-12 or not np.isfinite(d):
                continue
            e_ij = r_ij / d
            vals.append(float(np.dot(v_i - v_j, e_ij)))
        if vals:
            phi = 1.5 * float(np.mean(vals))

    rho = 0.0
    N = len(neigh_pos)
    if N > 0:
        area = max(np.pi * (float(density_radius) ** 2), 1e-9)
        rho = float(N / area)

    terms = {
        "drive": drive, "velocity": velocity_term, "alignment": alignment,
        "repulsion": repulsion, "contact_repulsion": contact_repulsion,
        "helbing_repulsion": helbing_repulsion, "phi": np.array([phi, phi], dtype=float),
        "rho_drive": rho * drive, "rho_velocity": rho * velocity_term,
        "rho_alignment": rho * alignment, "rho_repulsion": rho * repulsion,
        "rho_contact_repulsion": rho * contact_repulsion,
        "rho_helbing_repulsion": rho * helbing_repulsion,
        "rho_phi": np.array([rho * phi, rho * phi], dtype=float),
    }
    return terms, rho


def apply_model_from_terms(terms: Dict[str, np.ndarray], coef: Dict[str, float]) -> np.ndarray:
    """
    Computes the predicted acceleration vector by applying a linear combination 
    of system model coefficients to the extracted social force terms.
    
    Parameters:
        terms (dict): Force vectors calculated from current environment structure.
        coef (dict): Model specific coefficient parameter profile.
    Returns:
        np.ndarray: Predicted acceleration output vector.
    """
    a = np.zeros(2, dtype=float)
    for term in BASE_TERMS:
        c = float(coef.get(term, 0.0))
        if not np.isfinite(c) or c == 0.0:
            continue
        vec = terms.get(term, np.zeros(2, dtype=float))
        a += c * np.asarray(vec, dtype=float)
    return a

# ==========================================
# Recursive Ego Rollout Logic
# ==========================================

def simulate_ego_rollout_with_gt_neighbors(
    target_aid: int, run_df: pd.DataFrame, start_frame: int,
    coef: Dict[str, float], step_frames: int, n_steps: int,
    density_radius: float, body_radius: float,
) -> Dict[str, np.ndarray]:
    """
    Recursively rolls forward the kinematic state equations for a single target agent 
    while extracting background neighbor states from actual ground truth trajectories.
    
    Parameters:
        target_aid (int): The target agent tracking identity number.
        run_df (pd.DataFrame): Global coordinate master workspace tracker.
        start_frame (int): Frame index initialization milestone.
        coef (dict): Weight map profiles guiding steering response behavior.
        step_frames (int): Length of evaluation jump transitions.
        n_steps (int): Total macro simulation iteration steps.
    Returns:
        Dict[str, np.ndarray]: Track profiles of projected state vectors (position, velocity, density).
    """
    ego_gt = run_df[(run_df["id"] == target_aid) & (run_df["frame"] == start_frame)]
    if len(ego_gt) == 0:
        raise ValueError(f"Target agent {target_aid} missing GT at start frame {start_frame}")
    
    ego_gt_row = ego_gt.iloc[0]
    p_i = np.array([ego_gt_row["x"], ego_gt_row["y"]], dtype=float)
    v_i = np.array([ego_gt_row["vx"], ego_gt_row["vy"]], dtype=float)
    goal = np.array([ego_gt_row["goalx"], ego_gt_row["goaly"]], dtype=float)
    
    dt = float(step_frames) / FPS

    hist_p = [p_i.copy()]
    hist_v = [v_i.copy()]
    hist_a = []
    hist_rho = []
    hist_collision = []

    for step in range(n_steps):
        current_frame = start_frame + step * step_frames
        frame_df = run_df[run_df["frame"] == current_frame]
        
        if len(frame_df) == 0:
            break
            
        pos_list, vel_list = [], []
        ego_idx = -1
        
        for idx, row in enumerate(frame_df.itertuples()):
            if row.id == target_aid:
                pos_list.append(p_i.copy())
                vel_list.append(v_i.copy())
                ego_idx = idx
            else:
                pos_list.append(np.array([row.x, row.y], dtype=float))
                vel_list.append(np.array([row.vx, row.vy], dtype=float))
                
        if ego_idx == -1:
            pos_list.append(p_i.copy())
            vel_list.append(v_i.copy())
            ego_idx = len(pos_list) - 1

        all_pos = np.array(pos_list)
        all_vel = np.array(vel_list)

        neigh_indices = get_voronoi_neighbors(all_pos, ego_idx)
        neigh_pos = [all_pos[j] for j in neigh_indices]
        neigh_vel = [all_vel[j] for j in neigh_indices]

        # Collision Check Logic
        collision_stepped = 0
        for p_j in neigh_pos:
            d = np.linalg.norm(p_i - p_j)
            if d >= 1e-12 and np.isfinite(d):
                if d - 2.0 * body_radius <= 0:
                    collision_stepped = 1
                    break
        hist_collision.append(collision_stepped)

        terms, rho = compute_social_features(p_i, v_i, goal, neigh_pos, neigh_vel, density_radius, body_radius)
        a = apply_model_from_terms(terms, coef)
        
        hist_a.append(a.copy())
        
        v_i = v_i + a * dt
        p_i = p_i + v_i * dt
        
        hist_p.append(p_i.copy())
        hist_v.append(v_i.copy())
        hist_rho.append(rho)

    return {
        "pos": np.array(hist_p),
        "vel": np.array(hist_v),
        "a": np.array(hist_a),
        "rho": np.array(hist_rho),
        "collisions": np.array(hist_collision)
    }

# ==========================================
# Evaluation & Metrics
# ==========================================

def compute_coordinate_mse(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Computes the Mean Squared Error (MSE) between simulated position trajectories 
    and ground truth.
    """
    n = min(len(pred), len(gt))
    if n == 0: return float("nan")
    return float(np.mean(np.sum((pred[:n] - gt[:n]) ** 2, axis=1)))


def compute_angular_heading_error(pred_v: np.ndarray, gt_v: np.ndarray) -> float:
    """
    Calculates the average absolute angular tracking error between projected 
    velocity vectors and ground truth paths.
    """
    n = min(len(pred_v), len(gt_v))
    if n == 0: return float("nan")
    diff = np.arctan2(np.sin(np.arctan2(pred_v[:n, 1], pred_v[:n, 0]) - np.arctan2(gt_v[:n, 1], gt_v[:n, 0])), 
                      np.cos(np.arctan2(pred_v[:n, 1], pred_v[:n, 0]) - np.arctan2(gt_v[:n, 1], gt_v[:n, 0])))
    return float(np.mean(np.abs(diff)))


def evaluate_rollout(
    target_aid: int, run_df: pd.DataFrame, start_frame: int,
    step_frames: int, n_steps: int, pred_data: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """
    Aggregates validation metrics comparing projected path properties against 
    ground-truth trajectory performance profiles.
    
    Parameters:
        target_aid (int): Target tracking agent ID.
        run_df (pd.DataFrame): Dataframe containing the global tracking records.
        start_frame (int): Frame index initiating current check.
        step_frames (int): Target cadence interval.
        n_steps (int): Total evaluation steps executed.
        pred_data (dict): Kinematic outputs tracking predicted status arrays.
    Returns:
        Dict[str, float]: Metric records tracking MSE, straightness, and force profiles.
    """
    compare_frames = [start_frame + i * step_frames for i in range(n_steps + 1)]
    gt_df = run_df[(run_df["id"] == target_aid) & (run_df["frame"].isin(compare_frames))].copy().sort_values("frame").reset_index(drop=True)
    
    n_avail = min(len(pred_data["pos"]), len(gt_df))
    if n_avail < 2:
        return {
            "position_mse": np.nan, "velocity_mse": np.nan, "heading_error": np.nan, 
            "rho_mean": np.nan, "collision_rate": np.nan, "path_length": np.nan, 
            "straightness": np.nan, "mean_accel": np.nan, "mean_jerk": np.nan
        }

    gt_pos = gt_df[["x", "y"]].to_numpy(dtype=float)[:n_avail]
    gt_vel = gt_df[["vx", "vy"]].to_numpy(dtype=float)[:n_avail]
    
    pred_pos = pred_data["pos"][:n_avail]
    pred_vel = pred_data["vel"][:n_avail]
    pred_a = pred_data["a"][:n_avail-1] if len(pred_data["a"]) else np.zeros((1, 2))
    rho_vals = pred_data["rho"][:n_avail-1] if len(pred_data["rho"]) else [0.0]
    collision_slice = pred_data["collisions"][:n_avail-1] if len(pred_data["collisions"]) else [0]
    
    dt_macro = float(step_frames) / FPS

    col_rate = float(np.mean(collision_slice) * 100.0)
    path_len = float(np.sum(np.linalg.norm(np.diff(pred_pos, axis=0), axis=1)))
    displacement = float(np.linalg.norm(pred_pos[-1] - pred_pos[0]))
    straightness = displacement / path_len if path_len > 1e-9 else 1.0
    mean_accel = float(np.mean(np.linalg.norm(pred_a, axis=1)))
    mean_jerk = float(np.mean(np.linalg.norm(np.diff(pred_a, axis=0) / dt_macro, axis=1))) if len(pred_a) > 1 else 0.0

    return {
        "position_mse": compute_coordinate_mse(pred_pos, gt_pos),
        "velocity_mse": compute_coordinate_mse(pred_vel, gt_vel),
        "heading_error": compute_angular_heading_error(pred_vel, gt_vel),
        "rho_mean": float(np.mean(rho_vals)),
        "collision_rate": col_rate,
        "path_length": path_len,
        "straightness": straightness,
        "mean_accel": mean_accel,
        "mean_jerk": mean_jerk
    }


def plot_ego_rollout_comparison(
    run_name: str, target_aid: int, start_frame: int, horizon_frames: int, step_frames: int,
    gt_pos: np.ndarray, learned_pos: np.ndarray, sfm_pos: np.ndarray,
    gt_vel: np.ndarray, learned_vel: np.ndarray, sfm_vel: np.ndarray,
    learned_rho: np.ndarray, sfm_rho: np.ndarray,
    m_learned: Dict[str, float], m_sfm: Dict[str, float], out_path: Path
):
    """
    Generates a 3-panel visualization dashboard showing spatial trajectories, 
    speed profiles, and local Voronoi crowd densities over time.
    """
    fig = plt.figure(figsize=(20, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1])
    ax_traj = fig.add_subplot(gs[0])
    ax_vel = fig.add_subplot(gs[1])
    ax_rho = fig.add_subplot(gs[2])
    
    dt = float(step_frames) / FPS

    # Panel 1: Trajectory
    ax_traj.plot(gt_pos[:, 0], gt_pos[:, 1], color="black", linewidth=2.5, label="Actual path")
    ax_traj.scatter(gt_pos[0, 0], gt_pos[0, 1], color="black", s=60, zorder=5, label="Start")
    ax_traj.scatter(gt_pos[-1, 0], gt_pos[-1, 1], color="black", s=40, marker="x", zorder=5)

    if len(learned_pos):
        ax_traj.plot(learned_pos[:, 0], learned_pos[:, 1], color="blue", linewidth=2.0, linestyle="--", label="Learned rollout")
        ax_traj.scatter(learned_pos[-1, 0], learned_pos[-1, 1], color="blue", s=40, marker="x", zorder=4)
        
    if len(sfm_pos):
        ax_traj.plot(sfm_pos[:, 0], sfm_pos[:, 1], color="red", linewidth=2.0, linestyle=":", label="SFM rollout")
        ax_traj.scatter(sfm_pos[-1, 0], sfm_pos[-1, 1], color="red", s=40, marker="x", zorder=4)

    all_pts = np.vstack([p for p in [gt_pos, learned_pos, sfm_pos] if len(p) > 0])
    xmin, ymin = np.min(all_pts, axis=0)
    xmax, ymax = np.max(all_pts, axis=0)
    dx, dy = max(xmax - xmin, 1e-3), max(ymax - ymin, 1e-3)
    ax_traj.set_xlim(xmin - 0.15*dx, xmax + 0.15*dx)
    ax_traj.set_ylim(ymin - 0.15*dy, ymax + 0.15*dy)
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.grid(True, alpha=0.3)
    ax_traj.set_title("Trajectory (X vs Y)")
    ax_traj.set_xlabel("X (m)")
    ax_traj.set_ylabel("Y (m)")

    # Panel 2: Speed
    t_gt = np.arange(len(gt_vel)) * dt
    ax_vel.plot(t_gt, np.linalg.norm(gt_vel, axis=1), color="black", linewidth=2, label="Actual Speed")
    
    if len(learned_vel):
        t_lrn = np.arange(len(learned_vel)) * dt
        ax_vel.plot(t_lrn, np.linalg.norm(learned_vel, axis=1), color="blue", linewidth=2, linestyle="--", label="Learned Speed")
    if len(sfm_vel):
        t_sfm = np.arange(len(sfm_vel)) * dt
        ax_vel.plot(t_sfm, np.linalg.norm(sfm_vel, axis=1), color="red", linewidth=2, linestyle=":", label="SFM Speed")
        
    ax_vel.set_title("Speed Profile")
    ax_vel.set_xlabel("Time (s)")
    ax_vel.set_ylabel("Speed (m/s)")
    ax_vel.grid(True, alpha=0.3)

    # Panel 3: Density
    if len(learned_rho):
        t_rho_lrn = np.arange(len(learned_rho)) * dt
        ax_rho.plot(t_rho_lrn, learned_rho, color="blue", linewidth=2, linestyle="--", label="Learned Env. Density")
    if len(sfm_rho):
        t_rho_sfm = np.arange(len(sfm_rho)) * dt
        ax_rho.plot(t_rho_sfm, sfm_rho, color="red", linewidth=2, linestyle=":", label="SFM Env. Density")

    ax_rho.set_title("Local Voronoi Density")
    ax_rho.set_xlabel("Time (s)")
    ax_rho.set_ylabel("Density (ped/m²)")
    ax_rho.grid(True, alpha=0.3)

    info_text = (
        f"LEARNED: MSE: {m_learned.get('position_mse', np.nan):.3f} | Collisions: {m_learned.get('collision_rate', 0.0):.1f}% | Straightness: {m_learned.get('straightness', np.nan):.3f}\n"
        f"SFM: MSE: {m_sfm.get('position_mse', np.nan):.3f} | Collisions: {m_sfm.get('collision_rate', 0.0):.1f}% | Straightness: {m_sfm.get('straightness', np.nan):.3f}"
    )
    
    handles, labels = ax_traj.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), fancybox=True, shadow=True, ncol=5)
    
    plt.figtext(0.5, -0.15, info_text, wrap=True, horizontalalignment='center', fontsize=11, bbox={"facecolor":"white", "alpha":0.8, "pad":5})

    fig.suptitle(f"{run_name} | Agent {target_aid} | Horizon {horizon_frames} frames", fontsize=15, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

# ==========================================
# Main Orchestration Loop
# ==========================================

def parse_horizon_values(text: str) -> List[int]:
    """
    Parses comma or semicolon-separated horizon intervals into sorted integers.
    """
    vals = [int(round(float(x))) for x in str(text).replace(";", ",").split(",") if str(x).strip()]
    return sorted(set(v for v in vals if v > 0))


def main():
    parser = argparse.ArgumentParser(description="Recursive Ego Rollout with SSMs (Voronoi).")
    parser.add_argument("--data-file", default=None, help="Single trajectory file.")
    parser.add_argument("--data-dir", default=None, help="Directory of trajectory files.")
    parser.add_argument("--coef-csv", required=True, help="CSV with learned and sfm coefficients.")
    parser.add_argument("--out-dir", default="results_ego_voronoi", help="Output directory.")
    parser.add_argument("--step-frames", type=int, default=6, help="Velocity updates interval (frames).")
    parser.add_argument("--horizons", default="18,24,30", help="Comma-separated horizons in frames.")
    parser.add_argument("--n-agents", type=int, default=5, help="Number of target agents per run.")
    parser.add_argument("--density-radius", type=float, default=1.0, help="Radius for density computation area.")
    parser.add_argument("--body-radius", type=float, default=0.18, help="Body radius for contact repulsion.")
    args = parser.parse_args()

    out_dir = ensure_directory_exists(Path(args.out_dir))
    plots_dir = ensure_directory_exists(out_dir / "plots")

    learned_coef, sfm_coef = load_model_coefficients(args.coef_csv)
    horizons = parse_horizon_values(args.horizons)
    
    if any(h % int(args.step_frames) != 0 for h in horizons):
        raise ValueError(f"All horizons must be multiples of step_frames={args.step_frames}.")

    run_paths = []
    if args.data_file:
        run_paths.append(Path(args.data_file))
    if args.data_dir:
        run_paths.extend(sorted(Path(args.data_dir).glob("*.csv")))
        run_paths.extend(sorted(Path(args.data_dir).glob("*.txt")))

    if not run_paths:
        raise ValueError("Provide --data-file or --data-dir.")

    print(f"Loaded {len(run_paths)} runs.")
    
    all_metrics = []

    for run_path in run_paths:
        run_name = run_path.stem
        print(f"\n[Processing] {run_name}")

        try:
            raw = load_trajectory_dataset(str(run_path))
            run_df = compute_agent_velocities(raw)
        except Exception as e:
            print(f"  - Failed loading: {e}")
            continue

        if len(run_df) == 0: continue

        run_df["goalx"], run_df["goaly"] = np.nan, np.nan
        for aid, g in run_df.groupby("id", sort=False):
            goal = estimate_goal_from_track(g)
            run_df.loc[g.index, "goalx"] = float(goal[0])
            run_df.loc[g.index, "goaly"] = float(goal[1])

        agent_ids = run_df.groupby("id").size().sort_values(ascending=False).head(args.n_agents).index.tolist()
        
        for target_aid in agent_ids:
            target_track = run_df[run_df["id"] == target_aid].copy().sort_values("frame")
            if len(target_track) < (max(horizons) // args.step_frames) + 1: continue
            
            frames = target_track["frame"].tolist()
            start_frame, max_steps = None, max(horizons) // args.step_frames
            for fr in frames:
                if all((fr + i * args.step_frames) in frames for i in range(max_steps + 1)):
                    start_frame = fr
                    break
                    
            if start_frame is None: continue

            learned_rollout = simulate_ego_rollout_with_gt_neighbors(
                target_aid, run_df, start_frame, learned_coef, args.step_frames, max_steps, args.density_radius, args.body_radius)
            sfm_rollout = simulate_ego_rollout_with_gt_neighbors(
                target_aid, run_df, start_frame, sfm_coef, args.step_frames, max_steps, args.density_radius, args.body_radius)

            m_learned_plot, m_sfm_plot = {}, {}

            for h in horizons:
                steps = h // args.step_frames
                m_learned = evaluate_rollout(target_aid, run_df, start_frame, args.step_frames, steps, learned_rollout)
                m_sfm = evaluate_rollout(target_aid, run_df, start_frame, args.step_frames, steps, sfm_rollout)

                all_metrics.append({"run_name": run_name, "agent_id": target_aid, "horizon": h, "model": "learned", **m_learned})
                all_metrics.append({"run_name": run_name, "agent_id": target_aid, "horizon": h, "model": "sfm", **m_sfm})

                if h == max(horizons):
                    m_learned_plot, m_sfm_plot = m_learned, m_sfm

            compare_frames = [start_frame + i * args.step_frames for i in range(max_steps + 1)]
            gt_df_plot = run_df[(run_df["id"] == target_aid) & (run_df["frame"].isin(compare_frames))].sort_values("frame")
            gt_pos = gt_df_plot[["x", "y"]].to_numpy()
            gt_vel = gt_df_plot[["vx", "vy"]].to_numpy()
            
            out_plot = plots_dir / f"{sanitize_filename_tag(run_name)}_agent_{target_aid}_ego_rollout.png"
            
            plot_ego_rollout_comparison(
                run_name, target_aid, start_frame, max(horizons), args.step_frames,
                gt_pos, learned_rollout["pos"], sfm_rollout["pos"],
                gt_vel, learned_rollout["vel"], sfm_rollout["vel"],
                learned_rollout["rho"], sfm_rollout["rho"],
                m_learned_plot, m_sfm_plot, out_plot
            )

    df_metrics = pd.DataFrame(all_metrics)
    if len(df_metrics) > 0:
        csv_path = out_dir / "ego_rollout_metrics.csv"
        df_metrics.to_csv(csv_path, index=False)
        print(f"\nSaved metrics: {csv_path}")

        summary = df_metrics.groupby(["model", "horizon"]).agg(
            N=("agent_id", "count"),
            pos_mse_mean=("position_mse", "mean"),
            collision_rate_mean=("collision_rate", "mean"),
            straightness_mean=("straightness", "mean"),
            jerk_mean=("mean_jerk", "mean")
        ).reset_index()
        
        sum_path = out_dir / "ego_rollout_summary.csv"
        summary.to_csv(sum_path, index=False)
        print("\nSummary:")
        print(summary.to_string(index=False))

if __name__ == "__main__":
    main()