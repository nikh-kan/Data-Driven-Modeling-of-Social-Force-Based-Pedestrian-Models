#!/usr/bin/env python3
from __future__ import annotations

"""
Script Name: teacher_forced_batch25.py
Description:
    Performs batch single-step (teacher-forced) validation tracking over pedestrian features.
    Instead of rolling out predictions recursively, this script resets coordinates to 
    true historical values at each interval window. This isolates model force equations 
    from path deviations, measuring exact single-step accuracy.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
# Parameter Mapping & Model Predictors
# ==========================================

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


def predict_stepwise_acceleration(row: pd.Series, coef_dict: Dict[str, float]) -> Tuple[float, float]:
    """
    Computes single-step acceleration by applying model weights to precomputed features.
    
    Parameters:
        row (pd.Series): Data row containing features for the current frame step.
        coef_dict (dict): Target parameter weights profile.
    Returns:
        Tuple[float, float]: Projected acceleration vector [ax, ay].
    """
    ax, ay = 0.0, 0.0
    for term in BASE_TERMS:
        coef = float(coef_dict.get(term, 0.0))
        if not np.isfinite(coef) or coef == 0.0:
            continue
        x_col, y_col = f"{term}_x", f"{term}_y"
        if x_col in row.index and pd.notna(row[x_col]):
            ax += coef * float(row[x_col])
        if y_col in row.index and pd.notna(row[y_col]):
            ay += coef * float(row[y_col])
    return ax, ay


def select_sampled_track_cadence(track_df: pd.DataFrame, step_frames: int) -> pd.DataFrame:
    """Downsamples a track dataframe to match evaluation step intervals."""
    track_df = track_df.sort_values("frame").reset_index(drop=True)
    if len(track_df) == 0:
        return track_df
    start_frame = int(track_df["frame"].iloc[0])
    mask = ((track_df["frame"] - start_frame) % step_frames) == 0
    return track_df.loc[mask].copy().reset_index(drop=True)

# ==========================================
# Teacher Forced Validation Step Loop
# ==========================================

def execute_teacher_forced_stepwise(sampled_df: pd.DataFrame, coef_dict: Dict[str, float], fps: float) -> pd.DataFrame:
    """
    Executes single-step kinematics verification. State variables are reset 
    to true historical values at the beginning of each step.
    
    Parameters:
        sampled_df (pd.DataFrame): Downsampled ground truth track features.
        coef_dict (dict): Target model weights map.
        fps (float): Simulation recording framerate.
    Returns:
        pd.DataFrame: Metric tracking log of single-step errors.
    """
    rows = []
    if len(sampled_df) < 2:
        return pd.DataFrame(rows)

    for i in range(len(sampled_df) - 1):
        r = sampled_df.iloc[i]
        r_next = sampled_df.iloc[i + 1]

        dt = (float(r_next["frame"]) - float(r["frame"])) / fps
        if dt <= 0:
            continue

        ax, ay = predict_stepwise_acceleration(r, coef_dict)

        x0, y0 = float(r["x"]), float(r["y"])
        vx0, vy0 = float(r["vx"]), float(r["vy"])

        # Predict next positions using single-step kinematics equations
        x_pred = x0 + vx0 * dt + 0.5 * ax * dt * dt
        y_pred = y0 + vy0 * dt + 0.5 * ay * dt * dt
        vx_pred = vx0 + ax * dt
        vy_pred = vy0 + ay * dt

        rows.append({
            "frame": int(r_next["frame"]), "frame_prev": int(r["frame"]), "dt": float(dt),
            "x_pred": x_pred, "y_pred": y_pred, "vx_pred": vx_pred, "vy_pred": vy_pred,
            "x_gt": float(r_next["x"]), "y_gt": float(r_next["y"]),
            "vx_gt": float(r_next["vx"]) if pd.notna(r_next.get("vx", np.nan)) else np.nan,
            "vy_gt": float(r_next["vy"]) if pd.notna(r_next.get("vy", np.nan)) else np.nan,
            "ax_pred": ax, "ay_pred": ay,
            "ax_gt": float(r.get("ax", np.nan)) if pd.notna(r.get("ax", np.nan)) else np.nan,
            "ay_gt": float(r.get("ay", np.nan)) if pd.notna(r.get("ay", np.nan)) else np.nan,
            "rho": float(r["rho"]) if pd.notna(r.get("rho", np.nan)) else np.nan,
        })
    return pd.DataFrame(rows)


def compute_coordinate_mse(pred_df: pd.DataFrame, x_col: str, y_col: str, gt_x_col: str, gt_y_col: str) -> float:
    """Calculates Mean Squared Error (MSE) between two coordinate vectors."""
    if len(pred_df) == 0: return float("nan")
    pred = pred_df[[x_col, y_col]].to_numpy(dtype=float)
    gt = pred_df[[gt_x_col, gt_y_col]].to_numpy(dtype=float)
    n = min(len(pred), len(gt))
    if n == 0: return float("nan")
    return float(np.mean((pred[:n, 0] - gt[:n, 0]) ** 2 + (pred[:n, 1] - gt[:n, 1]) ** 2))


def choose_top_moving_agents(run_df: pd.DataFrame, n_agents: int) -> List[int]:
    """Selects the longest available tracks while filtering out stationary records."""
    stats = run_df.groupby("id").agg(n_frames=("frame", "count"), mean_speed=("speed", "mean"))
    stats = stats[stats["mean_speed"] > 0.05]
    if len(stats) == 0:
        stats = run_df.groupby("id").agg(n_frames=("frame", "count"))
    return [int(x) for x in stats.sort_values("n_frames", ascending=True).head(n_agents).index.tolist()]


def plot_teacher_forced_comparison(sampled_df: pd.DataFrame, learned_df: pd.DataFrame, sfm_df: pd.DataFrame, run_name: str, agent_id: int, out_path: Path):
    """Plots true tracks against single-step teacher-forced model predictions."""
    actual_xy = sampled_df[["x", "y"]].to_numpy(dtype=float)
    learned_xy = np.vstack([sampled_df.iloc[0][["x", "y"]].to_numpy(dtype=float), learned_df[["x_pred", "y_pred"]].to_numpy(dtype=float)])
    sfm_xy = np.vstack([sampled_df.iloc[0][["x", "y"]].to_numpy(dtype=float), sfm_df[["x_pred", "y_pred"]].to_numpy(dtype=float)])

    all_pts = np.vstack([actual_xy, learned_xy, sfm_xy])
    xmin, ymin = np.min(all_pts, axis=0)
    xmax, ymax = np.max(all_pts, axis=0)
    dx, dy = xmax - xmin, ymax - ymin
    pad_x = 0.10 * (dx if dx > 1e-9 else 1.0)
    pad_y = 0.10 * (dy if dy > 1e-9 else 1.0)

    rho = sampled_df["rho"].to_numpy(dtype=float)
    finite_rho = rho[np.isfinite(rho)]
    rho_mean = float(np.mean(finite_rho)) if len(finite_rho) else float("nan")

    mse_learned = compute_coordinate_mse(learned_df, "x_pred", "y_pred", "x_gt", "y_gt")
    mse_sfm = compute_coordinate_mse(sfm_df, "x_pred", "y_pred", "x_gt", "y_gt")

    fig, ax = plt.subplots(figsize=(11.5, 8.5))
    ax.plot(actual_xy[:, 0], actual_xy[:, 1], linewidth=3.0, label="Actual")
    ax.plot(learned_xy[:, 0], learned_xy[:, 1], "--", linewidth=2.5, label=f"Learned (MSE={mse_learned:.6g})")
    ax.plot(sfm_xy[:, 0], sfm_xy[:, 1], ":", linewidth=3.0, label=f"SFM (MSE={mse_sfm:.6g})")
    ax.scatter(actual_xy[0, 0], actual_xy[0, 1], s=70, label="Start", zorder=5)
    ax.scatter(actual_xy[-1, 0], actual_xy[-1, 1], s=90, marker="x", zorder=5)

    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_title(f"{run_name} | agent {agent_id} | Single-Step Teacher Forced\nρ mean={rho_mean:.3f}", fontsize=12)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout(rect=[0, 0, 0.80, 1])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-csv", required=True)
    parser.add_argument("--coef-csv", required=True)
    parser.add_argument("--out-dir", default="results_fast_batch")
    parser.add_argument("--step-frames", type=int, default=6)
    parser.add_argument("--n-runs", type=int, default=5)
    parser.add_argument("--n-agents", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.features_csv)
    learned_coef, sfm_coef = load_model_coefficients(args.coef_csv)

    run_names = sorted(df["run_name"].astype(str).dropna().unique().tolist())[: int(args.n_runs)]
    all_rows = []

    for run_name in run_names:
        run_df = df[df["run_name"].astype(str) == str(run_name)].copy()
        top_agents = choose_top_moving_agents(run_df, int(args.n_agents))

        for agent_id in top_agents:
            track = run_df[run_df["id"] == agent_id].copy().sort_values("frame").reset_index(drop=True)
            sampled = select_sampled_track_cadence(track, step_frames=int(args.step_frames))

            if len(sampled) < 3: continue

            learned_df = execute_teacher_forced_stepwise(sampled, learned_coef, fps=FPS)
            sfm_df = execute_teacher_forced_stepwise(sampled, sfm_coef, fps=FPS)

            if len(learned_df) == 0 or len(sfm_df) == 0: continue

            learned_metrics = {
                "run_name": run_name, "agent_id": int(agent_id), "model": "learned",
                "position_mse": compute_coordinate_mse(learned_df, "x_pred", "y_pred", "x_gt", "y_gt"),
                "rho_mean": float(sampled["rho"].mean()),
            }
            sfm_metrics = {
                "run_name": run_name, "agent_id": int(agent_id), "model": "sfm",
                "position_mse": compute_coordinate_mse(sfm_df, "x_pred", "y_pred", "x_gt", "y_gt"),
                "rho_mean": float(sampled["rho"].mean()),
            }
            all_rows.extend([learned_metrics, sfm_metrics])

            plot_path = plots_dir / f"{run_name}_agent_{agent_id}_teacher_forced.png"
            plot_teacher_forced_comparison(sampled, learned_df, sfm_df, run_name, agent_id, plot_path)

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(out_dir / "batch_teacher_forced_metrics.csv", index=False)
    print(f"\nSaved single-step evaluation summaries to: {out_dir}")

if __name__ == "__main__":
    main()