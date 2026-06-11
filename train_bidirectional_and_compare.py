
#!/usr/bin/env python3
from __future__ import annotations

"""
Train a global pedestrian interaction model on all bidirectional datasets,
fit a classical SFM baseline with ordinary linear regression, and compare
stepwise + multi-horizon rollout predictions.

What this script does:
1) Loads all run .txt files from a data directory.
2) Uses metadata JSON to recover each run's ROI polygon.
3) Computes velocity with a 6-frame centered difference
   (3 frames backward + 3 frames forward).
4) Builds a global training table across all bidirectional runs.
5) Fits:
   - a sparse learned model on an extended feature library
   - a classical SFM baseline using ordinary linear regression
6) Evaluates both models:
   - one-step / stepwise prediction error
   - multi-horizon rollout error at 6, 8, 16, ... frames
7) Saves coefficients, metrics, and comparison plots.

The script is intentionally self-contained so it can be adapted easily.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi
from shapely import wkt
from shapely.geometry import Point, Polygon
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

FPS = 16
DT = 1.0 / FPS

# Velocity is estimated with a 6-frame window: t-3 to t+3
VEL_HALF_WINDOW = 3

DEFAULT_BODY_RADIUS = 0.18
DEFAULT_HELBING_A = 1.0
DEFAULT_HELBING_B = 0.35
DEFAULT_CONTACT_K = 10.0
DEFAULT_REPULSION_CUTOFF = 3.0

DEFAULT_DENSITY_RADIUS = 1.0
DEFAULT_INTERACTION_RADIUS = 1.0
DEFAULT_FOV_DEG = 120.0
GOAL_DIR_TRIM_FRAC = 0.15

DEFAULT_THRESHOLD = 0.006

LEARNED_TERMS = [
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

SFM_TERMS = [
    "drive",
    "repulsion",
    "contact_repulsion",
    "helbing_repulsion",
]

MODEL_ORDER = ["learned", "sfm"]


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def sanitize_tag(text: object) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(text))


def parse_csv_numbers(text: Optional[str]) -> List[float]:
    if text is None:
        return []
    if isinstance(text, (list, tuple, np.ndarray)):
        return [float(x) for x in text]
    s = str(text).strip()
    if not s:
        return []
    s = s.replace(";", ",").replace(" ", ",")
    return [float(tok) for tok in s.split(",") if tok.strip()]


def read_comment_header(file_path: str) -> List[str]:
    headers = []
    with open(file_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("#"):
                break
            headers.append(line.strip())
    return headers


def infer_position_scale(headers: Sequence[str], raw_xy: Optional[np.ndarray] = None, default: float = 0.01) -> float:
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


def resolve_run_name(file_path: str, explicit_name: Optional[str] = None) -> str:
    if explicit_name is not None and str(explicit_name).strip():
        return str(explicit_name).strip()
    return Path(file_path).stem


def point_in_roi(poly, x, y) -> bool:
    return poly.covers(Point(float(x), float(y)))


def normalize_vector(vec, fallback=None) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    if vec.shape[0] < 2 or not np.all(np.isfinite(vec[:2])):
        return np.array([1.0, 0.0], dtype=float) if fallback is None else np.asarray(fallback, dtype=float)
    n = np.linalg.norm(vec[:2])
    if n < 1e-12:
        return np.array([1.0, 0.0], dtype=float) if fallback is None else np.asarray(fallback, dtype=float)
    return vec[:2] / n


def angle_of(vec) -> float:
    vec = np.asarray(vec, dtype=float)
    if vec.shape[0] < 2:
        return np.nan
    if np.linalg.norm(vec[:2]) < 1e-12 or not np.all(np.isfinite(vec[:2])):
        return np.nan
    return float(np.arctan2(vec[1], vec[0]))


def cardinalize_direction(vec) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    if np.linalg.norm(vec) < 1e-12 or not np.all(np.isfinite(vec)):
        return np.array([1.0, 0.0], dtype=float)
    dx, dy = float(vec[0]), float(vec[1])
    adx, ady = abs(dx), abs(dy)
    if adx >= 1.25 * ady:
        return np.array([np.sign(dx) if dx != 0 else 1.0, 0.0], dtype=float)
    if ady >= 1.25 * adx:
        return np.array([0.0, np.sign(dy) if dy != 0 else 1.0], dtype=float)
    return vec / np.linalg.norm(vec)


def stable_track_segment(pos: np.ndarray, frac: float, from_start: bool = True):
    n = len(pos)
    if n == 0:
        return None
    k = max(1, int(round(frac * n)))
    k = min(k, n)
    segment = pos[:k] if from_start else pos[-k:]
    if len(segment) == 0:
        return None
    return np.nanmedian(segment, axis=0)


def contiguous_segments(track_df: pd.DataFrame) -> List[pd.DataFrame]:
    if len(track_df) == 0:
        return []
    frames = track_df["frame"].to_numpy(dtype=int)
    cut_idx = np.where(np.diff(frames) != 1)[0] + 1
    chunks = np.split(track_df.reset_index(drop=True), cut_idx)
    return [c.reset_index(drop=True) for c in chunks if len(c) > 0]


def pick_start_frame(track_df: pd.DataFrame, horizon_max: int) -> Optional[int]:
    if len(track_df) == 0:
        return None
    segs = contiguous_segments(track_df)
    if not segs:
        return None
    viable = [seg for seg in segs if len(seg) > horizon_max + 2]
    seg = max(viable, key=len) if viable else max(segs, key=len)
    frames = seg["frame"].to_numpy(dtype=int)
    frame_set = set(track_df["frame"].tolist())
    idx = max(0, len(seg) // 3)
    candidate = int(seg["frame"].iloc[idx])
    if candidate + horizon_max in frame_set:
        return candidate
    possible = [int(f) for f in frames if (int(f) + horizon_max) in frame_set]
    if not possible:
        return None
    return possible[min(len(possible) // 2, len(possible) - 1)]


# -----------------------------------------------------------------------------
# Loading data and metadata
# -----------------------------------------------------------------------------

def load_metadata(meta_file: str) -> dict:
    with open(meta_file, "r") as f:
        return json.load(f)


def get_run_geometry(meta_file: str, run_name: str):
    meta = load_metadata(meta_file)
    runs = meta.get("experiment", {}).get("run", [])
    run_name = str(run_name).strip()

    exact = [r for r in runs if r.get("run_name", "") == run_name]
    if exact:
        r = exact[0]
        return wkt.loads(r["wkt_geometry"]), r

    for r in runs:
        rname = r.get("run_name", "")
        if run_name and (run_name in rname or rname in run_name):
            return wkt.loads(r["wkt_geometry"]), r

    raise ValueError(f"Run '{run_name}' not found in metadata.")


def load_trajectory_data(file_path: str, position_scale: Optional[float] = None) -> pd.DataFrame:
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
    raw["z"] = pd.to_numeric(raw["z"], errors="coerce") if "z" in raw.columns else np.nan

    raw = raw.dropna(subset=["id", "frame", "x", "y"]).copy()
    raw["id"] = raw["id"].astype(int)
    raw["frame"] = raw["frame"].astype(int)

    headers = read_comment_header(file_path)
    if position_scale is None:
        position_scale = infer_position_scale(headers, raw[["x", "y"]].to_numpy(dtype=float), default=0.01)

    raw["x"] = raw["x"] * float(position_scale)
    raw["y"] = raw["y"] * float(position_scale)
    return raw.sort_values(["id", "frame"]).reset_index(drop=True)


def compute_velocity(df: pd.DataFrame) -> pd.DataFrame:
    """
    6-frame centered difference velocity:
      v(t) = (x(t+3) - x(t-3)) / ((6/FPS))
    """
    out = df.copy()
    out["vx"] = np.nan
    out["vy"] = np.nan

    for pid, g in out.groupby("id", sort=False):
        g = g.sort_values("frame")
        idx = g.index.to_numpy()
        pos = g[["x", "y"]].to_numpy(dtype=float)
        frames = g["frame"].to_numpy(dtype=int)

        if len(g) < 2 * VEL_HALF_WINDOW + 1:
            continue

        for i in range(VEL_HALF_WINDOW, len(g) - VEL_HALF_WINDOW):
            dt = (frames[i + VEL_HALF_WINDOW] - frames[i - VEL_HALF_WINDOW]) / FPS
            if dt <= 0:
                continue
            dp = pos[i + VEL_HALF_WINDOW] - pos[i - VEL_HALF_WINDOW]
            v = dp / dt
            out.loc[idx[i], ["vx", "vy"]] = v

    return out.dropna(subset=["vx", "vy"]).reset_index(drop=True)


def estimate_goal_from_full_track(track_df: pd.DataFrame) -> np.ndarray:
    pos = track_df[["x", "y"]].to_numpy(dtype=float)
    start = stable_track_segment(pos, GOAL_DIR_TRIM_FRAC, from_start=True)
    end = stable_track_segment(pos, GOAL_DIR_TRIM_FRAC, from_start=False)
    disp = (end - start) if (start is not None and end is not None) else (pos[-1] - pos[0])
    if np.linalg.norm(disp) < 1e-8 or not np.all(np.isfinite(disp)):
        vmean = np.nanmean(track_df[["vx", "vy"]].to_numpy(dtype=float), axis=0)
        if np.linalg.norm(vmean) > 1e-8 and np.all(np.isfinite(vmean)):
            disp = vmean
        else:
            disp = np.array([1.0, 0.0], dtype=float)
    return cardinalize_direction(disp)


def compute_agent_goal_direction(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["goalx"] = np.nan
    out["goaly"] = np.nan

    for pid, g in out.groupby("id", sort=False):
        g = g.sort_values("frame")
        pos = g[["x", "y"]].to_numpy(dtype=float)
        vel = g[["vx", "vy"]].to_numpy(dtype=float)
        start = stable_track_segment(pos, GOAL_DIR_TRIM_FRAC, from_start=True)
        end = stable_track_segment(pos, GOAL_DIR_TRIM_FRAC, from_start=False)
        disp = (end - start) if (start is not None and end is not None) else (pos[-1] - pos[0])

        if np.linalg.norm(disp) < 1e-8 or not np.all(np.isfinite(disp)):
            vmean = np.nanmean(vel, axis=0)
            if np.linalg.norm(vmean) > 1e-8 and np.all(np.isfinite(vmean)):
                disp = vmean
            else:
                mx = np.nanmean(vel[:, 0]) if np.any(np.isfinite(vel[:, 0])) else 0.0
                my = np.nanmean(vel[:, 1]) if np.any(np.isfinite(vel[:, 1])) else 0.0
                if abs(mx) >= abs(my):
                    disp = np.array([1.0 if mx >= 0 else -1.0, 0.0], dtype=float)
                else:
                    disp = np.array([0.0, 1.0 if my >= 0 else -1.0], dtype=float)

        direction = cardinalize_direction(disp)
        out.loc[g.index, "goalx"] = direction[0]
        out.loc[g.index, "goaly"] = direction[1]

    return out.dropna(subset=["goalx", "goaly"]).reset_index(drop=True)


def load_runs_from_args(args):
    run_items = []
    if args.data_dir:
        data_dir = Path(args.data_dir)
        files = sorted([p for p in data_dir.glob("*.txt") if p.is_file()])
        if not files:
            raise FileNotFoundError(f"No .txt files found in {data_dir}")
        for p in files:
            run_name = resolve_run_name(str(p), None)
            roi_poly, run_meta = get_run_geometry(args.meta_file, run_name)
            df = load_trajectory_data(str(p), position_scale=args.position_scale)
            df = compute_velocity(df)
            df = compute_agent_goal_direction(df)
            run_items.append((run_name, df, roi_poly, run_meta, str(p)))
    else:
        if not args.data_file:
            raise ValueError("Provide either --data-file or --data-dir")
        run_name = resolve_run_name(args.data_file, args.run_name)
        roi_poly, run_meta = get_run_geometry(args.meta_file, run_name)
        df = load_trajectory_data(args.data_file, position_scale=args.position_scale)
        df = compute_velocity(df)
        df = compute_agent_goal_direction(df)
        run_items.append((run_name, df, roi_poly, run_meta, args.data_file))
    return run_items


# -----------------------------------------------------------------------------
# Voronoi density and neighborhood selection
# -----------------------------------------------------------------------------

def voronoi_finite_polygons_2d(vor, radius=None):
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        radius = vor.points.ptp().max() * 2

    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region_idx in enumerate(vor.point_region):
        region = vor.regions[region_idx]
        if all(v >= 0 for v in region):
            new_regions.append(region)
            continue

        ridges = all_ridges[p1]
        new_region = [v for v in region if v >= 0]

        for p2, v1, v2 in ridges:
            if v1 >= 0 and v2 >= 0:
                continue

            t = vor.points[p2] - vor.points[p1]
            t_norm = np.linalg.norm(t)
            if t_norm < 1e-12:
                continue
            t /= t_norm

            n = np.array([-t[1], t[0]])
            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n

            finite_vertex = vor.vertices[v1 if v1 >= 0 else v2]
            far_point = finite_vertex + direction * radius

            new_vertices.append(far_point.tolist())
            new_region.append(len(new_vertices) - 1)

        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = [v for _, v in sorted(zip(angles, new_region))]
        new_regions.append(new_region)

    return new_regions, np.asarray(new_vertices)


def compute_voronoi_density_and_neighbors(frame_df: pd.DataFrame, roi_poly):
    coords = frame_df[["x", "y"]].to_numpy(dtype=float)
    if len(coords) < 4:
        return None

    try:
        vor = Voronoi(coords)
    except Exception:
        return None

    neighbors = {i: set() for i in range(len(coords))}
    for a, b in vor.ridge_points:
        neighbors[a].add(b)
        neighbors[b].add(a)

    radius = max(
        roi_poly.bounds[2] - roi_poly.bounds[0],
        roi_poly.bounds[3] - roi_poly.bounds[1],
    ) * 10.0

    regions, vertices = voronoi_finite_polygons_2d(vor, radius=radius)
    densities = np.zeros(len(coords), dtype=float)

    for i, region in enumerate(regions):
        try:
            poly = Polygon(vertices[region])
            clipped = poly.intersection(roi_poly)
            area = clipped.area if not clipped.is_empty else 0.0
            densities[i] = 1.0 / (area + 1e-9) if area > 0 else 0.0
        except Exception:
            densities[i] = 0.0

    return densities, neighbors


def topological_neighbor_layers(neighbors):
    first = {i: set(neigh) for i, neigh in neighbors.items()}
    union12 = {}
    for i in neighbors:
        one = set(first.get(i, set()))
        two = set()
        for j in one:
            two.update(first.get(j, set()))
        two.discard(i)
        two -= one
        union12[i] = one | two
    return first, union12


def within_fov(rel_vec, heading_vec, fov_deg):
    if fov_deg is None or fov_deg >= 359.999:
        return True
    rel = np.asarray(rel_vec, dtype=float)
    if np.linalg.norm(rel[:2]) < 1e-12:
        return True
    h = normalize_vector(heading_vec)
    rel_u = normalize_vector(rel)
    half = np.deg2rad(float(fov_deg) / 2.0)
    dot = float(np.clip(np.dot(h, rel_u), -1.0, 1.0))
    return np.arccos(dot) <= half


def candidate_neighbors(i, coords, first_order, union12, basis: str, interaction_radius: float):
    basis = str(basis).strip().lower()
    base_mode = basis[len("front_"):] if basis.startswith("front_") else basis

    if base_mode in ("voronoi1", "1", "first"):
        cand = set(first_order.get(i, set()))
    elif base_mode in ("voronoi12", "up_to_2", "union12", "12"):
        cand = set(union12.get(i, set()))
    elif base_mode in ("radius", "metric"):
        rel = coords - coords[i]
        d = np.linalg.norm(rel, axis=1)
        cand = {j for j in range(len(coords)) if j != i and np.isfinite(d[j]) and d[j] <= float(interaction_radius)}
    elif base_mode in ("all", "global"):
        cand = set(range(len(coords)))
        cand.discard(i)
    else:
        cand = set(first_order.get(i, set()))

    cand.discard(i)
    return cand


def front_filter_candidates(i, cand, coords, heading_vecs, fov_deg: float):
    if len(cand) == 0:
        return []
    h = heading_vecs[i] if heading_vecs is not None and i < len(heading_vecs) else np.array([1.0, 0.0], dtype=float)
    if np.linalg.norm(h) < 1e-12:
        return sorted(cand)
    return sorted(j for j in cand if within_fov(coords[j] - coords[i], h, fov_deg))


def compute_density_scalar(i, coords, densities_voronoi, heading_vecs, rho_mode="radius",
                           rho_radius=DEFAULT_DENSITY_RADIUS, rho_fov_deg=DEFAULT_FOV_DEG):
    mode = str(rho_mode).strip().lower()
    if mode == "voronoi":
        return float(densities_voronoi[i])

    rel = coords - coords[i]
    dist = np.linalg.norm(rel, axis=1)
    mask = np.isfinite(dist) & (dist > 1e-12) & (dist <= float(rho_radius))

    if mode == "front_radius":
        h = heading_vecs[i] if heading_vecs is not None and i < len(heading_vecs) else np.array([1.0, 0.0], dtype=float)
        if np.linalg.norm(h) > 1e-12:
            front = []
            for j in np.where(mask)[0]:
                if within_fov(rel[j], h, rho_fov_deg):
                    front.append(j)
            mask = np.zeros(len(coords), dtype=bool)
            mask[front] = True

    count = int(np.sum(mask))
    if mode == "front_radius":
        theta = np.deg2rad(float(rho_fov_deg))
        area = max(0.5 * theta * float(rho_radius) ** 2, 1e-9)
    else:
        area = max(np.pi * float(rho_radius) ** 2, 1e-9)
    return float(count / area)


# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------

def compute_alignment_vector(i, neigh, vhat):
    if len(neigh) == 0:
        return np.zeros(2, dtype=float)
    ui = vhat[i]
    neigh_vecs = [vhat[j] for j in neigh if np.linalg.norm(vhat[j]) > 0]
    if len(neigh_vecs) == 0 or np.linalg.norm(ui) == 0:
        return np.zeros(2, dtype=float)
    return np.mean(neigh_vecs, axis=0) - ui


def compute_repulsion_components(
    i,
    neigh,
    coords,
    body_radius=DEFAULT_BODY_RADIUS,
    contact_k=DEFAULT_CONTACT_K,
    helbing_a=DEFAULT_HELBING_A,
    helbing_b=DEFAULT_HELBING_B,
    cutoff=DEFAULT_REPULSION_CUTOFF,
):
    contact = np.zeros(2, dtype=float)
    helbing = np.zeros(2, dtype=float)

    if len(neigh) == 0:
        return contact, helbing

    eps = 1e-9
    r_i = coords[i]

    for j in neigh:
        r_ij = r_i - coords[j]
        d = np.linalg.norm(r_ij)
        if d < 1e-12 or not np.isfinite(d) or d > cutoff:
            continue
        e_ij = r_ij / d
        gap = d - 2.0 * body_radius

        if gap <= 0:
            contact_mag = contact_k * (-gap)
            contact += contact_mag * e_ij

        helbing_mag = helbing_a * np.exp((-gap) / max(helbing_b, eps))
        helbing += helbing_mag * e_ij

    return contact, helbing


def compute_interaction_phi(i, neigh, coords, vel):
    if len(neigh) == 0:
        return 0.0
    vals = []
    v_i = vel[i]
    for j in neigh:
        r_ij = coords[i] - coords[j]
        d = np.linalg.norm(r_ij)
        if d < 1e-12 or not np.isfinite(d):
            continue
        d_ij = r_ij / d
        v_rel = v_i - vel[j]
        vals.append(float(np.dot(v_rel, d_ij)))
    if len(vals) == 0:
        return 0.0
    return 1.5 * float(np.mean(vals))


def build_vector_terms(goal, v, rho, alignment, repulsion, contact_repulsion, helbing_repulsion, phi):
    drive = goal - v
    terms = {
        "drive": drive,
        "velocity": -v,
        "alignment": alignment,
        "repulsion": repulsion,
        "contact_repulsion": contact_repulsion,
        "helbing_repulsion": helbing_repulsion,
        "phi": np.array([phi, phi], dtype=float),
        "rho_drive": rho * drive,
        "rho_velocity": rho * (-v),
        "rho_alignment": rho * alignment,
        "rho_repulsion": rho * repulsion,
        "rho_contact_repulsion": rho * contact_repulsion,
        "rho_helbing_repulsion": rho * helbing_repulsion,
        "rho_phi": np.array([rho * phi, rho * phi], dtype=float),
    }
    return terms


def build_feature_row_for_target(
    target_row: dict,
    context_rows: List[dict],
    roi_poly,
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float = DEFAULT_BODY_RADIUS,
):
    rows = [target_row] + context_rows
    fdf = pd.DataFrame(rows).reset_index(drop=True)

    if not {"vx", "vy", "goalx", "goaly"}.issubset(fdf.columns):
        return None

    if len(fdf) < 4:
        return None

    vor_out = compute_voronoi_density_and_neighbors(fdf, roi_poly)
    if vor_out is None:
        return None

    densities_voronoi, neighbors = vor_out
    first_order, union12 = topological_neighbor_layers(neighbors)

    coords = fdf[["x", "y"]].to_numpy(dtype=float)
    vel = fdf[["vx", "vy"]].to_numpy(dtype=float)
    speeds = np.linalg.norm(vel, axis=1)
    vhat = np.zeros_like(vel)
    nz = speeds > 1e-12
    vhat[nz] = vel[nz] / speeds[nz][:, None]

    heading_vecs = np.zeros_like(vel)
    if str(heading_source).strip().lower() == "goal" and {"goalx", "goaly"}.issubset(fdf.columns):
        heading_vecs = fdf[["goalx", "goaly"]].to_numpy(dtype=float)
    else:
        heading_vecs = np.array([normalize_vector(v) for v in vel], dtype=float)

    i = 0
    cand = candidate_neighbors(
        i=i,
        coords=coords,
        first_order=first_order,
        union12=union12,
        basis=interaction_basis,
        interaction_radius=interaction_radius,
    )
    if str(interaction_basis).strip().lower().startswith("front_"):
        cand = front_filter_candidates(i, cand, coords, heading_vecs, fov_deg=fov_deg)
    neigh = list(cand)

    rho = compute_density_scalar(
        i=i,
        coords=coords,
        densities_voronoi=densities_voronoi,
        heading_vecs=heading_vecs,
        rho_mode=rho_mode,
        rho_radius=rho_radius,
        rho_fov_deg=rho_fov_deg,
    )

    if len(neigh) == 0 or speeds[i] < 1e-12:
        alignment = np.zeros(2, dtype=float)
        repulsion = np.zeros(2, dtype=float)
        contact_repulsion = np.zeros(2, dtype=float)
        helbing_repulsion = np.zeros(2, dtype=float)
        phi = 0.0
    else:
        alignment = compute_alignment_vector(i, neigh, vhat)
        contact_repulsion, helbing_repulsion = compute_repulsion_components(
            i=i,
            neigh=neigh,
            coords=coords,
            body_radius=body_radius,
            contact_k=DEFAULT_CONTACT_K,
            helbing_a=DEFAULT_HELBING_A,
            helbing_b=DEFAULT_HELBING_B,
            cutoff=DEFAULT_REPULSION_CUTOFF,
        )
        repulsion = contact_repulsion + helbing_repulsion
        phi = compute_interaction_phi(i, neigh, coords, vel)

    goal = np.array([fdf.loc[i, "goalx"], fdf.loc[i, "goaly"]], dtype=float)
    v = vel[i]
    terms = build_vector_terms(goal, v, rho, alignment, repulsion, contact_repulsion, helbing_repulsion, phi)

    row = {
        "id": int(fdf.loc[i, "id"]),
        "frame": int(fdf.loc[i, "frame"]),
        "x": float(coords[i, 0]),
        "y": float(coords[i, 1]),
        "vx": float(v[0]),
        "vy": float(v[1]),
        "speed": float(speeds[i]),
        "phi": float(phi),
        "goalx": float(goal[0]),
        "goaly": float(goal[1]),
        "goal_phi": float(angle_of(goal)),
        "vel_phi": float(angle_of(v)),
        "heading_phi": float(angle_of(heading_vecs[i])),
        "rho": float(rho),
        "rho_mode": str(rho_mode),
        "rho_radius": float(rho_radius),
        "rho_fov_deg": float(rho_fov_deg),
        "interaction_basis": str(interaction_basis),
        "interaction_radius": float(interaction_radius),
        "fov_deg": float(fov_deg),
        "heading_source": str(heading_source),
        "n_neighbors": int(len(neigh)),
        "order": float(np.mean([np.dot(vhat[j], vhat[i]) for j in neigh if np.linalg.norm(vhat[j]) > 0])) if len(neigh) else 0.0,
        "alignx": float(alignment[0]),
        "aligny": float(alignment[1]),
        "repx": float(repulsion[0]),
        "repy": float(repulsion[1]),
        "contact_repx": float(contact_repulsion[0]),
        "contact_repy": float(contact_repulsion[1]),
        "helbing_repx": float(helbing_repulsion[0]),
        "helbing_repy": float(helbing_repulsion[1]),
    }

    for name, vec in terms.items():
        vec = np.asarray(vec, dtype=float)
        row[f"{name}_x"] = float(vec[0])
        row[f"{name}_y"] = float(vec[1])

    return row


def build_training_table_for_run(
    df: pd.DataFrame,
    roi_poly,
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float = DEFAULT_BODY_RADIUS,
) -> pd.DataFrame:
    rows = []
    df = df.sort_values(["frame", "id"]).reset_index(drop=True)

    for fr in sorted(df["frame"].unique()):
        frame_df = df[df["frame"] == fr].copy()
        if len(frame_df) < 4:
            continue

        frame_rows = frame_df.to_dict("records")
        for idx, tr in enumerate(frame_rows):
            if not point_in_roi(roi_poly, tr["x"], tr["y"]):
                continue
            row = build_feature_row_for_target(
                target_row=tr,
                context_rows=[r for j, r in enumerate(frame_rows) if j != idx and point_in_roi(roi_poly, r["x"], r["y"])],
                roi_poly=roi_poly,
                rho_mode=rho_mode,
                rho_radius=rho_radius,
                rho_fov_deg=rho_fov_deg,
                interaction_basis=interaction_basis,
                interaction_radius=interaction_radius,
                fov_deg=fov_deg,
                heading_source=heading_source,
                body_radius=body_radius,
            )
            if row is not None:
                rows.append(row)

    feat_df = pd.DataFrame(rows)
    if len(feat_df) == 0:
        return feat_df

    feat_df = feat_df.sort_values(["id", "frame"]).reset_index(drop=True)
    feat_df["vx_next"] = feat_df.groupby("id")["vx"].shift(-1)
    feat_df["vy_next"] = feat_df.groupby("id")["vy"].shift(-1)
    feat_df["frame_next"] = feat_df.groupby("id")["frame"].shift(-1)
    feat_df["dt_next"] = (feat_df["frame_next"] - feat_df["frame"]) / FPS

    # Need a strict 1-frame step for training targets
    mask = (feat_df["frame_next"] - feat_df["frame"]) == 1
    feat_df = feat_df.loc[mask].copy()
    feat_df["ax"] = (feat_df["vx_next"] - feat_df["vx"]) * FPS
    feat_df["ay"] = (feat_df["vy_next"] - feat_df["vy"]) * FPS
    feat_df = feat_df.dropna(subset=["ax", "ay"]).reset_index(drop=True)
    return feat_df


def build_global_training_table(
    run_items: List[Tuple[str, pd.DataFrame, object]],
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float = DEFAULT_BODY_RADIUS,
) -> pd.DataFrame:
    all_tables = []
    for run_name, df, roi_poly, _meta, _path in run_items:
        feat_df = build_training_table_for_run(
            df=df,
            roi_poly=roi_poly,
            rho_mode=rho_mode,
            rho_radius=rho_radius,
            rho_fov_deg=rho_fov_deg,
            interaction_basis=interaction_basis,
            interaction_radius=interaction_radius,
            fov_deg=fov_deg,
            heading_source=heading_source,
            body_radius=body_radius,
        )
        if len(feat_df):
            feat_df["run_name"] = run_name
            all_tables.append(feat_df)

    if not all_tables:
        return pd.DataFrame()

    out = pd.concat(all_tables, ignore_index=True)
    return out.sort_values(["run_name", "id", "frame"]).reset_index(drop=True)


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------

def model_feature_names(model_name: str) -> List[str]:
    if model_name == "learned":
        return list(LEARNED_TERMS)
    if model_name == "sfm":
        return list(SFM_TERMS)
    raise ValueError(model_name)


def matrix_from_table(feat_df: pd.DataFrame, model_name: str) -> Tuple[np.ndarray, np.ndarray]:
    terms = model_feature_names(model_name)
    Xx = feat_df[[f"{t}_x" for t in terms]].to_numpy(dtype=float)
    Xy = feat_df[[f"{t}_y" for t in terms]].to_numpy(dtype=float)
    yx = feat_df["ax"].to_numpy(dtype=float)
    yy = feat_df["ay"].to_numpy(dtype=float)
    X = np.vstack([Xx, Xy])
    y = np.concatenate([yx, yy])
    return X, y


def fit_sparse_learned_model(X, y, threshold=DEFAULT_THRESHOLD, ridge_alpha=1e-5, max_iter=25):
    """
    Sparse regression on the learned feature library.
    Uses standardization + iterative thresholding.
    """
    scaler = StandardScaler(with_mean=False)
    Xs = scaler.fit_transform(X)

    active = np.ones(Xs.shape[1], dtype=bool)
    coef_std = np.zeros(Xs.shape[1], dtype=float)

    for _ in range(max_iter):
        if not np.any(active):
            break
        model = Ridge(alpha=ridge_alpha, fit_intercept=False)
        model.fit(Xs[:, active], y)

        coef_tmp = np.zeros(Xs.shape[1], dtype=float)
        coef_tmp[active] = model.coef_
        active_new = np.abs(coef_tmp) >= threshold
        coef_std = coef_tmp

        if np.array_equal(active_new, active):
            break
        active = active_new

    if np.any(active):
        model = Ridge(alpha=ridge_alpha, fit_intercept=False)
        model.fit(Xs[:, active], y)
        coef_std = np.zeros(Xs.shape[1], dtype=float)
        coef_std[active] = model.coef_

    coef_orig = coef_std / scaler.scale_
    active_mask = np.abs(coef_std) >= threshold
    coef_orig_filtered = coef_orig.copy()
    coef_orig_filtered[~active_mask] = 0.0

    return {
        "model_name": "learned",
        "feature_names": list(LEARNED_TERMS),
        "coef_orig": coef_orig_filtered,
        "coef_orig_raw": coef_orig,
        "coef_std": coef_std,
        "intercept_orig": 0.0,
        "active_mask": active_mask,
        "threshold": float(threshold),
    }


def fit_ols_sfm_model(X, y):
    model = LinearRegression(fit_intercept=False)
    model.fit(X, y)
    return {
        "model_name": "sfm",
        "feature_names": list(SFM_TERMS),
        "coef_orig": np.asarray(model.coef_, dtype=float),
        "coef_orig_raw": np.asarray(model.coef_, dtype=float),
        "coef_std": np.asarray(model.coef_, dtype=float),
        "intercept_orig": 0.0,
        "active_mask": np.abs(np.asarray(model.coef_, dtype=float)) > 0,
        "threshold": 0.0,
    }


def fit_model_from_table(feat_df: pd.DataFrame, model_name: str, threshold=DEFAULT_THRESHOLD, ridge_alpha=1e-5):
    X, y = matrix_from_table(feat_df, model_name)
    if model_name == "learned":
        return fit_sparse_learned_model(X, y, threshold=threshold, ridge_alpha=ridge_alpha)
    if model_name == "sfm":
        return fit_ols_sfm_model(X, y)
    raise ValueError(model_name)


def print_model_equation(model_dict, title: str):
    coef = np.asarray(model_dict["coef_orig"], dtype=float)
    names = model_dict["feature_names"]
    parts = []
    for c, n in zip(coef, names):
        if abs(c) >= 1e-10:
            parts.append(f"{c:+.6f}·{n}")
    eq = "a = 0" if not parts else "a = " + " ".join(parts).lstrip("+ ")
    print(f"\n{title}\n  {eq}")


# -----------------------------------------------------------------------------
# Simulation / rollout
# -----------------------------------------------------------------------------

def path_errors(pred_path: np.ndarray, gt_path: Optional[np.ndarray]) -> Dict[str, float]:
    if pred_path is None or len(pred_path) == 0 or gt_path is None or len(gt_path) == 0:
        return {"ade": np.nan, "fde": np.nan}
    n = min(len(pred_path), len(gt_path))
    errs = np.linalg.norm(pred_path[:n] - gt_path[:n], axis=1)
    return {"ade": float(np.mean(errs)), "fde": float(errs[-1])}


def velocity_errors(pred_vel: np.ndarray, gt_vel: Optional[np.ndarray]) -> Dict[str, float]:
    if pred_vel is None or len(pred_vel) == 0 or gt_vel is None or len(gt_vel) == 0:
        return {"vade": np.nan, "vfde": np.nan}
    n = min(len(pred_vel), len(gt_vel))
    errs = np.linalg.norm(pred_vel[:n] - gt_vel[:n], axis=1)
    return {"vade": float(np.mean(errs)), "vfde": float(errs[-1])}


def safe_simulate_target_path(
    run_df: pd.DataFrame,
    roi_poly,
    agent_id: int,
    start_frame: int,
    horizon_steps: int,
    model_dict: dict,
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float = DEFAULT_BODY_RADIUS,
):
    track = run_df[run_df["id"] == agent_id].sort_values("frame").reset_index(drop=True)
    if len(track) < 3:
        return None

    frame_values = track["frame"].to_numpy(dtype=int)
    matches = np.where(frame_values == int(start_frame))[0]
    if len(matches) == 0:
        return None
    loc = int(matches[0])

    # Initial state
    start_row = track.iloc[loc].to_dict()
    goal_vec = estimate_goal_from_full_track(track)
    start_row["goalx"] = float(goal_vec[0])
    start_row["goaly"] = float(goal_vec[1])

    if loc > 0:
        prev = track.iloc[loc - 1]
        dt = (float(start_row["frame"]) - float(prev["frame"])) / FPS
        if dt > 0:
            start_row["vx"] = float((float(start_row["x"]) - float(prev["x"])) / dt)
            start_row["vy"] = float((float(start_row["y"]) - float(prev["y"])) / dt)
    elif loc + 1 < len(track):
        nxt = track.iloc[loc + 1]
        dt = (float(nxt["frame"]) - float(start_row["frame"])) / FPS
        if dt > 0:
            start_row["vx"] = float((float(nxt["x"]) - float(start_row["x"])) / dt)
            start_row["vy"] = float((float(nxt["y"]) - float(start_row["y"])) / dt)

    if not np.isfinite(start_row.get("vx", np.nan)) or not np.isfinite(start_row.get("vy", np.nan)):
        start_row["vx"] = 0.0
        start_row["vy"] = 0.0

    current = {
        "x": float(start_row["x"]),
        "y": float(start_row["y"]),
        "vx": float(start_row["vx"]),
        "vy": float(start_row["vy"]),
        "goalx": float(start_row["goalx"]),
        "goaly": float(start_row["goaly"]),
        "id": int(agent_id),
        "frame": int(start_frame),
    }

    pred_points = []
    pred_vels = []
    pred_frames = []

    for step in range(1, int(horizon_steps) + 1):
        frame_now = int(start_frame + (step - 1))
        context_frame = run_df[run_df["frame"] == frame_now].copy()
        if len(context_frame) == 0:
            break

        target_row = {
            "id": int(agent_id),
            "frame": int(frame_now),
            "x": float(current["x"]),
            "y": float(current["y"]),
            "vx": float(current["vx"]),
            "vy": float(current["vy"]),
            "goalx": float(current["goalx"]),
            "goaly": float(current["goaly"]),
        }

        context_rows = []
        for rec in context_frame.to_dict("records"):
            if int(rec["id"]) == int(agent_id):
                continue
            if not point_in_roi(roi_poly, rec["x"], rec["y"]):
                continue
            rr = dict(rec)
            if not np.isfinite(rr.get("vx", np.nan)) or not np.isfinite(rr.get("vy", np.nan)):
                rr["vx"] = 0.0
                rr["vy"] = 0.0
            rr["goalx"] = float(goal_vec[0])
            rr["goaly"] = float(goal_vec[1])
            context_rows.append(rr)

        feat_row = build_feature_row_for_target(
            target_row=target_row,
            context_rows=context_rows,
            roi_poly=roi_poly,
            rho_mode=rho_mode,
            rho_radius=rho_radius,
            rho_fov_deg=rho_fov_deg,
            interaction_basis=interaction_basis,
            interaction_radius=interaction_radius,
            fov_deg=fov_deg,
            heading_source=heading_source,
            body_radius=body_radius,
        )
        if feat_row is None:
            break

        ax = 0.0
        ay = 0.0
        for term, coef in zip(model_dict["feature_names"], model_dict["coef_orig"]):
            ax += float(coef) * float(feat_row.get(f"{term}_x", 0.0))
            ay += float(coef) * float(feat_row.get(f"{term}_y", 0.0))

        a = np.array([ax, ay], dtype=float)

        v_now = np.array([current["vx"], current["vy"]], dtype=float)
        p_now = np.array([current["x"], current["y"]], dtype=float)

        next_v = v_now + a * DT
        next_p = p_now + v_now * DT

        pred_points.append(next_p.copy())
        pred_vels.append(next_v.copy())
        pred_frames.append(frame_now + 1)

        current["x"], current["y"] = float(next_p[0]), float(next_p[1])
        current["vx"], current["vy"] = float(next_v[0]), float(next_v[1])

    if len(pred_points) == 0:
        return None

    pred_path = np.vstack(pred_points)
    pred_vel = np.vstack(pred_vels) if len(pred_vels) else None

    gt_path = []
    gt_vel = []
    for fr in pred_frames:
        row = track[track["frame"] == fr]
        if len(row) == 0:
            break
        gt_path.append(row.iloc[0][["x", "y"]].to_numpy(dtype=float))
        if "vx" in row.columns and np.isfinite(row.iloc[0]["vx"]) and np.isfinite(row.iloc[0]["vy"]):
            gt_vel.append(row.iloc[0][["vx", "vy"]].to_numpy(dtype=float))
    gt_path = np.vstack(gt_path) if len(gt_path) else None
    gt_vel = np.vstack(gt_vel) if len(gt_vel) else None

    start_xy = track.iloc[loc][["x", "y"]].to_numpy(dtype=float)
    pred_with_start = np.vstack([start_xy, pred_path])

    return {
        "agent_id": int(agent_id),
        "start_frame": int(start_frame),
        "raw_path": pred_with_start,
        "pred_path": pred_path,
        "pred_vel": pred_vel,
        "gt_path": gt_path,
        "gt_vel": gt_vel,
        "goal_vec": goal_vec,
    }


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

def choose_agents_for_plot(run_df: pd.DataFrame, n_agents: int, horizon_max: int):
    counts = run_df.groupby("id").size().sort_values(ascending=False)
    candidates = [int(i) for i in counts.index.tolist()]
    chosen = []
    for aid in candidates:
        track = run_df[run_df["id"] == aid].sort_values("frame").reset_index(drop=True)
        sf = pick_start_frame(track, horizon_max=horizon_max)
        if sf is not None:
            chosen.append(aid)
        if len(chosen) >= n_agents:
            break
    return chosen


def density_bin(rho: float, low: float, high: float) -> str:
    if not np.isfinite(rho):
        return "unknown"
    if rho < low:
        return "low"
    if rho < high:
        return "medium"
    return "high"


def evaluate_models(
    run_name: str,
    run_df: pd.DataFrame,
    roi_poly,
    models: Dict[str, dict],
    horizons_steps: Sequence[int],
    sample_agents: Sequence[int],
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float,
    low_rho: float,
    high_rho: float,
):
    step_rows = []
    horizon_rows = []
    max_h = max(int(h) for h in horizons_steps)

    for agent_id in sample_agents:
        track = run_df[run_df["id"] == agent_id].sort_values("frame").reset_index(drop=True)
        if len(track) < max_h + 5:
            continue

        start_frame = pick_start_frame(track, horizon_max=max_h)
        if start_frame is None:
            continue

        rho_start = np.nan
        if "rho" in track.columns:
            row = track[track["frame"] == start_frame]
            if len(row):
                rho_start = float(row.iloc[0]["rho"])

        for model_name in MODEL_ORDER:
            sim = safe_simulate_target_path(
                run_df=run_df,
                roi_poly=roi_poly,
                agent_id=agent_id,
                start_frame=start_frame,
                horizon_steps=max_h,
                model_dict=models[model_name],
                rho_mode=rho_mode,
                rho_radius=rho_radius,
                rho_fov_deg=rho_fov_deg,
                interaction_basis=interaction_basis,
                interaction_radius=interaction_radius,
                fov_deg=fov_deg,
                heading_source=heading_source,
                body_radius=body_radius,
            )
            if sim is None:
                continue

            pred_path = sim["pred_path"]
            pred_vel = sim["pred_vel"]
            gt_path = sim["gt_path"]
            gt_vel = sim["gt_vel"]

            if pred_path is None or gt_path is None:
                continue

            n = min(len(pred_path), len(gt_path))
            if n <= 0:
                continue

            pos_err = np.linalg.norm(pred_path[:n] - gt_path[:n], axis=1)
            if pred_vel is not None and gt_vel is not None:
                m = min(len(pred_vel), len(gt_vel))
                vel_err = np.linalg.norm(pred_vel[:m] - gt_vel[:m], axis=1)
            else:
                vel_err = np.array([])

            # stepwise record
            for step_idx in range(n):
                step_rows.append({
                    "run_name": run_name,
                    "agent_id": int(agent_id),
                    "start_frame": int(start_frame),
                    "step": int(step_idx + 1),
                    "time_sec": float((step_idx + 1) * DT),
                    "model_name": model_name,
                    "rho_start": rho_start,
                    "rho_bin": density_bin(rho_start, low_rho, high_rho),
                    "position_error": float(pos_err[step_idx]),
                    "velocity_error": float(vel_err[step_idx]) if step_idx < len(vel_err) else np.nan,
                })

            # horizon summaries
            for h in horizons_steps:
                hh = int(h)
                if hh <= n:
                    ade = float(np.mean(pos_err[:hh]))
                    fde = float(pos_err[hh - 1])
                    vade = float(np.mean(vel_err[:hh])) if len(vel_err) >= hh else np.nan
                    vfde = float(vel_err[hh - 1]) if len(vel_err) >= hh else np.nan
                    horizon_rows.append({
                        "run_name": run_name,
                        "agent_id": int(agent_id),
                        "start_frame": int(start_frame),
                        "horizon_steps": hh,
                        "horizon_sec": float(hh * DT),
                        "model_name": model_name,
                        "rho_start": rho_start,
                        "rho_bin": density_bin(rho_start, low_rho, high_rho),
                        "ade": ade,
                        "fde": fde,
                        "vade": vade,
                        "vfde": vfde,
                    })

    step_df = pd.DataFrame(step_rows)
    horizon_df = pd.DataFrame(horizon_rows)
    return step_df, horizon_df


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def plot_run_agent_comparison(
    run_name: str,
    run_df: pd.DataFrame,
    roi_poly,
    agent_id: int,
    start_frame: int,
    out_dir: Path,
    models: Dict[str, dict],
    horizons_steps: Sequence[int],
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float,
):
    track = run_df[run_df["id"] == agent_id].sort_values("frame").reset_index(drop=True)
    if len(track) == 0:
        return None

    nplots = len(horizons_steps)
    ncols = 1 if nplots == 1 else 2
    nrows = int(np.ceil(nplots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5.5 * nrows), squeeze=False)
    axes_flat = axes.ravel()

    for ax in axes_flat[nplots:]:
        ax.axis("off")

    full_xy = track[["x", "y"]].to_numpy(dtype=float)
    for ax in axes_flat[:nplots]:
        ax.plot(full_xy[:, 0], full_xy[:, 1], color="0.8", linewidth=2.0, label="Actual trajectory")

    for ax, h in zip(axes_flat, horizons_steps):
        h = int(h)
        gt = track[(track["frame"] >= start_frame) & (track["frame"] <= start_frame + h)][["x", "y"]].to_numpy(dtype=float)
        if len(gt):
            ax.plot(gt[:, 0], gt[:, 1], color="black", linewidth=3.0, label="GT window")
            ax.scatter(gt[0, 0], gt[0, 1], s=28, color="black", zorder=6)
            ax.scatter(gt[-1, 0], gt[-1, 1], s=40, color="black", marker="x", zorder=6)

        start_xy = track[track["frame"] == start_frame][["x", "y"]].iloc[0].to_numpy(dtype=float)
        ax.scatter(start_xy[0], start_xy[1], s=40, color="black", zorder=7)

        styles = {
            "learned": dict(linestyle="--", linewidth=2.0),
            "sfm": dict(linestyle=":", linewidth=2.3),
        }

        for model_name in MODEL_ORDER:
            sim = safe_simulate_target_path(
                run_df=run_df,
                roi_poly=roi_poly,
                agent_id=agent_id,
                start_frame=start_frame,
                horizon_steps=h,
                model_dict=models[model_name],
                rho_mode=rho_mode,
                rho_radius=rho_radius,
                rho_fov_deg=rho_fov_deg,
                interaction_basis=interaction_basis,
                interaction_radius=interaction_radius,
                fov_deg=fov_deg,
                heading_source=heading_source,
                body_radius=body_radius,
            )
            if sim is None:
                continue
            pred = sim["raw_path"]
            if pred is None or len(pred) == 0:
                continue
            ax.plot(pred[:, 0], pred[:, 1], label=model_name, **styles[model_name])
            ax.scatter(pred[0, 0], pred[0, 1], s=18)
            ax.scatter(pred[-1, 0], pred[-1, 1], s=28, marker="x")

        ax.set_title(f"Agent {agent_id} | horizon={h} frames ({h * DT:.2f}s)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(f"{run_name} | Agent {agent_id} | rollout comparison", y=0.995)
    fig.tight_layout()
    out_path = out_dir / f"{sanitize_tag(run_name)}_agent_{agent_id}_comparison.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_error_curves(step_df: pd.DataFrame, out_dir: Path):
    if len(step_df) == 0:
        return
    for metric in ["position_error", "velocity_error"]:
        if metric not in step_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(10, 5))
        for model_name in MODEL_ORDER:
            sub = step_df[step_df["model_name"] == model_name]
            if len(sub) == 0:
                continue
            grp = sub.groupby("step")[metric].mean().reset_index()
            ax.plot(grp["step"], grp[metric], marker="o", label=model_name)
        ax.set_title(f"Mean stepwise {metric.replace('_', ' ')}")
        ax.set_xlabel("step")
        ax.set_ylabel(metric)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{metric}_curve.png", dpi=200)
        plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train on all bidirectional datasets and compare a learned model against an SFM linear baseline."
    )
    parser.add_argument("--data-file", default=None, help="Single run .txt file.")
    parser.add_argument("--data-dir", default=None, help="Directory containing all run .txt files.")
    parser.add_argument("--meta-file", required=True, help="Metadata JSON containing ROI geometry per run.")
    parser.add_argument("--run-name", default=None, help="Override run name for a single data file.")
    parser.add_argument("--out-dir", default="outputs_bidirectional_train_compare")
    parser.add_argument("--position-scale", type=float, default=None, help="Optional manual scale factor for x/y.")

    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Sparsity threshold for learned model.")
    parser.add_argument("--ridge-alpha", type=float, default=1e-5, help="Ridge regularization for the learned model.")

    parser.add_argument("--rho-mode", default="radius", choices=["voronoi", "radius", "front_radius"])
    parser.add_argument("--rho-radius", type=float, default=DEFAULT_DENSITY_RADIUS)
    parser.add_argument("--rho-fov-deg", type=float, default=DEFAULT_FOV_DEG)
    parser.add_argument(
        "--interaction-basis",
        default="front_voronoi12",
        choices=["voronoi1", "voronoi12", "radius", "all", "front_voronoi1", "front_voronoi12", "front_radius", "front_all"],
    )
    parser.add_argument("--interaction-radius", type=float, default=DEFAULT_INTERACTION_RADIUS)
    parser.add_argument("--fov-deg", type=float, default=DEFAULT_FOV_DEG)
    parser.add_argument("--heading-source", default="velocity", choices=["velocity", "goal"])
    parser.add_argument("--body-radius", type=float, default=DEFAULT_BODY_RADIUS)

    parser.add_argument("--horizons", default="6,8,16", help="Comma-separated rollout horizons in frames.")
    parser.add_argument("--n-agents", type=int, default=6, help="Agents to plot per run.")
    parser.add_argument("--low-rho", type=float, default=1.0)
    parser.add_argument("--high-rho", type=float, default=3.0)

    args = parser.parse_args()

    horizons_steps = [int(x) for x in parse_csv_numbers(args.horizons)]
    if not horizons_steps:
        horizons_steps = [6, 8, 16]
    horizon_max = max(horizons_steps)

    run_items = load_runs_from_args(args)
    if not run_items:
        raise RuntimeError("No runs loaded.")

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "plots")

    print(f"Loaded {len(run_items)} run(s).")
    print(f"Velocity estimation: centered difference with ±{VEL_HALF_WINDOW} frames ({2*VEL_HALF_WINDOW}-frame gap).")
    print(f"Rollout horizons (frames): {horizons_steps}")
    print(f"Feature config: rho_mode={args.rho_mode}, interaction_basis={args.interaction_basis}, fov={args.fov_deg}°")
    print(f"Learned-model sparsity threshold: {args.threshold}")

    # Train on all bidirectional runs.
    global_table = build_global_training_table(
        run_items=run_items,
        rho_mode=args.rho_mode,
        rho_radius=args.rho_radius,
        rho_fov_deg=args.rho_fov_deg,
        interaction_basis=args.interaction_basis,
        interaction_radius=args.interaction_radius,
        fov_deg=args.fov_deg,
        heading_source=args.heading_source,
        body_radius=args.body_radius,
    )

    if len(global_table) == 0:
        raise RuntimeError("No usable training rows were created.")

    global_table.to_csv(out_dir / "global_training_table.csv", index=False)
    print(f"Training rows: {len(global_table)}")

    models = {
        "learned": fit_model_from_table(global_table, "learned", threshold=args.threshold, ridge_alpha=args.ridge_alpha),
        "sfm": fit_model_from_table(global_table, "sfm", threshold=args.threshold, ridge_alpha=args.ridge_alpha),
    }

    print_model_equation(models["learned"], "Learned global model")
    print_model_equation(models["sfm"], "SFM baseline (OLS)")

    coef_rows = []
    for name, model in models.items():
        row = {"model_name": name}
        for term, c in zip(model["feature_names"], model["coef_orig"]):
            row[term] = float(c)
        coef_rows.append(row)
    pd.DataFrame(coef_rows).to_csv(out_dir / "model_coefficients.csv", index=False)

    if "rho" in global_table.columns:
        rho_vals = global_table["rho"].dropna().to_numpy(dtype=float)
        if len(rho_vals):
            print(
                f"Global rho stats: mean={np.mean(rho_vals):.4g}, median={np.median(rho_vals):.4g}, p90={np.percentile(rho_vals,90):.4g}"
            )

    all_step_rows = []
    all_horizon_rows = []

    for run_name, run_df, roi_poly, run_meta, data_path in run_items:
        print(f"\nEvaluating run: {run_name}")
        sample_agents = choose_agents_for_plot(run_df, n_agents=args.n_agents, horizon_max=horizon_max)
        print(f"Selected agents: {sample_agents}")

        step_df, horizon_df = evaluate_models(
            run_name=run_name,
            run_df=run_df,
            roi_poly=roi_poly,
            models=models,
            horizons_steps=horizons_steps,
            sample_agents=sample_agents,
            rho_mode=args.rho_mode,
            rho_radius=args.rho_radius,
            rho_fov_deg=args.rho_fov_deg,
            interaction_basis=args.interaction_basis,
            interaction_radius=args.interaction_radius,
            fov_deg=args.fov_deg,
            heading_source=args.heading_source,
            body_radius=args.body_radius,
            low_rho=args.low_rho,
            high_rho=args.high_rho,
        )

        if len(step_df):
            all_step_rows.append(step_df)
        if len(horizon_df):
            all_horizon_rows.append(horizon_df)

        run_plot_dir = out_dir / "plots" / sanitize_tag(run_name)
        ensure_dir(run_plot_dir)

        for agent_id in sample_agents:
            track = run_df[run_df["id"] == agent_id].sort_values("frame").reset_index(drop=True)
            sf = pick_start_frame(track, horizon_max=horizon_max)
            if sf is None:
                continue
            plot_run_agent_comparison(
                run_name=run_name,
                run_df=run_df,
                roi_poly=roi_poly,
                agent_id=agent_id,
                start_frame=sf,
                out_dir=run_plot_dir,
                models=models,
                horizons_steps=horizons_steps,
                rho_mode=args.rho_mode,
                rho_radius=args.rho_radius,
                rho_fov_deg=args.rho_fov_deg,
                interaction_basis=args.interaction_basis,
                interaction_radius=args.interaction_radius,
                fov_deg=args.fov_deg,
                heading_source=args.heading_source,
                body_radius=args.body_radius,
            )

    step_df = pd.concat(all_step_rows, ignore_index=True) if all_step_rows else pd.DataFrame()
    horizon_df = pd.concat(all_horizon_rows, ignore_index=True) if all_horizon_rows else pd.DataFrame()

    if len(step_df):
        step_df.to_csv(out_dir / "stepwise_metrics.csv", index=False)
        summary = (
            step_df.groupby(["model_name", "step"])[["position_error", "velocity_error"]]
            .mean()
            .reset_index()
            .sort_values(["model_name", "step"])
        )
        summary.to_csv(out_dir / "stepwise_summary.csv", index=False)
        plot_error_curves(step_df, out_dir)

    if len(horizon_df):
        horizon_df.to_csv(out_dir / "horizon_metrics.csv", index=False)
        summary_h = (
            horizon_df.groupby(["model_name", "horizon_steps"])[["ade", "fde", "vade", "vfde"]]
            .mean()
            .reset_index()
            .sort_values(["model_name", "horizon_steps"])
        )
        summary_h.to_csv(out_dir / "horizon_summary.csv", index=False)

    manifest = pd.DataFrame({
        "artifact": [
            "global_training_table.csv",
            "model_coefficients.csv",
            "stepwise_metrics.csv",
            "stepwise_summary.csv",
            "horizon_metrics.csv",
            "horizon_summary.csv",
        ]
    })
    manifest.to_csv(out_dir / "artifact_manifest.csv", index=False)

    print(f"\nDone. Results written to: {out_dir}")


if __name__ == "__main__":
    main()
