#!/usr/bin/env python3
from __future__ import annotations

"""
Compare learned-vs-SFM trajectory predictions from a coefficient CSV.

What this script does
---------------------
1) Reads a coefficient CSV with rows like:
      model_name, drive, velocity, alignment, ...
   and builds one coefficient vector per model.

2) Loads one or more bidirectional trajectory runs from a directory
   (or a single data file), together with ROI geometry from the metadata JSON.

3) For each run, chooses one or more agents with sufficiently long tracks.
   For each agent, it simulates rollout predictions for multiple horizons
   (e.g. 6, 8, 16 frames).

4) For each horizon, it plots:
      actual trajectory vs learned-model prediction vs SFM prediction
   and shows MSE + density statistics in the subplot title.

5) Writes:
      - plots to out_dir/plots
      - per-horizon summary CSV
      - per-step rollout CSV

The feature library is intentionally aligned with your existing project:
drive, velocity, alignment, repulsion, contact_repulsion, helbing_repulsion,
phi, and density-modulated variants of those terms.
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

FPS = 16
DT = 1.0 / FPS

DEFAULT_BODY_RADIUS = 0.18
DEFAULT_HELBING_A = 1.0
DEFAULT_HELBING_B = 0.35
DEFAULT_CONTACT_K = 10.0
DEFAULT_REPULSION_CUTOFF = 3.0
DEFAULT_DENSITY_RADIUS = 1.0
DEFAULT_FOV_DEG = 120.0
GOAL_DIR_TRIM_FRAC = 0.15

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


# -----------------------------
# Generic helpers
# -----------------------------

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_tag(text: object) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(text))


def parse_float_list(text: Optional[str]) -> List[float]:
    if text is None:
        return []
    if isinstance(text, (list, tuple, np.ndarray)):
        return [float(x) for x in text]
    s = str(text).strip()
    if not s:
        return []
    s = s.replace(";", ",").replace(" ", ",")
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            out.append(float(tok))
    return out


def read_comment_header(file_path: str) -> List[str]:
    headers: List[str] = []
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
    if "z" in raw.columns:
        raw["z"] = pd.to_numeric(raw["z"], errors="coerce")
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


def _stable_track_segment(pos: np.ndarray, frac: float, from_start: bool = True):
    n = len(pos)
    if n == 0:
        return None
    k = max(1, int(round(frac * n)))
    k = min(k, n)
    segment = pos[:k] if from_start else pos[-k:]
    if len(segment) == 0:
        return None
    return np.nanmedian(segment, axis=0)


def _cardinalize_direction(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    n = np.linalg.norm(vec)
    if n < 1e-12 or not np.isfinite(n):
        return np.array([1.0, 0.0], dtype=float)

    dx, dy = float(vec[0]), float(vec[1])
    adx, ady = abs(dx), abs(dy)
    if adx >= 1.25 * ady:
        return np.array([np.sign(dx) if dx != 0 else 1.0, 0.0], dtype=float)
    if ady >= 1.25 * adx:
        return np.array([0.0, np.sign(dy) if dy != 0 else 1.0], dtype=float)
    return vec / n


def estimate_goal_from_full_track(track_df: pd.DataFrame) -> np.ndarray:
    pos = track_df[["x", "y"]].to_numpy(dtype=float)
    start = _stable_track_segment(pos, GOAL_DIR_TRIM_FRAC, from_start=True)
    end = _stable_track_segment(pos, GOAL_DIR_TRIM_FRAC, from_start=False)
    disp = (end - start) if (start is not None and end is not None) else (pos[-1] - pos[0])

    if np.linalg.norm(disp) < 1e-8 or not np.all(np.isfinite(disp)):
        vmean = np.nanmean(track_df[["vx", "vy"]].to_numpy(dtype=float), axis=0)
        if np.all(np.isfinite(vmean)) and np.linalg.norm(vmean) > 1e-8:
            disp = vmean
        else:
            disp = np.array([1.0, 0.0], dtype=float)

    return _cardinalize_direction(disp)


def compute_agent_goal_direction(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["goalx"] = np.nan
    out["goaly"] = np.nan

    for pid, g in out.groupby("id", sort=False):
        g = g.sort_values("frame")
        pos = g[["x", "y"]].to_numpy(dtype=float)
        vel = g[["vx", "vy"]].to_numpy(dtype=float)

        start = _stable_track_segment(pos, GOAL_DIR_TRIM_FRAC, True)
        end = _stable_track_segment(pos, GOAL_DIR_TRIM_FRAC, False)
        disp = (end - start) if (start is not None and end is not None) else (pos[-1] - pos[0])

        if np.linalg.norm(disp) < 1e-8 or not np.all(np.isfinite(disp)):
            vmean = np.nanmean(vel, axis=0)
            if np.linalg.norm(vmean) > 1e-8 and np.all(np.isfinite(vmean)):
                disp = vmean
            else:
                mx = np.nanmean(vel[:, 0]) if np.any(np.isfinite(vel[:, 0])) else 0.0
                my = np.nanmean(vel[:, 1]) if np.any(np.isfinite(vel[:, 1])) else 0.0
                disp = np.array([1.0 if mx >= 0 else -1.0, 0.0]) if abs(mx) >= abs(my) else np.array([0.0, 1.0 if my >= 0 else -1.0])

        direction = _cardinalize_direction(disp)
        out.loc[g.index, "goalx"] = direction[0]
        out.loc[g.index, "goaly"] = direction[1]

    return out.dropna(subset=["goalx", "goaly"]).reset_index(drop=True)


# -----------------------------
# Metadata / ROI helpers
# -----------------------------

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

    raise ValueError(f"Run '{run_name}' not found in metadata")


def point_in_roi(poly, x, y) -> bool:
    return poly.covers(Point(float(x), float(y)))


def load_runs(data_dir: Optional[str], data_file: Optional[str], meta_file: str, position_scale: Optional[float]) -> List[Tuple[str, pd.DataFrame, object, str]]:
    runs: List[Tuple[str, pd.DataFrame, object, str]] = []

    if data_file:
        path = Path(data_file)
        run_name = path.stem
        df = compute_velocity(load_trajectory_data(str(path), position_scale=position_scale))
        df = compute_agent_goal_direction(df)
        roi_poly, _ = get_run_geometry(meta_file, run_name)
        runs.append((run_name, df, roi_poly, str(path)))
        return runs

    if not data_dir:
        raise ValueError("Provide either --data-dir or --data-file")

    for path in sorted(Path(data_dir).glob("*.txt")):
        run_name = path.stem
        try:
            roi_poly, _ = get_run_geometry(meta_file, run_name)
        except Exception:
            # Try to match by substring against metadata, but if that fails,
            # skip the file rather than crashing.
            try:
                meta = load_metadata(meta_file)
                rr = meta.get("experiment", {}).get("run", [])
                matched = None
                for r in rr:
                    rn = r.get("run_name", "")
                    if run_name in rn or rn in run_name:
                        matched = r
                        break
                if matched is None:
                    continue
                roi_poly = wkt.loads(matched["wkt_geometry"])
            except Exception:
                continue

        df = compute_velocity(load_trajectory_data(str(path), position_scale=position_scale))
        df = compute_agent_goal_direction(df)
        runs.append((run_name, df, roi_poly, str(path)))

    return runs


# -----------------------------
# Geometry / density / features
# -----------------------------

def normalize_vector(vec, fallback=None) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    if vec.shape[0] < 2 or not np.all(np.isfinite(vec[:2])):
        return np.array([1.0, 0.0], dtype=float) if fallback is None else np.asarray(fallback, dtype=float)
    n = np.linalg.norm(vec[:2])
    if n < 1e-12:
        return np.array([1.0, 0.0], dtype=float) if fallback is None else np.asarray(fallback, dtype=float)
    return vec[:2] / n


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

    bounds = roi_poly.bounds
    radius = max(bounds[2] - bounds[0], bounds[3] - bounds[1]) * 10.0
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


def compute_heading_vectors(fdf: pd.DataFrame, heading_source: str = "velocity") -> np.ndarray:
    source = str(heading_source).strip().lower()
    n = len(fdf)
    out = np.zeros((n, 2), dtype=float)

    if source == "goal" and {"goalx", "goaly"}.issubset(fdf.columns):
        vecs = fdf[["goalx", "goaly"]].to_numpy(dtype=float)
        for i in range(n):
            out[i] = normalize_vector(vecs[i])
        return out

    if {"vx", "vy"}.issubset(fdf.columns):
        vecs = fdf[["vx", "vy"]].to_numpy(dtype=float)
        for i in range(n):
            out[i] = normalize_vector(vecs[i])
    else:
        out[:] = np.array([1.0, 0.0], dtype=float)
    return out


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


def compute_density_scalar(
    i,
    coords,
    densities_voronoi,
    heading_vecs,
    rho_mode="radius",
    rho_radius=DEFAULT_DENSITY_RADIUS,
    rho_fov_deg=DEFAULT_FOV_DEG,
):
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
    theta = np.deg2rad(float(rho_fov_deg))
    area = max(0.5 * theta * float(rho_radius) ** 2, 1e-9) if mode == "front_radius" else max(np.pi * float(rho_radius) ** 2, 1e-9)
    return float(count / area)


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
        if d < 1e-12 or not np.isfinite(d):
            continue
        if d > cutoff:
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

    v_i = vel[i]
    vals = []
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
    heading_vecs = compute_heading_vectors(fdf, heading_source=heading_source)
    speeds = np.linalg.norm(vel, axis=1)
    vhat = np.zeros_like(vel)
    nz = speeds > 1e-12
    vhat[nz] = vel[nz] / speeds[nz][:, None]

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
        )
        repulsion = contact_repulsion + helbing_repulsion
        phi = compute_interaction_phi(i, neigh, coords, vel)

    goal = np.array([fdf.loc[i, "goalx"], fdf.loc[i, "goaly"]], dtype=float)
    v = vel[i]

    terms = {
        "drive": goal - v,
        "velocity": -v,
        "alignment": alignment,
        "repulsion": repulsion,
        "contact_repulsion": contact_repulsion,
        "helbing_repulsion": helbing_repulsion,
        "phi": np.array([phi, phi], dtype=float),
        "rho_drive": rho * (goal - v),
        "rho_velocity": rho * (-v),
        "rho_alignment": rho * alignment,
        "rho_repulsion": rho * repulsion,
        "rho_contact_repulsion": rho * contact_repulsion,
        "rho_helbing_repulsion": rho * helbing_repulsion,
        "rho_phi": np.array([rho * phi, rho * phi], dtype=float),
    }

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
        "rho": float(rho),
        "rho_mode": str(rho_mode),
        "rho_radius": float(rho_radius),
        "rho_fov_deg": float(rho_fov_deg),
        "interaction_basis": str(interaction_basis),
        "interaction_radius": float(interaction_radius),
        "fov_deg": float(fov_deg),
        "heading_source": str(heading_source),
        "n_neighbors": int(len(neigh)),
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
        row[f"{name}_x"] = float(vec[0])
        row[f"{name}_y"] = float(vec[1])

    return row


# -----------------------------
# Model loading
# -----------------------------

def load_models_from_csv(csv_path: str) -> Dict[str, dict]:
    df = pd.read_csv(csv_path)
    if "model_name" not in df.columns:
        raise ValueError("Coefficient CSV must contain a 'model_name' column")

    models: Dict[str, dict] = {}
    for _, row in df.iterrows():
        name = str(row["model_name"]).strip()
        coef_map = {}
        for term in BASE_TERMS:
            val = row.get(term, 0.0)
            coef_map[term] = float(val) if pd.notna(val) else 0.0

        models[name] = {
            "model_name": name,
            "feature_names": list(BASE_TERMS),
            "coef_map": coef_map,
            "coef_array": np.array([coef_map[t] for t in BASE_TERMS], dtype=float),
        }
    return models


def apply_model(feature_row: dict, model: dict) -> np.ndarray:
    ax = 0.0
    ay = 0.0
    for term, coef in model["coef_map"].items():
        ax += float(coef) * float(feature_row.get(f"{term}_x", 0.0))
        ay += float(coef) * float(feature_row.get(f"{term}_y", 0.0))
    return np.array([ax, ay], dtype=float)


# -----------------------------
# Rollout / evaluation
# -----------------------------

def contiguous_segments(track_df: pd.DataFrame) -> List[pd.DataFrame]:
    if len(track_df) == 0:
        return []
    track_df = track_df.sort_values("frame").reset_index(drop=True)
    segments = []
    start = 0
    frames = track_df["frame"].to_numpy(dtype=int)
    for i in range(1, len(track_df)):
        if frames[i] != frames[i - 1] + 1:
            segments.append(track_df.iloc[start:i].copy())
            start = i
    segments.append(track_df.iloc[start:].copy())
    return segments


def pick_start_frame(track_df: pd.DataFrame, horizon_max: int) -> Optional[int]:
    if len(track_df) == 0:
        return None

    segments = contiguous_segments(track_df)
    if not segments:
        return None

    viable = [seg for seg in segments if len(seg) > horizon_max + 2]
    seg = max(viable, key=len) if viable else max(segments, key=len)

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


def choose_agents_with_valid_horizon(run_df: pd.DataFrame, n_agents: int, horizon_max: int) -> List[int]:
    counts = run_df.groupby("id").size().sort_values(ascending=False)
    candidates = [int(i) for i in counts.index.tolist()]
    chosen = []
    for aid in candidates:
        track = run_df[run_df["id"] == aid].sort_values("frame").reset_index(drop=True)
        if pick_start_frame(track, horizon_max=horizon_max) is not None:
            chosen.append(aid)
        if len(chosen) >= n_agents:
            break
    return chosen


def path_mse(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    if pred_xy is None or gt_xy is None or len(pred_xy) == 0 or len(gt_xy) == 0:
        return float("nan")
    n = min(len(pred_xy), len(gt_xy))
    se = np.sum((pred_xy[:n] - gt_xy[:n]) ** 2, axis=1)
    return float(np.mean(se))


def simulate_rollout(
    run_df: pd.DataFrame,
    roi_poly,
    agent_id: int,
    start_frame: int,
    horizon_steps: int,
    model: dict,
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float,
) -> Optional[dict]:
    track = run_df[run_df["id"] == agent_id].sort_values("frame").reset_index(drop=True)
    if len(track) < 3:
        return None

    frame_values = track["frame"].to_numpy(dtype=int)
    matches = np.where(frame_values == int(start_frame))[0]
    if len(matches) == 0:
        return None
    loc = int(matches[0])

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

    pred_points = [np.array([current["x"], current["y"]], dtype=float)]
    pred_frames = [int(start_frame)]
    densities = []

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

        densities.append(float(feat_row["rho"]))
        a = apply_model(feat_row, model)

        v_now = np.array([current["vx"], current["vy"]], dtype=float)
        p_now = np.array([current["x"], current["y"]], dtype=float)

        next_v = v_now + a * DT
        next_p = p_now + v_now * DT

        pred_points.append(next_p.copy())
        pred_frames.append(frame_now + 1)

        current["x"], current["y"] = float(next_p[0]), float(next_p[1])
        current["vx"], current["vy"] = float(next_v[0]), float(next_v[1])

    if len(pred_points) <= 1:
        return None

    pred_xy = np.vstack(pred_points)

    gt_points = []
    for fr in pred_frames:
        row = track[track["frame"] == fr]
        if len(row) == 0:
            break
        gt_points.append(row.iloc[0][["x", "y"]].to_numpy(dtype=float))
    gt_xy = np.vstack(gt_points) if len(gt_points) else None

    return {
        "agent_id": int(agent_id),
        "start_frame": int(start_frame),
        "pred_xy": pred_xy,
        "gt_xy": gt_xy,
        "density_mean": float(np.mean(densities)) if densities else float("nan"),
        "density_min": float(np.min(densities)) if densities else float("nan"),
        "density_max": float(np.max(densities)) if densities else float("nan"),
    }


# -----------------------------
# Plotting
# -----------------------------

def plot_agent_comparison(
    run_name: str,
    agent_id: int,
    run_df: pd.DataFrame,
    roi_poly,
    start_frame: int,
    horizons: Sequence[int],
    models: Dict[str, dict],
    model_names: Sequence[str],
    out_dir: Path,
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float,
) -> List[dict]:
    track = run_df[run_df["id"] == agent_id].sort_values("frame").reset_index(drop=True)
    frame_set = set(track["frame"].tolist())
    actual_xy_all = track[["x", "y"]].to_numpy(dtype=float)

    nplots = len(horizons)
    ncols = 1 if nplots == 1 else 2
    nrows = int(np.ceil(nplots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5.8 * nrows), squeeze=False)
    axes_flat = axes.ravel()

    for ax in axes_flat[nplots:]:
        ax.axis("off")

    summary_rows = []

    for ax in axes_flat[:nplots]:
        ax.plot(actual_xy_all[:, 0], actual_xy_all[:, 1], color="0.8", linewidth=2.0, label="Actual trajectory")

    for ax, h in zip(axes_flat, horizons):
        end_frame = int(start_frame + h)
        horizon_label = f"{h} frames ({h / FPS:.3f} s)"

        if end_frame not in frame_set:
            ax.set_title(f"{horizon_label} | GT unavailable")
            ax.axis("off")
            continue

        gt = track[(track["frame"] >= start_frame) & (track["frame"] <= end_frame)][["x", "y"]].to_numpy(dtype=float)
        if len(gt):
            ax.plot(gt[:, 0], gt[:, 1], color="black", linewidth=3.0, label="GT window")
            ax.scatter(gt[0, 0], gt[0, 1], s=30, color="black", zorder=5)
            ax.scatter(gt[-1, 0], gt[-1, 1], s=38, color="black", marker="x", zorder=5)

        start_xy = track[track["frame"] == start_frame][["x", "y"]].iloc[0].to_numpy(dtype=float)
        ax.scatter(start_xy[0], start_xy[1], s=40, color="black", zorder=6)

        title_bits = [horizon_label]
        density_means = []

        for model_name in model_names:
            sim = simulate_rollout(
                run_df=run_df,
                roi_poly=roi_poly,
                agent_id=agent_id,
                start_frame=start_frame,
                horizon_steps=h,
                model=models[model_name],
                rho_mode=rho_mode,
                rho_radius=rho_radius,
                rho_fov_deg=rho_fov_deg,
                interaction_basis=interaction_basis,
                interaction_radius=interaction_radius,
                fov_deg=fov_deg,
                heading_source=heading_source,
                body_radius=body_radius,
            )
            if sim is None or sim["pred_xy"] is None or len(sim["pred_xy"]) == 0:
                continue

            pred = sim["pred_xy"]
            mse = path_mse(pred, gt[: len(pred)] if gt is not None else None)
            density_means.append(sim["density_mean"])

            ax.plot(pred[:, 0], pred[:, 1], linestyle="--", linewidth=2.0, label=f"{model_name} (MSE={mse:.4g})")

            summary_rows.append({
                "run_name": run_name,
                "agent_id": int(agent_id),
                "start_frame": int(start_frame),
                "horizon_frames": int(h),
                "horizon_seconds": float(h / FPS),
                "model_name": model_name,
                "mse": float(mse),
                "density_mean": sim["density_mean"],
                "density_min": sim["density_min"],
                "density_max": sim["density_max"],
                "n_pred_points": int(len(pred)),
            })

        if density_means:
            title_bits.append(f"ρ(avg across models)={np.mean(density_means):.3f}")
        else:
            title_bits.append("ρ(avg)=nan")

        if len(summary_rows) > 0:
            recent = [r for r in summary_rows if r["run_name"] == run_name and r["agent_id"] == int(agent_id) and r["horizon_frames"] == int(h)]
            learned = next((r for r in recent if r["model_name"] == "learned"), None)
            sfm = next((r for r in recent if r["model_name"] == "sfm"), None)
            if learned:
                title_bits.append(f"learned MSE={learned['mse']:.4g}")
            if sfm:
                title_bits.append(f"sfm MSE={sfm['mse']:.4g}")
            if recent:
                all_rhos = [r["density_mean"] for r in recent if np.isfinite(r["density_mean"])]
                if all_rhos:
                    title_bits.append(f"ρ range≈[{min(all_rhos):.3f}, {max(all_rhos):.3f}]")

        ax.set_title("\n".join(title_bits), fontsize=10)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, max(1, len(labels))), frameon=False)
    fig.suptitle(f"{run_name} | agent {agent_id} | start frame {start_frame}", fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_dir = ensure_dir(out_dir)
    fname = f"{sanitize_tag(run_name)}_agent_{agent_id}_start_{start_frame}.png"
    fig.savefig(out_dir / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return summary_rows


def run_analysis(
    runs: List[Tuple[str, pd.DataFrame, object, str]],
    models: Dict[str, dict],
    out_dir: Path,
    horizons: Sequence[int],
    n_agents: int,
    rho_mode: str,
    rho_radius: float,
    rho_fov_deg: float,
    interaction_basis: str,
    interaction_radius: float,
    fov_deg: float,
    heading_source: str,
    body_radius: float,
):
    plots_dir = ensure_dir(out_dir / "plots")
    summary_rows: List[dict] = []
    step_rows: List[dict] = []

    if "learned" not in models or "sfm" not in models:
        print("Warning: expected rows named 'learned' and 'sfm' in the coefficient CSV.")
        print("Available models:", ", ".join(models.keys()))

    horizon_max = max(horizons)

    for run_name, run_df, roi_poly, path in runs:
        agents = choose_agents_with_valid_horizon(run_df, n_agents=n_agents, horizon_max=horizon_max)
        if not agents:
            print(f"[skip] {run_name}: no agents with sufficient track length.")
            continue

        print(f"[run] {run_name} | agents={agents}")
        for agent_id in agents:
            track = run_df[run_df["id"] == agent_id].sort_values("frame").reset_index(drop=True)
            start_frame = pick_start_frame(track, horizon_max=horizon_max)
            if start_frame is None:
                continue

            rows = plot_agent_comparison(
                run_name=run_name,
                agent_id=agent_id,
                run_df=run_df,
                roi_poly=roi_poly,
                start_frame=start_frame,
                horizons=horizons,
                models=models,
                model_names=["learned", "sfm"],
                out_dir=plots_dir,
                rho_mode=rho_mode,
                rho_radius=rho_radius,
                rho_fov_deg=rho_fov_deg,
                interaction_basis=interaction_basis,
                interaction_radius=interaction_radius,
                fov_deg=fov_deg,
                heading_source=heading_source,
                body_radius=body_radius,
            )
            summary_rows.extend(rows)

            # Save stepwise detailed records for this agent / run / start frame.
            for h in horizons:
                sim_learned = simulate_rollout(
                    run_df=run_df,
                    roi_poly=roi_poly,
                    agent_id=agent_id,
                    start_frame=start_frame,
                    horizon_steps=h,
                    model=models["learned"],
                    rho_mode=rho_mode,
                    rho_radius=rho_radius,
                    rho_fov_deg=rho_fov_deg,
                    interaction_basis=interaction_basis,
                    interaction_radius=interaction_radius,
                    fov_deg=fov_deg,
                    heading_source=heading_source,
                    body_radius=body_radius,
                )
                sim_sfm = simulate_rollout(
                    run_df=run_df,
                    roi_poly=roi_poly,
                    agent_id=agent_id,
                    start_frame=start_frame,
                    horizon_steps=h,
                    model=models["sfm"],
                    rho_mode=rho_mode,
                    rho_radius=rho_radius,
                    rho_fov_deg=rho_fov_deg,
                    interaction_basis=interaction_basis,
                    interaction_radius=interaction_radius,
                    fov_deg=fov_deg,
                    heading_source=heading_source,
                    body_radius=body_radius,
                )

                if sim_learned is not None:
                    pred = sim_learned["pred_xy"]
                    gt = sim_learned["gt_xy"]
                    n = min(len(pred), len(gt)) if gt is not None else len(pred)
                    for k in range(n):
                        step_rows.append({
                            "run_name": run_name,
                            "agent_id": agent_id,
                            "start_frame": start_frame,
                            "horizon_frames": h,
                            "model_name": "learned",
                            "step_index": k,
                            "frame": start_frame + k,
                            "pred_x": float(pred[k, 0]),
                            "pred_y": float(pred[k, 1]),
                            "gt_x": float(gt[k, 0]) if gt is not None else np.nan,
                            "gt_y": float(gt[k, 1]) if gt is not None else np.nan,
                            "squared_error": float(np.sum((pred[k] - gt[k]) ** 2)) if gt is not None else np.nan,
                        })
                if sim_sfm is not None:
                    pred = sim_sfm["pred_xy"]
                    gt = sim_sfm["gt_xy"]
                    n = min(len(pred), len(gt)) if gt is not None else len(pred)
                    for k in range(n):
                        step_rows.append({
                            "run_name": run_name,
                            "agent_id": agent_id,
                            "start_frame": start_frame,
                            "horizon_frames": h,
                            "model_name": "sfm",
                            "step_index": k,
                            "frame": start_frame + k,
                            "pred_x": float(pred[k, 0]),
                            "pred_y": float(pred[k, 1]),
                            "gt_x": float(gt[k, 0]) if gt is not None else np.nan,
                            "gt_y": float(gt[k, 1]) if gt is not None else np.nan,
                            "squared_error": float(np.sum((pred[k] - gt[k]) ** 2)) if gt is not None else np.nan,
                        })

    summary_df = pd.DataFrame(summary_rows)
    steps_df = pd.DataFrame(step_rows)

    summary_csv = out_dir / "summary_metrics.csv"
    steps_csv = out_dir / "stepwise_predictions.csv"
    summary_df.to_csv(summary_csv, index=False)
    steps_df.to_csv(steps_csv, index=False)

    print(f"\nSaved summary metrics to: {summary_csv}")
    print(f"Saved stepwise predictions to: {steps_csv}")
    print(f"Saved plots to: {plots_dir}")

    if len(summary_df):
        pivot = summary_df.pivot_table(
            index=["run_name", "agent_id", "horizon_frames"],
            columns="model_name",
            values="mse",
            aggfunc="mean",
        ).reset_index()
        print("\nMSE summary (mean per run/agent/horizon):")
        print(pivot.to_string(index=False))
    else:
        print("No valid simulations were produced.")


# -----------------------------
# CLI
# -----------------------------

def build_arg_parser():
    p = argparse.ArgumentParser(description="Compare learned-vs-SFM trajectory predictions from a coefficient CSV.")
    p.add_argument("--coef-csv", required=True, help="CSV with model_name and coefficient columns.")
    p.add_argument("--data-dir", default=None, help="Directory containing trajectory .txt files.")
    p.add_argument("--data-file", default=None, help="Single trajectory .txt file.")
    p.add_argument("--meta-file", required=True, help="Metadata JSON with WKT ROI geometry.")
    p.add_argument("--out-dir", default="results_compare", help="Output directory.")
    p.add_argument("--position-scale", type=float, default=None, help="Optional manual scale factor for x/y.")
    p.add_argument("--rho-mode", choices=["voronoi", "radius", "front_radius"], default="radius")
    p.add_argument("--rho-radius", type=float, default=DEFAULT_DENSITY_RADIUS)
    p.add_argument("--rho-fov-deg", type=float, default=DEFAULT_FOV_DEG)
    p.add_argument(
        "--interaction-basis",
        choices=["voronoi1", "voronoi12", "radius", "all", "front_voronoi1", "front_voronoi12", "front_radius", "front_all"],
        default="front_voronoi12",
    )
    p.add_argument("--interaction-radius", type=float, default=DEFAULT_DENSITY_RADIUS)
    p.add_argument("--fov-deg", type=float, default=DEFAULT_FOV_DEG)
    p.add_argument("--heading-source", choices=["velocity", "goal"], default="velocity")
    p.add_argument("--body-radius", type=float, default=DEFAULT_BODY_RADIUS)
    p.add_argument("--horizons", default="6,8,16", help="Comma-separated horizons in frames.")
    p.add_argument("--n-agents", type=int, default=2, help="How many agents to evaluate per run.")
    return p


def main():
    args = build_arg_parser().parse_args()

    horizons = [int(x) for x in parse_float_list(args.horizons)]
    if not horizons:
        horizons = [6, 8, 16]
    horizons = sorted(set(horizons))

    out_dir = ensure_dir(Path(args.out_dir))
    models = load_models_from_csv(args.coef_csv)
    runs = load_runs(args.data_dir, args.data_file, args.meta_file, args.position_scale)

    print(f"Loaded {len(runs)} run(s).")
    print("Horizons (frames):", horizons)
    print(f"Feature config: rho_mode={args.rho_mode}, interaction_basis={args.interaction_basis}, fov={args.fov_deg}°")
    print("Models loaded:", ", ".join(models.keys()))

    run_analysis(
        runs=runs,
        models=models,
        out_dir=out_dir,
        horizons=horizons,
        n_agents=args.n_agents,
        rho_mode=args.rho_mode,
        rho_radius=args.rho_radius,
        rho_fov_deg=args.rho_fov_deg,
        interaction_basis=args.interaction_basis,
        interaction_radius=args.interaction_radius,
        fov_deg=args.fov_deg,
        heading_source=args.heading_source,
        body_radius=args.body_radius,
    )


if __name__ == "__main__":
    main()
