
# scene_generator.py
from __future__ import annotations
from typing import Tuple, Optional, List, Dict
import numpy as np

from config import UserGenCfg, UAVGenCfg, GridCfg, AirshipCfg
from entities import User, UserBuffer, UAV, Scene, Packet


def sample_user_positions(cfg: UserGenCfg, 
                          rng: np.random.Generator, 
                          world_size: Tuple[float, float]) -> np.ndarray:
    cfg.validate()
    w, h = world_size
    n_users = int(cfg.n_users)
    n_clustered = int(round(cfg.cluster_ratio * n_users))
    n_uniform = n_users - n_clustered
    n_clusters = cfg.n_clusters
    
    pts: List[np.ndarray] = []

    # ---- clustered users ----
    if n_clustered > 0:
        
        sigma = cfg.cluster_std
        margin_x = 3 * sigma
        margin_y = 3 * sigma
        centers = np.column_stack([
            rng.uniform(margin_x, w - margin_x, n_clusters),
            rng.uniform(margin_y, h - margin_y, n_clusters)
            ])
        cfg.hotspots = centers
        counts = np.full(n_clusters, n_clustered // n_clusters)
        counts[: n_clustered % n_clusters] += 1
        
        for k in range(n_clusters):
            cx, cy = centers[k]
            nk = counts[k]
            x = rng.normal(cx, sigma, nk)
            y = rng.normal(cy, sigma, nk)
            pts.append(np.column_stack([x, y]))
    
    # ---- uniform background users ----
    if n_uniform > 0:
        xu = rng.uniform(0.0, w, n_uniform)
        yu = rng.uniform(0.0, h, n_uniform)
        pts.append(np.column_stack([xu, yu]))

    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    
    pts = np.vstack(pts).astype(np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0.0, w)
    pts[:, 1] = np.clip(pts[:, 1], 0.0, h)
    return pts


def sample_uav_positions(cfg: UAVGenCfg, 
                         ori_pos: Tuple[float, float]) -> np.ndarray:
    cfg.validate()
    as_x, as_y = ori_pos
    
    n = int(cfg.n_uavs)
    # min_sep2 = float(cfg.min_sep) ** 2
    pts = np.column_stack([
        np.full(n, as_x),
        np.full(n, as_y)
    ])
    return pts


def assign_user_lambda(user_pts: np.ndarray, cfg, rng: np.random.Generator) -> np.ndarray:
    """
    Assign lambda to each user based on distance to hotspots.
    Users near hotspots get higher lambda values.
    """
    lam_min, lam_max = cfg.lam_range
    sigma = cfg.cluster_std
    hotspots = cfg.hotspots
    n = len(user_pts)

    # If no hotspots defined, assign uniformly
    if hotspots.size == 0:
        return rng.uniform(lam_min, lam_max, n)

    radius = 3 * sigma
    lam = np.empty(n, dtype=np.float32)

    for i, (x, y) in enumerate(user_pts):
        d2 = np.sum((hotspots - np.array([x, y])) ** 2, axis=1)
        if np.min(d2) <= radius ** 2:
            dist = np.sqrt(np.min(d2))
            weight = np.exp(-dist**2 / (2 * sigma**2))
            lam[i] = lam_min + (lam_max - lam_min) * weight
        else:
            lam[i] = rng.uniform(lam_min, lam_max)
    return lam

    
def build_user_entities(
    user_xy: np.ndarray,
    user_lambda: np.ndarray,
    buffer_capacity_pkts: Optional[int] = None,
) -> List[User]:
    """Create List[User] aligned to user_xy, each with a buffer and a lambda."""
    assert user_xy.shape[0] == user_lambda.shape[0], "Mismatch in user count / lambda length"
    users: List[User] = []
    for i in range(user_xy.shape[0]):
        buf = UserBuffer(capacity_pkts=buffer_capacity_pkts)
        u = User(pos=user_xy[i].astype(np.float32), buffer=buf, lam=float(user_lambda[i]))
        users.append(u)
    return users

def build_uav_entities(uav_xy: np.ndarray, cfg: UAVGenCfg) -> List[UAV]:
    """Create List[UAV] aligned to uav_xy with cfg-provided service parameters."""
    uavs: List[UAV] = []
    for i in range(uav_xy.shape[0]):
        uavs.append(UAV(
            pos=uav_xy[i].astype(np.float32),
            cov_radius=float(cfg.cov_radius),
            base_rate=float(cfg.base_rate),
            battery=1.0,
            prev_pos=None
        ))
    return uavs


def generate_scene(
        rng: np.random.Generator,
        user_cfg: UserGenCfg,
        uav_cfg: UAVGenCfg,
        grid_cfg: GridCfg,
        airship_cfg: AirshipCfg) -> Scene:
    
    world_size = grid_cfg.world_size

    # ---- user ----
    user_pts = sample_user_positions(cfg=user_cfg, rng=rng, world_size=world_size)
    user_lambda = assign_user_lambda(user_pts=user_pts, cfg=user_cfg, rng=rng)
    users = build_user_entities(user_xy=user_pts, user_lambda=user_lambda)

    # ---- UAV ----
    uav_pts = sample_uav_positions(cfg=uav_cfg, ori_pos=airship_cfg.pos)
    uavs = build_uav_entities(uav_xy=uav_pts, cfg=uav_cfg)

    scene = Scene(gridcfg=grid_cfg, users=users, uavs=uavs, rng=rng)
    return scene



def service_step_all(scene, dt: float):
    """
    For each UAV, serve *all* users within coverage simultaneously for duration dt.
    Split base_rate equally among covered users.
    """
    now = scene.now
    user_xy = scene.users_array()
    sent_total = 0
    per_uav_bytes = []

    if not scene.uavs or not scene.users:
        return {"sent_bytes_total": 0, "per_uav_bytes": []}


    for v in scene.uavs:
        d = np.hypot(user_xy[:,0] - v.pos[0], user_xy[:,1] - v.pos[1])
        covered = np.where(d <= float(v.cov_radius))[0]
        if covered.size == 0:
            per_uav_bytes.append(0)
            continue

        prb_budget = getattr(v, "prb_budget", 25)

        m = covered.size
        per_user_rate = float(v.base_rate) if m <= prb_budget else float(v.base_rate) * (prb_budget / m)

        sent_v = 0
        for idx in covered:
            u = scene.users[int(idx)]
            sent_bytes, _ = u.buffer.transmit_step(
                rate_bytes_per_dt=per_user_rate,
                dt=float(dt),
                now=now
            )
            if sent_bytes > 0:
                u.last_visit = 0.0
            sent_v += sent_bytes

        per_uav_bytes.append(int(sent_v))
        sent_total += sent_v

    return {"sent_bytes_total": int(sent_total), "per_uav_bytes": per_uav_bytes}
