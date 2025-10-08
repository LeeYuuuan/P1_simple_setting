from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List

import numpy as np
from entities import UAV, User, Packet, Scene
from scene_generator import generate_scene, service_step_all
from config import UserGenCfg, UAVGenCfg, GridCfg, AirshipCfg

@dataclass
class EnvCfg:
    mov_dt_seconds: float = 10.0
    dt_seconds: float = 50.0
    max_steps: int = 100
    pkt_size_bytes: int = 1024
    reward_offset: float = 1000.0
    arrivals_enabled: bool = True


class CollectDataEnv:
    def __init__(self,
                 env_cfg: Optional[EnvCfg] = None,
                 seed: int = 42,
                 reward_offset: float = 500.0
                 ):
        self.cfg = env_cfg or EnvCfg()
        self.rng = np.random.default_rng(seed)
        self.scene: Optional[Scene] = None
        self.t: float = 0.0
        self.reward_offset = reward_offset
        self.paths: List[List[np.ndarray]] = []           # per-UAV trajectories (list of (T_i,2))
        self.step_id: int = 0
    
        
        # self._last_uav_sent: List[int] = []               # bytes per UAV last step
        # self._history_uav_bytes: List[List[int]] = []     # history: (T, n_uavs)

    def _build_observation(self) -> np.ndarray:
        """obs = [uav_x1, uav_y1, ..., uav_xM, uav_yM, last_visit_user_1, ..., last_visit_user_N]"""
        uav_xy = self.scene.uavs_array().astype(np.float32)              # (M,2)
        last_visit = np.array(
            [(u.last_visit if u.last_visit is not None else 0.0) for u in self.scene.users],
            dtype=np.float32
        )                                                           # (N,)
        return np.concatenate([uav_xy.reshape(-1), last_visit], axis=0)
    
    def _compute_reward(self) -> float:
        if not self.scene.users:
            return 0.0
        max_pkts = max(u.buffer.num_pkts for u in self.scene.users)
        return self.reward_offset - float(max_pkts)
    

    def get_info(self) -> dict:
        """Collect current environment statistics."""
        scene = self.scene
        n_users = len(scene.users)
        buffers = np.array([u.buffer.num_pkts for u in scene.users], dtype=np.int32) if n_users > 0 else np.zeros(0, dtype=np.int32)

        return {
            "time_now": float(scene.now),
            "n_users": n_users,
            "sent_bytes_total": getattr(self, "_last_sent_bytes", 0),
            "avg_buffer": float(np.mean(buffers)) if n_users > 0 else 0.0,
            "max_buffer": int(np.max(buffers)) if n_users > 0 else 0,
            "min_buffer": int(np.min(buffers)) if n_users > 0 else 0,
            "total_packets": int(np.sum(buffers)) if n_users > 0 else 0,
        }

    def reset(self,
              user_cfg: UserGenCfg,
              uav_cfg: UAVGenCfg,
              as_cfg: AirshipCfg,
              grid_cfg: GridCfg) -> Tuple[np.ndarray, Dict]:
        
        self.scene = generate_scene(rng = self.rng, 
                                        user_cfg = user_cfg,
                                        uav_cfg = uav_cfg,
                                        grid_cfg = grid_cfg,
                                        airship_cfg = as_cfg)
        self.t = self.scene.now
        # self.step_id = 0
        for u in self.scene.users:
            u.last_visit = 0.0
        self.scene.pkt_size_bytes = self.cfg.pkt_size_bytes
        
        # update dt for generating some pkts
        dt = 60.0
        self.scene.update_time(dt)
        
        # init trajectories with initial positions
        self.paths = [[] for _ in self.scene.uavs]
        for j, v in enumerate(self.scene.uavs):
            self.paths[j].append(np.array(v.pos, dtype=np.float32))  # record the start
        
        obs = self._build_observation()
        return obs, {}
    
    def step(self, action: np.ndarray):
        # ---- parse action ----
        uav_xy = self.scene.uavs_array()
        n_uav = len(self.scene.uavs)
        act = np.asarray(action, dtype=np.float32)
        if act.shape != (n_uav, 2):
            raise ValueError(f"action.shape must be ({n_uav}, 2), got {act.shape}")
        
        # ---- params ----
        w, h = self.scene.gridcfg.world_size
        mov_dt = float(self.cfg.mov_dt_seconds)     # UAV Move      10s
        rx_dt  = float(self.cfg.dt_seconds)         # collects data 50s

        
        # 1) move and Possion arrivals
        for i, v in enumerate(self.scene.uavs):
            v.prev_pos = np.array(v.pos, dtype=np.float32)
            v.pos = v.prev_pos + act[i]
            v.pos[0] = float(np.clip(v.pos[0], 0.0, w))
            v.pos[1] = float(np.clip(v.pos[1], 0.0, h))
        # update time & Piosson arravals
        self.scene.update_time(mov_dt)
        
        # 2) Service
        stats = service_step_all(self.scene, dt=rx_dt)
        sent_bytes_total = int(stats.get("sent_bytes_total", 0))
        self._last_sent_bytes = sent_bytes_total

        # advance time to include arrivals during the 50s reception period
        self.scene.update_time(rx_dt)

        # record trajectory
        for j, v in enumerate(self.scene.uavs):
            self.paths[j].append(np.array(v.pos, dtype=np.float32))

        obs = self._build_observation()

        reward = self._compute_reward() # + 0.001 * sent_bytes_total

        if not hasattr(self, "step_id"):
            self.step_id = 0
        self.step_id += 1
        done = bool(self.step_id >= int(self.cfg.max_steps))

        info = {"sent_bytes_total": sent_bytes_total}
        return obs, reward, done, info
    
    def render(self, show_users: bool = True, show_heatmap: bool = True):
        """Draw UAV trajectories, start/end positions, and coverage."""
        from viz import render_env_scene
        return render_env_scene(self, show_users=show_users, show_heatmap=show_heatmap)

            
        
    

