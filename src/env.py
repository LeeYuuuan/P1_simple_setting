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
    max_steps: int = 30
    pkt_size_bytes: int = 1024
    reward_offset: float = 1000.0
    arrivals_enabled: bool = True



class CollectDataEnv:
    def __init__(self, env_cfg: Optional[EnvCfg] = None, seed: int = 42, reward_offset: float = 1000.0 ):
        self.cfg = env_cfg or EnvCfg()
        self.rng = np.random.default_rng(seed)
        self.scene: Optional[Scene] = None
        self.t: float = 0.0
        self.reward_offset = reward_offset
        self.paths = []
        self.step_id = 0
        self.fix_users = True       
        self._user_cache = None    


        # 关键：在构造期推断维度（不给 scene 留下副作用）
        self._init_dummy_scene()

    def _init_dummy_scene(self) -> None:
        """
        构造一个临时 scene 来推断 obs_dim / act_dim，
        然后清理，避免影响真实 reset()。
        """
        # 1) 准备一套最小可用配置（用你的 dataclass 默认值即可）
        user_cfg = UserGenCfg()     # e.g. n_users=100 ...
        uav_cfg  = UAVGenCfg()      # e.g. n_uavs=3  ...
        grid_cfg = GridCfg()        # e.g. world_size=(400,400)
        as_cfg   = AirshipCfg()     # e.g. pos=(200,200)

        # 2) 用固定 RNG 造一个临时场景（不污染 self.rng 的状态也没关系，直接用 self.rng）
        tmp_scene = generate_scene(
            rng=self.rng,
            user_cfg=user_cfg,
            uav_cfg=uav_cfg,
            grid_cfg=grid_cfg,
            airship_cfg=as_cfg,
        )
        self.scene = tmp_scene

        # 3) 基于当前 _build_observation() 取观测维度
        obs_example = self._build_observation()  # uav_xy(M,2)->flat + last_visit(N,) 组成的一维向量
        self.obs_dim = int(obs_example.size)

        # 4) 动作维度：你的 step() 明确要求每个 UAV 提供 (dx,dy)，即 2 维
        self.act_dim = 2 * len(self.scene.uavs)

        # 5) 清理临时场景，等 reset() 正式重建
        self.scene = None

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
        self.step_id = 0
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
        
       
        if self.fix_users:
            if self._user_cache is None:
                
                xy = self.scene.users_array().copy()
                lam = np.array([u.lam for u in self.scene.users], dtype=np.float32)
                self._user_cache = {"xy": xy, "lam": lam}
            else:
                
                xy, lam = self._user_cache["xy"], self._user_cache["lam"]
                
                for i, u in enumerate(self.scene.users):
                    u.pos[0] = float(xy[i, 0])
                    u.pos[1] = float(xy[i, 1])
                    u.lam = float(lam[i])

        obs = self._build_observation()
       
        
        return obs, {}
    
    def step(self, action: np.ndarray):
        # ---- parse action ----
        uav_xy = self.scene.uavs_array()
        n_uav = len(self.scene.uavs)
        act = np.asarray(action, dtype=np.float32)
        if act.ndim == 1:
            if act.size != 2 * n_uav:
                raise ValueError(f"action length must be {2*n_uav} or shape ({n_uav}, 2), got {act.shape}")
            act = act.reshape(n_uav, 2)
        elif act.shape != (n_uav, 2):
            raise ValueError(f"action.shape must be ({n_uav}, 2) or flat {2*n_uav}, got {act.shape}")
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
        
        # === DEBUG: reward异常检测 ===
        if reward > 2000 or reward < -2000:
            pkt_list = [u.buffer.num_pkts for u in self.scene.users]
            lam_min = min(u.lam for u in self.scene.users)
            lam_max = max(u.lam for u in self.scene.users)
            max_pkts = max(pkt_list)
            avg_pkts = np.mean(pkt_list)
            total_pkts = np.sum(pkt_list)
            print("⚠️ [REWARD ALERT]")
            print(f"step={self.step_id}, reward={reward:.3f}, "
                f"lam_min={lam_min:.3f}, lam_max={lam_max:.3f}")
            print(f"max_pkts={max_pkts}, avg_pkts={avg_pkts:.2f}, total_pkts={total_pkts}")
            print(f"pkt_list[:20]={pkt_list[:20]}")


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

            
        
    

