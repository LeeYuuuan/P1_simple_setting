
# config.py
from dataclasses import dataclass, replace, asdict, field
from typing import Dict, Any, Tuple, Optional
import numpy as np


@dataclass(frozen=True)
class GridCfg:

    world_size: Tuple[float, float] = (400.0, 400.0) # meters

    def validate(self) -> None:
        w, h = self.world_size
        assert h > 0 and w > 0, "world_size must be positive"
        

@dataclass
class UserGenCfg:
    n_users: int = 100
    cluster_ratio: float = 0.7
    n_clusters: int = 4
    cluster_std: float = 20.0
    lam_mode: str = "mixture"
    lam_range: Tuple[float, float] = (0.08, 0.35)
    hotspots: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    hotspot_sigma: float = 0.35

    def validate(self) -> None:
        assert 0 <= self.cluster_ratio <= 1
        assert self.n_users > 0 and self.n_clusters > 0
        assert self.cluster_std >= 0


@dataclass(frozen=True)
class UAVGenCfg:
    n_uavs: int = 3
    # min_sep: float = 0.4
    cov_radius: float = 57.0
    base_rate: float = 32_000 # bytes/s
    max_mov_distance: float = 100.0
    prb_budget: int = 25

    def validate(self) -> None:

        assert self.n_uavs > 0
        assert self.cov_radius >=0 and self.base_rate >= 0
        assert self.max_mov_distance >= 0 and self.prb_budget >= 0
        # assert self.min_sep >= 0 and self.cov_radius >= 0 and self.base_rate >= 0
@dataclass(frozen=True)
class AirshipCfg:
    pos: Tuple[float, float] = (200.0, 200.0) 
