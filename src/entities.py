
# entities.py
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Deque
from collections import deque
import numpy as np
import matplotlib.pyplot as plt

from config import GridCfg

# Type aliases
Vec2 = np.ndarray   # shape (2,)
Points = np.ndarray # shape (N, 2)


@dataclass
class Packet:
    id: int
    size_bytes: int
    generate_time: float

class UserBuffer:

    def __init__(self, capacity_pkts: Optional[int] = None):
        self.q: Deque[Packet] = deque()
        self.capacity_pkts = capacity_pkts
        self.total_enqueued_pkts = 0
        self.total_dropped_pkts = 0

    @property
    def num_pkts(self) -> int:
        return len(self.q)
    
    @property
    def size_bytes(self) -> int:
        return sum(p.size_bytes for p in self.q)
    
    def enqueue(self, pkt: Packet) -> bool:
        """Enqueue a packet; return False if dropped due to capacity."""
        if (self.capacity_pkts is None) or (len(self.q) < self.capacity_pkts):
            self.q.append(pkt)
            self.total_enqueued_pkts += 1
            return True
        else:
            self.total_dropped_pkts += 1
            return False
    
    def transmit_step(
        self,
        rate_bytes_per_dt: float,
        dt: float,
        now: float
    ) -> Tuple[int, List[Tuple[Packet, float]]]:
        """
        Greedy service: transmit whole packets in order until budget is exhausted.
        Returns (sent_bytes, [(packet, sojourn_time), ...]).
        """
        budget_bytes = int(rate_bytes_per_dt * dt)
        sent_bytes = 0
        completed: List[Tuple[Packet, float]] = []
        while self.q and budget_bytes > 0:
            head = self.q[0]
            if head.size_bytes <= budget_bytes:
                self.q.popleft()
                budget_bytes -= head.size_bytes
                sent_bytes += head.size_bytes
                completed.append((head, now - head.generate_time))
            else:
                break
        return sent_bytes, completed


@dataclass
class User:
    """User entity with position, traffic buffer, and Poisson arrival rate λ."""
    pos: Vec2
    buffer: UserBuffer
    lam: float = 0.0
    last_visit: Optional[float] = None   # leave None at init; set by the simulator


@dataclass
class UAV:
    """UAV entity with position and simple service parameters."""
    pos: Vec2
    cov_radius: float = 10.0
    base_rate: float = 1.0
    battery: float = 1.0
    prev_pos: Optional[Vec2] = None


@dataclass
class Scene:
    """
    Scene now stores runtime entities directly:
      - users: List[User]
      - uavs : List[UAV]
    For visualization, helper methods expose numpy arrays of positions.
    """
    gridcfg: GridCfg = GridCfg()
    users: List[User] = field(default_factory=list)
    uavs:  List[UAV]  = field(default_factory=list)
    now: float = 0.0
    rng: Optional[np.random.Generator] = None
    pkt_size_bytes: int = 1024
    


    @property
    def world_size(self) -> float:
        W, H = self.gridcfg.world_size
        return float(W), float(H)
    
    def users_array(self) -> Points:
        """Return user coordinates as an (N,2) float32 array."""
        if not self.users:
            return np.zeros((0, 2), dtype=np.float32)
        return np.stack([u.pos for u in self.users], axis=0).astype(np.float32)

    def uavs_array(self) -> Points:
        """Return UAV coordinates as an (M,2) float32 array."""
        if not self.uavs:
            return np.zeros((0, 2), dtype=np.float32)
        return np.stack([v.pos for v in self.uavs], axis=0).astype(np.float32)
    
    def lam_array(self) -> np.ndarray:
        """Return all users' lambda values as a 1D float32 array."""
        if not self.users:
            return np.zeros((0,), dtype=np.float32)
        return np.array([u.lam for u in self.users], dtype=np.float32)
    
    def buffer_array(self) -> np.ndarray:
        """Return current queued packet count for each user."""
        if not self.users:
            return np.zeros((0,), dtype=np.int32)
        return np.array([u.buffer.num_pkts for u in self.users], dtype=np.int32)
        
    def render(self, show_heatmap: bool = True, show_labels = True, ax = None):

        from viz import viz_users_with_lambda
        return viz_users_with_lambda(self, ax=ax, show_heatmap=show_heatmap, show_labels=show_labels)
    
    # entities.py  — replace Scene.update_time with this version
    def update_time(self, dt: float):
        """
        Advance global time and generate Poisson arrivals inline.
        - dt: seconds
        Effects:
        * self.now += dt
        * For each user with rate lam, enqueue Poisson(lam*dt) packets with generate_time=old_now
        * u.last_visit += dt  (for all users)
        """
        if dt <= 0:
            return

        # ensure clock
        now = float(getattr(self, "now", 0.0))
        self.now = now  # make sure it exists

        # guard for missing deps
        if not hasattr(self, "users") or len(self.users) == 0:
            self.now = now + float(dt)
            return
        if not hasattr(self, "rng"):
            raise AttributeError("Scene.rng not set")
        if not hasattr(self, "pkt_size_bytes"):
            raise AttributeError("Scene.pkt_size_bytes not set")

        # Poisson arrivals per user over [now, now+dt)
        lams = np.array([max(0.0, float(u.lam)) for u in self.users], dtype=np.float64)
        ks = self.rng.poisson(lams * float(dt)) if lams.size > 0 else []

        

        for u, k in zip(self.users, ks):
            # enqueue k packets stamped at current 'now'
            for _ in range(int(k)):
                u.buffer.enqueue(
                    Packet(
                        id=-1,
                        size_bytes=int(self.pkt_size_bytes),
                        generate_time=now,
                    )
                )
            # advance last-visit timer regardless of k
            u.last_visit = (u.last_visit or 0.0) + float(dt)

        # advance global time
        self.now = now + float(dt)

        

