# replay_buffer.py
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity, state_dim, action_dim):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity,), dtype=np.float32)       # 1D
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)         # 1D

    def add(self, s, a, r, s2, d):
        idx = self.ptr % self.capacity
        self.state[idx] = s
        self.action[idx] = a
        self.reward[idx] = r
        self.next_state[idx] = s2
        self.done[idx] = d
        self.ptr += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idxs = np.random.choice(self.size, batch_size, replace=False)
        return (
            self.state[idxs],          # (B,S)
            self.action[idxs],         # (B,A)
            self.reward[idxs],         # (B,)
            self.next_state[idxs],     # (B,S)
            self.done[idxs],           # (B,)
        )

    def __len__(self):
        return self.size
