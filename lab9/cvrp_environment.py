import numpy as np
import gymnasium as gym
from gymnasium import spaces

N_CUSTOMERS = 12
CAPACITY = 24
MAX_DEMAND = 9
SLOT_FEATURES = 7
GLOBAL_FEATURES = 8


class InstanceGenerator:
    def __init__(self, n_customers: int = N_CUSTOMERS, capacity: int = CAPACITY, max_demand: int = MAX_DEMAND):
        self.n_customers = n_customers
        self.capacity = capacity
        self.max_demand = max_demand

    def generate(self, rng: np.random.Generator) -> dict:
        coords = rng.random((self.n_customers + 1, 2))
        demands = rng.integers(1, self.max_demand + 1, self.n_customers + 1)
        demands[0] = 0
        return {"coords": coords, "demands": demands, "capacity": self.capacity}

    def dataset(self, size: int, seed: int) -> list:
        rng = np.random.default_rng(seed)
        return [self.generate(rng) for _ in range(size)]


def distance_matrix(coords: np.ndarray) -> np.ndarray:
    return np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)

# Маршрутизація одного транспортного засобу з обмеженою вантажністю (CVRP).
# action_mode = "index":  дія i — переїзд до вузла i (0 — депо);
# action_mode = "ranked": дія 0 — депо, дія k — k-й за близькістю доступний клієнт.
class CvrpEnv(gym.Env):
    def __init__(self, generator: InstanceGenerator = None, action_mode: str = "ranked",
                 masked: bool = True, instance: dict = None):
        super().__init__()
        self.generator = generator or InstanceGenerator()
        self.action_mode = action_mode
        self.masked = masked
        self.fixed_instance = instance
        self.n = self.generator.n_customers
        self.action_space = spaces.Discrete(self.n + 1)
        size = self.n * SLOT_FEATURES + GLOBAL_FEATURES
        self.observation_space = spaces.Box(-2.0, 4.0, shape=(size,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "instance" in options:
            self.instance = options["instance"]
        elif self.fixed_instance is not None:
            self.instance = self.fixed_instance
        else:
            self.instance = self.generator.generate(self.np_random)
        self.coords = self.instance["coords"]
        self.demands = self.instance["demands"]
        self.capacity = self.instance["capacity"]
        self.dist = distance_matrix(self.coords)
        self.visited = np.zeros(self.n + 1, dtype=bool)
        self.current = 0
        self.load = self.capacity
        self.route = [0]
        self.length = 0.0
        self.steps = 0
        self.invalid = 0
        self._update_order()
        return self._observation(), {}

    def _feasible(self) -> np.ndarray:
        feasible = (~self.visited) & (self.demands <= self.load)
        feasible[0] = self.current != 0
        return feasible

    def _update_order(self):
        customers = np.arange(1, self.n + 1)
        if self.action_mode == "index":
            self.order = customers
            return
        feasible = self._feasible()[customers]
        group = np.where(feasible, 0, np.where(~self.visited[customers], 1, 2))
        self.order = customers[np.lexsort((self.dist[self.current, customers], group))]

    def _action_to_node(self, action: int) -> int:
        return 0 if action == 0 else int(self.order[action - 1])

    def action_masks(self) -> np.ndarray:
        feasible = self._feasible()
        return np.concatenate([[feasible[0]], feasible[self.order]])

    def _observation(self) -> np.ndarray:
        idx = self.order
        delta = self.coords[idx] - self.coords[self.current]
        slots = np.column_stack([
            delta[:, 0],
            delta[:, 1],
            self.dist[self.current, idx],
            self.dist[0, idx],
            self.demands[idx] / self.capacity,
            self._feasible()[idx],
            self.visited[idx],
        ])
        slots[self.visited[idx], :5] = 0.0
        common = [
            self.coords[self.current, 0],
            self.coords[self.current, 1],
            self.coords[0, 0] - self.coords[self.current, 0],
            self.coords[0, 1] - self.coords[self.current, 1],
            self.dist[self.current, 0],
            self.load / self.capacity,
            self.demands[~self.visited].sum() / (4.0 * self.capacity),
            float(self.current == 0),
        ]
        return np.concatenate([slots.ravel(), common]).astype(np.float32)

    def step(self, action):
        self.steps += 1
        node = self._action_to_node(int(action))
        truncated = self.steps >= 4 * self.n

        if not self._feasible()[node]:
            self.invalid += 1
            reward = -0.5
            terminated = False
        else:
            reward = -self.dist[self.current, node]
            self.length += self.dist[self.current, node]
            self.current = node
            self.route.append(node)
            if node == 0:
                self.load = self.capacity
            else:
                self.visited[node] = True
                self.load -= self.demands[node]
            terminated = bool(self.visited[1:].all())
            if terminated and node != 0:
                reward -= self.dist[node, 0]
                self.length += self.dist[node, 0]
                self.current = 0
                self.route.append(0)

        truncated = truncated and not terminated
        if truncated:
            reward -= 1.0 * int((~self.visited[1:]).sum())

        self._update_order()
        info = {}
        if terminated or truncated:
            info = {
                "length": self.length,
                "solved": terminated,
                "invalid_share": self.invalid / self.steps,
                "route": list(self.route),
            }
        return self._observation(), float(reward), terminated, truncated, info
