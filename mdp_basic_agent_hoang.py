"""MDP Cơ bản (Stationary Value Iteration + Policy Extraction) — Hoàng (Thành viên B).

Giải bài toán quy hoạch động Markov chiết khấu vô hạn (gamma = 0.99) cho 2 giai đoạn
(carrying=False đi tìm P, carrying=True mang hàng về G), sau đó trích xuất chính sách
tĩnh tối ưu pi(s) = argmax_a Q(s, a).
"""

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
DELTAS = {
    'UP': (-1, 0),
    'RIGHT': (0, 1),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
}
LEFT_OF = {'UP': 'LEFT', 'RIGHT': 'UP', 'DOWN': 'RIGHT', 'LEFT': 'DOWN'}
RIGHT_OF = {'UP': 'RIGHT', 'RIGHT': 'DOWN', 'DOWN': 'LEFT', 'LEFT': 'UP'}


class Agent:
    """Agent sử dụng Stationary Value Iteration (gamma = 0.99) và Policy Extraction."""

    def __init__(self, gamma=0.99, theta=1e-6, max_iterations=1000):
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations

        self.grid = ()
        self.height = 0
        self.width = 0
        self.pickup = (0, 0)
        self.goal = (0, 0)

        self.values = {}
        self.policy = {}
        self.iterations = 0

    def reset(self, obs):
        """Đọc bản đồ từ obs, giải Stationary VI và trích xuất chính sách tĩnh."""
        self.grid = tuple(tuple(row) for row in obs['grid'])
        self.height = len(self.grid)
        self.width = len(self.grid[0]) if self.height > 0 else 0
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])

        slip = float(obs.get('slip_probability', 0.20))
        rewards_cfg = {
            'step': -0.10,
            'collision': -0.50,
            'pickup': 2.0,
            'delivery': 10.0,
            'shaping_weight': 0.15,
            **obs.get('rewards', {}),
        }

        walkable = [
            (r, c) for r in range(self.height) for c in range(self.width)
            if self.grid[r][c] != '#'
        ]
        transitions = self._build_transitions(walkable, slip, rewards_cfg)
        self.values, self.iterations = self._value_iteration(walkable, transitions)
        self.policy = self._extract_policy(walkable, transitions, self.values)

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_walkable(self, r, c):
        return 0 <= r < self.height and 0 <= c < self.width and self.grid[r][c] != '#'

    def _simulate_move(self, state, direction, rewards_cfg):
        """Tính (next_state, reward, is_terminal) cho một hướng di chuyển tất định."""
        r, c, cargo = state
        dr, dc = DELTAS[direction]
        nr, nc = r + dr, c + dc

        hit_wall = not self._is_walkable(nr, nc)
        if hit_wall:
            nr, nc = r, c

        new_cargo = cargo or ((nr, nc) == self.pickup)
        next_state = (nr, nc, new_cargo)
        is_terminal = new_cargo and ((nr, nc) == self.goal)

        dist_before = self._manhattan((r, c), self.goal if cargo else self.pickup)
        dist_after = self._manhattan((nr, nc), self.goal if new_cargo else self.pickup)

        reward = rewards_cfg['step']
        if hit_wall:
            reward += rewards_cfg['collision']
        if not cargo and new_cargo:
            reward += rewards_cfg['pickup']
        if is_terminal:
            reward += rewards_cfg['delivery']
        if new_cargo == cargo:
            reward += rewards_cfg['shaping_weight'] * (dist_before - dist_after)

        return next_state, reward, is_terminal

    def _build_transitions(self, walkable, slip, rewards_cfg):
        """Xây dựng mô hình xác suất chuyển T(s, a, s') và phần thưởng R(s, a, s')."""
        transitions = {}
        for r, c in walkable:
            for cargo in (False, True):
                state = (r, c, cargo)
                if cargo and (r, c) == self.goal:
                    continue
                for action in ACTIONS:
                    branches = (
                        (action, 1.0 - slip),
                        (LEFT_OF[action], slip / 2.0),
                        (RIGHT_OF[action], slip / 2.0),
                    )
                    merged = {}
                    for direction, prob in branches:
                        if prob > 0.0:
                            ns, reward, done = self._simulate_move(state, direction, rewards_cfg)
                            merged[(ns, reward, done)] = merged.get((ns, reward, done), 0.0) + prob
                    transitions[(state, action)] = [
                        (prob, ns, reward, done) for (ns, reward, done), prob in merged.items()
                    ]
        return transitions

    def _q_value(self, outcomes, values):
        """Tính giá trị hành động Q(s, a) = sum_{s'} T(s,a,s') * [R + gamma * V(s')]."""
        return sum(
            prob * (reward + (0.0 if done else self.gamma * values[ns]))
            for prob, ns, reward, done in outcomes
        )

    def _value_iteration(self, walkable, transitions):
        """Bước 1: Lặp giá trị đồng bộ cho đến khi max_s |V_{t+1}(s) - V_t(s)| < theta."""
        states = [
            (r, c, cargo) for r, c in walkable for cargo in (False, True)
            if not (cargo and (r, c) == self.goal)
        ]
        values = {(r, c, cargo): 0.0 for r, c in walkable for cargo in (False, True)}

        iterations = 0
        for it in range(1, self.max_iterations + 1):
            iterations = it
            new_values = {(self.goal[0], self.goal[1], True): 0.0}
            delta = 0.0

            for state in states:
                best_q = max(self._q_value(transitions[(state, a)], values) for a in ACTIONS)
                new_values[state] = best_q
                delta = max(delta, abs(best_q - values[state]))

            values = new_values
            if delta < self.theta:
                break

        return values, iterations

    def _extract_policy(self, walkable, transitions, values):
        """Bước 2: Trích xuất chính sách tối ưu pi(s) = argmax_a Q(s, a) từ bảng V(s)."""
        policy = {}
        for r, c in walkable:
            for cargo in (False, True):
                state = (r, c, cargo)
                if cargo and (r, c) == self.goal:
                    continue
                best_action = max(
                    ACTIONS,
                    key=lambda a: (self._q_value(transitions[(state, a)], values), -ACTIONS.index(a)),
                )
                policy[state] = best_action
        return policy

    def act(self, obs):
        """Tra cứu hành động tối ưu từ chính sách tĩnh đã trích xuất."""
        r, c = obs['position']
        state = (r, c, bool(obs['carrying']))
        action = self.policy.get(state)
        if action in ACTIONS:
            return action
        for candidate in ACTIONS:
            dr, dc = DELTAS[candidate]
            if self._is_walkable(r + dr, c + dc):
                return candidate
        return ACTIONS[0]