"""SMART WAREHOUSE AI CHALLENGE — STUDENT SUBMISSION

Supports two strategies inside the standard Agent interface:
  1. 'improved' (default): Model-Based MDP Planning via Value Iteration.
     Solves the exact 2-stage stochastic GridWorld MDP (carrying=False/True)
     accounting for slip_probability and wall-collision penalties.
  2. 'baseline': Deterministic A* Replanning with Manhattan heuristic.
     Plans the shortest grid path at each step without modeling slip risk.

Standard library only (heapq). No external dependencies.
"""

import heapq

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
    """Smart Warehouse AI agent (default: MDP Value Iteration; optional: A* baseline)."""

    def __init__(self, strategy='improved', gamma=0.99, theta=1e-6, max_vi_iters=1000):
        if strategy not in ('improved', 'baseline'):
            raise ValueError(f"Unknown strategy: {strategy!r}. Expected 'improved' or 'baseline'.")
        self.strategy = strategy
        self.gamma = gamma
        self.theta = theta
        self.max_vi_iters = max_vi_iters

        self.grid = ()
        self.height = 0
        self.width = 0
        self.pickup = (0, 0)
        self.goal = (0, 0)
        self.policy = {}
        self.values = {}

    def reset(self, obs):
        """Read the map/MDP parameters from obs and build the policy if needed."""
        self.grid = tuple(obs['grid'])
        self.height = len(self.grid)
        self.width = len(self.grid[0]) if self.height > 0 else 0
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        self.policy = {}
        self.values = {}

        if self.strategy == 'improved':
            self._solve_value_iteration(obs)

    # ------------------------------------------------------------------
    # Shared Grid Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _manhattan(a, b):
        """Admissible Manhattan distance heuristic on a 4-connected grid."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_walkable(self, r, c):
        """Return True when (r, c) is inside the grid and not an obstacle."""
        return 0 <= r < self.height and 0 <= c < self.width and self.grid[r][c] != '#'

    def _neighbors(self, pos):
        """Yield valid (action, next_pos) pairs that do not hit walls or bounds."""
        r, c = pos
        for action in ACTIONS:
            dr, dc = DELTAS[action]
            nr, nc = r + dr, c + dc
            if self._is_walkable(nr, nc):
                yield action, (nr, nc)

    # ------------------------------------------------------------------
    # Baseline: Deterministic A* Replanning
    # ------------------------------------------------------------------

    def _astar_first_action(self, start, target):
        """Find a shortest deterministic path via A* and return its first action."""
        if start == target:
            for action, _ in self._neighbors(start):
                return action
            return ACTIONS[0]

        counter = 0
        open_heap = [(self._manhattan(start, target), counter, start)]
        g_score = {start: 0}
        parent = {}
        closed = set()

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == target:
                node = current
                while parent[node][0] != start:
                    node = parent[node][0]
                return parent[node][1]

            closed.add(current)
            next_g = g_score[current] + 1

            for action, nxt in self._neighbors(current):
                if nxt in closed:
                    continue
                if next_g < g_score.get(nxt, float('inf')):
                    g_score[nxt] = next_g
                    parent[nxt] = (current, action)
                    counter += 1
                    f_score = next_g + self._manhattan(nxt, target)
                    heapq.heappush(open_heap, (f_score, counter, nxt))

        for action, _ in self._neighbors(start):
            return action
        return ACTIONS[0]

    # ------------------------------------------------------------------
    # Improved: Stochastic MDP Planning via Value Iteration
    # ------------------------------------------------------------------

    def _simulate_move(self, state, direction, rewards_cfg):
        """Compute deterministic outcome (next_state, reward, terminal) for one direction."""
        r, c, cargo = state
        dr, dc = DELTAS[direction]
        nr, nc = r + dr, c + dc
        hit_wall = not self._is_walkable(nr, nc)
        if hit_wall:
            nr, nc = r, c

        new_cargo = cargo or ((nr, nc) == self.pickup)
        next_state = (nr, nc, new_cargo)
        is_terminal = new_cargo and (nr, nc) == self.goal

        target_before = self.goal if cargo else self.pickup
        target_after = self.goal if new_cargo else self.pickup
        dist_before = self._manhattan((r, c), target_before)
        dist_after = self._manhattan((nr, nc), target_after)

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
        """Precompute merged (prob, next_state, reward, is_terminal) transitions."""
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
                        if prob == 0.0:
                            continue
                        ns, reward, is_terminal = self._simulate_move(state, direction, rewards_cfg)
                        key = (ns, reward, is_terminal)
                        merged[key] = merged.get(key, 0.0) + prob
                    transitions[(state, action)] = [
                        (prob, ns, reward, is_terminal)
                        for (ns, reward, is_terminal), prob in merged.items()
                    ]
        return transitions

    def _solve_value_iteration(self, obs):
        """Solve the 2-stage MDP using Gauss-Seidel Value Iteration."""
        slip = float(obs.get('slip_probability', 0.20))
        default_rewards = {
            'step': -0.10,
            'collision': -0.50,
            'pickup': 2.0,
            'delivery': 10.0,
            'shaping_weight': 0.15,
        }
        rewards_cfg = {**default_rewards, **obs.get('rewards', {})}

        walkable = [
            (r, c)
            for r in range(self.height)
            for c in range(self.width)
            if self.grid[r][c] != '#'
        ]

        transitions = self._build_transitions(walkable, slip, rewards_cfg)
        values = {(r, c, cargo): 0.0 for r, c in walkable for cargo in (False, True)}
        gamma = self.gamma

        def q_value(state, action):
            total = 0.0
            for prob, ns, reward, is_terminal in transitions[(state, action)]:
                future = 0.0 if is_terminal else gamma * values[ns]
                total += prob * (reward + future)
            return total

        # Solve Stage 2 (carrying=True) first, then Stage 1 (carrying=False),
        # because carrying=True states never transition back to carrying=False.
        for cargo in (True, False):
            stage_states = [
                (r, c, cargo)
                for r, c in walkable
                if not (cargo and (r, c) == self.goal)
            ]
            for _ in range(self.max_vi_iters):
                delta = 0.0
                for state in stage_states:
                    best_q = max(q_value(state, action) for action in ACTIONS)
                    diff = abs(best_q - values[state])
                    if diff > delta:
                        delta = diff
                    values[state] = best_q
                if delta < self.theta:
                    break

        policy = {}
        for r, c in walkable:
            for cargo in (False, True):
                state = (r, c, cargo)
                if cargo and (r, c) == self.goal:
                    continue
                policy[state] = max(ACTIONS, key=lambda a: q_value(state, a))

        self.values = values
        self.policy = policy

    # ------------------------------------------------------------------
    # Public Decision Interface
    # ------------------------------------------------------------------

    def act(self, obs):
        """Return the next action for the current observation."""
        pos = tuple(obs['position'])
        carrying = bool(obs['carrying'])

        if self.strategy == 'improved':
            action = self.policy.get((pos[0], pos[1], carrying))
            if action in ACTIONS:
                return action

        target = self.goal if carrying else self.pickup
        return self._astar_first_action(pos, target)
