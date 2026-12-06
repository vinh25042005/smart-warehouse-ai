"""SMART WAREHOUSE AI CHALLENGE — STUDENT SUBMISSION

Model-Based MDP Planning via Synchronous Finite-Horizon Value Iteration (gamma = 1.0).
Solves the exact 2-stage stochastic GridWorld MDP (carrying=False/True) over
H = steps_remaining, with early-stop convergence, class-level policy caching,
deterministic tie-breaking, and an adaptive stationary fallback for large maps.

Standard library only (time). No external dependencies.
"""

import time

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
    """Smart Warehouse AI agent using Finite-Horizon Value Iteration."""

    USE_CACHE = True
    _POLICY_CACHE = {}
    _MAX_CACHE_SIZE = 64

    def __init__(self, theta=1e-7, fallback_threshold=200_000, time_limit=0.35):
        self.theta = theta
        self.fallback_threshold = fallback_threshold
        self.time_limit = time_limit

        self.grid = ()
        self.height = 0
        self.width = 0
        self.pickup = (0, 0)
        self.goal = (0, 0)

        self.is_stationary = False
        self.fh_policy = {}
        self.max_computed_horizon = 1
        self.stationary_policy = {}
        self.values = {}

    def reset(self, obs):
        """Read the map/MDP parameters from obs and build or load the policy."""
        self.grid = tuple(tuple(row) for row in obs['grid'])
        self.height = len(self.grid)
        self.width = len(self.grid[0]) if self.height > 0 else 0
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])

        slip = float(obs.get('slip_probability', 0.20))
        horizon = max(1, int(obs.get('steps_remaining', 100)))
        rewards_cfg = {
            'step': -0.10,
            'collision': -0.50,
            'pickup': 2.0,
            'delivery': 10.0,
            'shaping_weight': 0.15,
            **obs.get('rewards', {}),
        }

        cache_key = (
            self.grid, self.pickup, self.goal, round(slip, 6), horizon,
            tuple(sorted((k, float(v)) for k, v in rewards_cfg.items())),
        )
        if self.USE_CACHE and cache_key in Agent._POLICY_CACHE:
            self.__dict__.update(Agent._POLICY_CACHE[cache_key])
            return

        walkable = [
            (r, c) for r in range(self.height) for c in range(self.width)
            if self.grid[r][c] != '#'
        ]
        transitions = self._build_transitions(walkable, slip, rewards_cfg)

        if len(walkable) * 2 * horizon > self.fallback_threshold:
            self._solve_fallback_stationary_vi(walkable, transitions)
        else:
            self._solve_finite_horizon_vi(walkable, transitions, horizon)

        if self.USE_CACHE:
            if len(Agent._POLICY_CACHE) >= Agent._MAX_CACHE_SIZE:
                Agent._POLICY_CACHE.clear()
            Agent._POLICY_CACHE[cache_key] = {
                'is_stationary': self.is_stationary,
                'fh_policy': self.fh_policy,
                'max_computed_horizon': self.max_computed_horizon,
                'stationary_policy': self.stationary_policy,
                'values': self.values,
            }

    # ------------------------------------------------------------------
    # Shared Grid & MDP Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _manhattan(a, b):
        """Admissible Manhattan distance heuristic on a 4-connected grid."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_walkable(self, r, c):
        """Return True when (r, c) is inside the grid and not an obstacle."""
        return 0 <= r < self.height and 0 <= c < self.width and self.grid[r][c] != '#'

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
                        if prob > 0.0:
                            ns, reward, done = self._simulate_move(state, direction, rewards_cfg)
                            merged[(ns, reward, done)] = merged.get((ns, reward, done), 0.0) + prob
                    transitions[(state, action)] = [
                        (prob, ns, reward, done) for (ns, reward, done), prob in merged.items()
                    ]
        return transitions

    @staticmethod
    def _q_value(outcomes, values, gamma):
        """Evaluate Bellman Q(s, a) = sum_{s'} T(s,a,s') * [R + gamma * V(s')]."""
        return sum(
            prob * (reward + (0.0 if done else gamma * values[ns]))
            for prob, ns, reward, done in outcomes
        )

    def _select_best_action(self, state, q_values):
        """Select highest Q-value action with deterministic Manhattan tie-breaking."""
        r, c, cargo = state
        target = self.goal if cargo else self.pickup
        cur_dist = self._manhattan((r, c), target)
        best_q = max(q_values.values())
        tied = [a for a in ACTIONS if best_q - q_values[a] < 1e-9]
        if len(tied) == 1:
            return tied[0]

        def tie_key(action):
            dr, dc = DELTAS[action]
            nr, nc = (r + dr, c + dc) if self._is_walkable(r + dr, c + dc) else (r, c)
            return (0 if self._manhattan((nr, nc), target) < cur_dist else 1, ACTIONS.index(action))

        return min(tied, key=tie_key)

    # ------------------------------------------------------------------
    # Finite-Horizon VI (Primary) & Large-Map Stationary Fallback
    # ------------------------------------------------------------------

    def _solve_finite_horizon_vi(self, walkable, transitions, horizon):
        """Solve the 2-stage MDP via Synchronous Finite-Horizon VI (gamma = 1.0)."""
        self.is_stationary = False
        self.stationary_policy = {}

        states = [
            (r, c, cargo) for r, c in walkable for cargo in (False, True)
            if not (cargo and (r, c) == self.goal)
        ]
        v_prev = {(r, c, cargo): 0.0 for r, c in walkable for cargo in (False, True)}
        fh_policy = {}

        for k in range(1, horizon + 1):
            v_curr = {(self.goal[0], self.goal[1], True): 0.0}
            pi_k = {}
            max_diff = 0.0

            for state in states:
                q_vals = {a: self._q_value(transitions[(state, a)], v_prev, 1.0) for a in ACTIONS}
                best_act = self._select_best_action(state, q_vals)
                v_curr[state] = q_vals[best_act]
                pi_k[state] = best_act
                max_diff = max(max_diff, abs(v_curr[state] - v_prev[state]))

            fh_policy[k] = pi_k
            v_prev = v_curr
            if max_diff < self.theta:
                break

        self.fh_policy = fh_policy
        self.max_computed_horizon = len(fh_policy)
        self.values = v_prev

    def _solve_fallback_stationary_vi(self, walkable, transitions, gamma=0.99):
        """Fallback to In-place Discounted VI when |S| * H exceeds threshold."""
        self.is_stationary = True
        self.fh_policy = {}
        start_time = time.perf_counter()
        values = {(r, c, cargo): 0.0 for r, c in walkable for cargo in (False, True)}

        for cargo in (True, False):
            stage_states = [
                (r, c, cargo) for r, c in walkable if not (cargo and (r, c) == self.goal)
            ]
            for _ in range(500):
                if time.perf_counter() - start_time > self.time_limit:
                    break
                delta = 0.0
                for state in stage_states:
                    best_q = max(self._q_value(transitions[(state, a)], values, gamma) for a in ACTIONS)
                    delta = max(delta, abs(best_q - values[state]))
                    values[state] = best_q
                if delta < 1e-5:
                    break

        self.stationary_policy = {
            (r, c, cargo): self._select_best_action(
                (r, c, cargo),
                {a: self._q_value(transitions[((r, c, cargo), a)], values, gamma) for a in ACTIONS},
            )
            for r, c in walkable for cargo in (False, True)
            if not (cargo and (r, c) == self.goal)
        }
        self.values = values

    # ------------------------------------------------------------------
    # Public Decision Interface
    # ------------------------------------------------------------------

    def act(self, obs):
        """Return the next action for the current observation."""
        r, c = obs['position']
        state = (r, c, bool(obs['carrying']))

        if self.is_stationary:
            action = self.stationary_policy.get(state)
        else:
            k = min(max(1, int(obs.get('steps_remaining', 1))), self.max_computed_horizon)
            action = self.fh_policy.get(k, {}).get(state)

        if action in ACTIONS:
            return action
        for candidate in ACTIONS:
            dr, dc = DELTAS[candidate]
            if self._is_walkable(r + dr, c + dc):
                return candidate
        return ACTIONS[0]