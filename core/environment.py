"""Smart Warehouse GridWorld: standard-library-only deterministic/stochastic MDP."""
from dataclasses import dataclass
import random

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
DELTAS = {'UP': (-1, 0), 'RIGHT': (0, 1), 'DOWN': (1, 0), 'LEFT': (0, -1)}
LEFT_OF = {'UP': 'LEFT', 'RIGHT': 'UP', 'DOWN': 'RIGHT', 'LEFT': 'DOWN'}
RIGHT_OF = {'UP': 'RIGHT', 'RIGHT': 'DOWN', 'DOWN': 'LEFT', 'LEFT': 'UP'}

MAPS = {
    'warehouse_a': [
        'S..#....',
        '.#...#..',
        '...#....',
        '..#..P..',
        '.....#..',
        '.#...#..',
        '...#....',
        '......G.',
    ],
    'warehouse_b': [
        'S.......',
        '.##.#.#.',
        '...#....',
        '.#...#..',
        '...##.P.',
        '.#......',
        '...#.#..',
        '....G...',
    ],
    'warehouse_c': [
        '...#...G',
        '...#.#..',
        '.#......',
        '...##...',
        'P#...#..',
        '.....#..',
        '.#.#....',
        'S.......',
    ],
}

@dataclass(frozen=True)
class Config:
    slip_probability: float = 0.20
    max_steps: int = 100
    step_penalty: float = -0.10
    collision_penalty: float = -0.50
    pickup_reward: float = 2.0
    delivery_reward: float = 10.0
    shaping_weight: float = 0.15


def parse_grid(grid):
    if not grid or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError('Map must be a nonempty rectangular grid')
    positions = {key: [(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == key]
                 for key in 'SPG'}
    if any(len(positions[key]) != 1 for key in 'SPG'):
        raise ValueError('Map needs exactly one S, one P and one G')
    return positions['S'][0], positions['P'][0], positions['G'][0]


class Warehouse:
    def __init__(self, map_name='warehouse_a', seed=0, config=None, grid=None):
        self.grid = tuple(grid if grid is not None else MAPS[map_name])
        self.map_name = map_name
        self.start, self.pickup, self.goal = parse_grid(self.grid)
        self.height, self.width = len(self.grid), len(self.grid[0])
        self.config = config or Config()
        self.random = random.Random(seed)
        self.seed = seed
        self.state = (self.start[0], self.start[1], False)
        self.steps = 0
        self.done = False
        self.total_reward = 0.0

    def all_states(self):
        return [(r, c, cargo) for r in range(self.height) for c in range(self.width)
                if self.grid[r][c] != '#' for cargo in (False, True)]

    def terminal(self, state):
        return bool(state[2] and tuple(state[:2]) == self.goal)

    def move(self, state, direction):
        r, c, cargo = state
        dr, dc = DELTAS[direction]
        nr, nc = r + dr, c + dc
        hit_wall = not (0 <= nr < self.height and 0 <= nc < self.width) or self.grid[nr][nc] == '#'
        if hit_wall:
            nr, nc = r, c
        new_cargo = cargo or ((nr, nc) == self.pickup)
        next_state = (nr, nc, new_cargo)
        target = self.goal if cargo else self.pickup
        before = abs(r - target[0]) + abs(c - target[1])
        # Reward shaping is documented to make short tabular RL training feasible.
        after_target = self.goal if new_cargo else self.pickup
        after = abs(nr - after_target[0]) + abs(nc - after_target[1])
        reward = self.config.step_penalty
        if hit_wall:
            reward += self.config.collision_penalty
        if not cargo and new_cargo:
            reward += self.config.pickup_reward
        if self.terminal(next_state):
            reward += self.config.delivery_reward
        # shaping only when stage unchanged; avoid artificial discontinuity at pickup
        if new_cargo == cargo:
            reward += self.config.shaping_weight * (before - after)
        return next_state, reward

    def transition_outcomes(self, state, action):
        """Returns merged (probability, next_state, reward, terminal) outcomes."""
        if action not in ACTIONS:
            raise ValueError(f'Unknown action: {action}')
        if self.terminal(state):
            return [(1.0, state, 0.0, True)]
        p = self.config.slip_probability
        outcomes = {}
        for direction, prob in ((action, 1-p), (LEFT_OF[action], p/2), (RIGHT_OF[action], p/2)):
            if prob == 0:
                continue
            ns, reward = self.move(state, direction)
            key = (ns, reward, self.terminal(ns))
            outcomes[key] = outcomes.get(key, 0.0) + prob
        return [(prob, ns, reward, end) for (ns, reward, end), prob in outcomes.items()]

    def observation(self):
        r, c, cargo = self.state
        return {
            'map_name': self.map_name, 'grid': list(self.grid),
            'position': [r, c], 'carrying': cargo,
            'pickup': list(self.pickup), 'goal': list(self.goal),
            'step': self.steps, 'steps_remaining': self.config.max_steps-self.steps,
            'slip_probability': self.config.slip_probability,
            'rewards': {'step': self.config.step_penalty, 'collision': self.config.collision_penalty,
                        'pickup': self.config.pickup_reward, 'delivery': self.config.delivery_reward,
                        'shaping_weight': self.config.shaping_weight},
            'actions': list(ACTIONS),
        }

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
            self.random = random.Random(seed)
        self.state = (self.start[0], self.start[1], False)
        self.steps = 0
        self.done = False
        self.total_reward = 0.0
        return self.observation()

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode already finished; call reset()')
        if action not in ACTIONS:
            raise ValueError(f'Invalid action: {action!r}; allowed: {ACTIONS}')
        options = self.transition_outcomes(self.state, action)
        roll = self.random.random()
        accum = 0.0
        selected = options[-1]
        for opt in options:
            accum += opt[0]
            if roll < accum:
                selected = opt
                break
        _, ns, reward, complete = selected
        self.state = ns
        self.steps += 1
        self.total_reward += reward
        self.done = complete or self.steps >= self.config.max_steps
        return self.observation(), reward, self.done, {
            'success': complete, 'timeout': self.done and not complete,
            'steps': self.steps, 'total_reward': round(self.total_reward, 5),
        }
