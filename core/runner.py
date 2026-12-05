"""Generic agent protocol, episode runner, and reproducible evaluator.

Contract: Agent() -> reset(observation) -> act(observation).
The runner has no assumptions about the student's algorithm.
"""
import importlib.util
import json
from pathlib import Path
import statistics
from .environment import ACTIONS, Config, MAPS, Warehouse

ROOT = Path(__file__).resolve().parents[1]


def load_agent(path):
    """Load trusted local Python code. This is NOT a secure sandbox."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Agent not found: {path}')
    spec = importlib.util.spec_from_file_location('student_agent_module', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load agent: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, 'Agent', None)
    if not isinstance(cls, type) or not callable(getattr(cls, 'reset', None)) or not callable(getattr(cls, 'act', None)):
        raise TypeError('agent.py must define class Agent with reset(obs) and act(obs)')
    return cls


def run_episode(agent_cls, map_name='warehouse_a', seed=0, slip_probability=0.20,
                max_steps=100, capture=True):
    env = Warehouse(map_name, seed=seed, config=Config(slip_probability=slip_probability, max_steps=max_steps))
    agent = agent_cls()
    obs = env.reset()
    agent.reset(obs)
    trajectory = [{'position': obs['position'], 'carrying': False, 'action': None,
                   'reward': 0.0, 'total_reward': 0.0, 'success': False}] if capture else []
    info = {'success': False, 'steps': 0}
    while not env.done:
        action = agent.act(obs)
        if action not in ACTIONS:
            raise ValueError(f'Agent returned {action!r}; expected one of {ACTIONS}')
        obs, reward, _done, info = env.step(action)
        if capture:
            trajectory.append({'position': obs['position'], 'carrying': obs['carrying'],
                               'action': action, 'reward': round(reward, 4),
                               'total_reward': round(env.total_reward, 4), 'success': info['success']})
    return {'map': map_name, 'seed': seed, 'success': info['success'],
            'steps': info['steps'], 'total_reward': round(env.total_reward, 3),
            'trajectory': trajectory}


def evaluate(agent_cls, maps=None, seeds=None, slip_probability=0.20, max_steps=100):
    maps = list(MAPS) if maps is None else list(maps)
    seeds = list(range(10)) if seeds is None else list(seeds)
    if not maps or not seeds:
        raise ValueError('At least one map and one seed are required')
    results = []
    for map_name in maps:
        for seed in seeds:
            results.append(run_episode(agent_cls, map_name=map_name, seed=seed,
                                       slip_probability=slip_probability, max_steps=max_steps,
                                       capture=False))
    successful_steps = [r['steps'] for r in results if r['success']]
    return {
        'episodes': len(results), 'maps': maps,
        'slip_probability': slip_probability,
        'success_rate': round(sum(r['success'] for r in results) / len(results), 4),
        'mean_reward': round(statistics.mean(r['total_reward'] for r in results), 3),
        'mean_steps': round(statistics.mean(r['steps'] for r in results), 2),
        'mean_steps_successful': round(statistics.mean(successful_steps), 2) if successful_steps else None,
        'results': results,
    }


def report_json(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2)
