import unittest
from pathlib import Path
from core.environment import Warehouse, Config, ACTIONS, MAPS
from core.runner import run_episode, load_agent, evaluate


class EnvironmentTests(unittest.TestCase):
    def test_maps(self):
        for name in MAPS:
            env = Warehouse(name)
            self.assertEqual(len(env.all_states()), 2 * sum(ch != '#' for row in env.grid for ch in row))

    def test_transition_distribution(self):
        for name in MAPS:
            env = Warehouse(name)
            for state in env.all_states():
                for action in ACTIONS:
                    self.assertAlmostEqual(sum(p for p, *_ in env.transition_outcomes(state, action)), 1)

    def test_pickup_and_delivery(self):
        env = Warehouse('warehouse_a', config=Config(slip_probability=0))
        r, c = env.pickup
        ns, reward = env.move((r, c - 1, False), 'RIGHT')
        self.assertTrue(ns[2]); self.assertGreater(reward, 1)
        r, c = env.goal
        ns, reward = env.move((r, c - 1, True), 'RIGHT')
        self.assertTrue(env.terminal(ns)); self.assertGreater(reward, 9)

    def test_seed_reproducibility(self):
        def trace():
            env = Warehouse(seed=123)
            return [env.step('RIGHT') for _ in range(6)]
        self.assertEqual(trace(), trace())

    def test_student_agent_protocol(self):
        cls = load_agent(Path(__file__).resolve().parents[1] / 'agent.py')
        output = run_episode(cls, map_name='warehouse_a', seed=0, slip_probability=0)
        self.assertEqual(output['steps'], 100)  # placeholder action UP
        self.assertFalse(output['success'])
        self.assertEqual(len(output['trajectory']), 101)

    def test_arbitrary_agent_supported_without_algorithm_argument(self):
        class DownAgent:
            def __init__(self): self.count = 0
            def reset(self, obs): self.count = 0
            def act(self, obs): self.count += 1; return 'DOWN'
        report = evaluate(DownAgent, maps=['warehouse_a', 'warehouse_b'], seeds=[0, 1])
        self.assertEqual(report['episodes'], 4)
        self.assertIn('mean_steps_successful', report)
        self.assertEqual(report['maps'], ['warehouse_a', 'warehouse_b'])

    def test_invalid_action_fails(self):
        class BadAgent:
            def reset(self, obs): pass
            def act(self, obs): return 'TELEPORT'
        with self.assertRaisesRegex(ValueError, 'expected one of'):
            run_episode(BadAgent)


if __name__ == '__main__':
    unittest.main()
