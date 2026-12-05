"""SMART WAREHOUSE AI CHALLENGE — STUDENT SUBMISSION

Submit this file only. You may use ANY AI algorithm or combination of algorithms.
Do not change the public class and method names below.

Interface:
    agent = Agent()
    agent.reset(obs)          # called at the beginning of EVERY evaluation episode
    action = agent.act(obs)   # called each turn; must return one of ACTIONS

Actions: 'UP', 'RIGHT', 'DOWN', 'LEFT'. Standard library is sufficient.
Do not alter core/ or use unknown future random outcomes or evaluation seeds.

Observation keys (documented by core/environment.py):
  grid, position, carrying, pickup, goal, step, steps_remaining,
  slip_probability, rewards, actions, map_name

IMPORTANT: Evaluation creates a NEW Agent for each episode. If you need training,
perform it inside your agent (e.g. in __init__/reset) using permitted information,
without inspecting future random draws or altering evaluation environments.
"""

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')


class Agent:
    """Replace the placeholder logic with your team's chosen AI solution."""

    def __init__(self):
        # TODO: Initialize your model, policy, or search data structures.
        pass

    def reset(self, obs):
        """Initialize the agent for a new episode (obs: dict)."""
        # TODO: Inspect the map, initialize state, and optionally plan/train.
        # Do not assume a fixed map, starting position, or random seed.
        self.last_observation = obs

    def act(self, obs):
        """Choose the next action based on the CURRENT observation.

        Return exactly one of: UP, RIGHT, DOWN, LEFT.
        The environment will apply the slip probability automatically.
        """
        # TODO: Replace the placeholder with your team's algorithm.
        return 'UP'

    # Add your helper functions/classes in this file as needed.
