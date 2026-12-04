from __future__ import annotations
import os

from CybORG import CybORG
from CybORG.Agents import BaseAgent

from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.policy.policy import Policy
from ray.tune import register_env
import torch

from CybORG.Shared.MetricsCallback import MetricsCallback

### Import custom agents here ###
from CybORG.Agents.CybermonicAgents.cage4 import load
from CybORG.Agents.Wrappers.CybermonicWrappers.graph_wrapper import GraphWrapper

from CybORG.Agents.LLMAgents.llm_agent import DefenderAgent, RLLib_shim
from CybORG.Agents.LLMAgents.llm_policy import LLMDefenderPolicy
from CybORG.Agents.LLMAgents.comm_vector import CommVectorGenerator as cvg
from CybORG.Shared.Enums import TernaryEnum

from CybORG.Agents.Wrappers.CybermonicWrappers.observation_graph import ObservationGraph
from CybORG.Agents.Wrappers import BaseWrapper
from CybORG.Agents.Wrappers.BlueFixedActionWrapper import EMPTY_MESSAGE

from CybORG.Agents.LLMAgents.config.config_vars import BLUE_AGENT_NAME, SUB_NAME, SUB_TEAM, SUB_TECHNIQUE, ALL_LLM_AGENTS, NO_LLM_AGENTS

import wandb

class Submission:
    # Submission name
    NAME: str = SUB_NAME
    
    # Name of your team
    TEAM: str = SUB_TEAM

    # What is the name of the technique used? (e.g. Masked PPO)
    TECHNIQUE: str = SUB_TECHNIQUE

    if ALL_LLM_AGENTS:  # Are you nuts?
        AGENTS: dict[str, BaseAgent] = {
            f"blue_agent_{agent}": DefenderAgent(f"blue_agent_{agent}", LLMDefenderPolicy, []) for agent in range(5)
        }
    else:
        AGENTS = {
            f"blue_agent_{i}": load(f'{os.path.dirname(__file__)}/weights/gnn_ppo-{i}.pt')
            for i in range(5)
        }

    if not NO_LLM_AGENTS:
        AGENTS[BLUE_AGENT_NAME] = DefenderAgent(BLUE_AGENT_NAME, LLMDefenderPolicy, [])
    

    @classmethod
    def wrap(cls, env: CybORG, path: str = ""):
        return CombinedWrapper(env)

    
class CombinedWrapper(BaseWrapper):
    def __init__(self, env):
        super().__init__(env)

        graph_env = env
        phase_env = env

        self.metrics_callback = MetricsCallback()

        # Create separate wrapped environments for different agents
        self.phase_wrapper = PhaseWrapper(phase_env)  # Only used for blue_agent_0
        self.graph_wrapper = GraphWrapper(graph_env)  # Used for blue_agent_1 to blue_agent_4

    def step(self, actions):
        # Translate every policy action and advance the shared simulator once.
        ec = self.env.environment_controller
        messages = {
            agent: cvg.create_comm_message(ec.get_last_observation(agent),
                ec.get_last_action(agent), ec.hostname_ip_map)
            for agent in Submission.AGENTS
        }
        observations, rewards, terminated, truncated, info = self.graph_wrapper.step(
            actions, messages=messages)
        if not NO_LLM_AGENTS:
            llm_agents = list(Submission.AGENTS) if ALL_LLM_AGENTS else [BLUE_AGENT_NAME]
            observations.update({agent: self.phase_wrapper.observation_change(
                agent, self.env.get_observation(agent)) for agent in llm_agents})
        self.metrics_callback.on_step(observations, actions, self.env)
        return observations, rewards, terminated, truncated, info

    def reset(self, *args, **kwargs):
        # Build graph and LLM observations from the same single reset.
        observations, info = self.graph_wrapper.reset()
        if not NO_LLM_AGENTS:
            llm_agents = list(Submission.AGENTS) if ALL_LLM_AGENTS else [BLUE_AGENT_NAME]
            observations.update({agent: self.phase_wrapper.observation_change(
                agent, self.env.get_observation(agent)) for agent in llm_agents})
        self.metrics_callback.on_reset(self.env)
        return observations, info

    def action_space(self, agent_name: str) -> Space:
        """Returns the discrete space corresponding to the given agent."""
        return None
    
class PhaseWrapper(BaseWrapper):
    def observation_change(self, agent: str, observation: dict):
        state = self.env.environment_controller.state
        observation["phase"] = state.mission_phase
        return observation

    def reset(self, *args, **kwargs) -> tuple[dict[str, Any], dict[str, dict]]:
        self.env.reset(*args, **kwargs)
        self.agents = [a for a in self.env.agents if BLUE_AGENT_NAME in a]
        if ALL_LLM_AGENTS:
            self.agents = [a for a in self.env.agents]
        observations = {a: self.observation_change(a, self.env.get_observation(a)) for a in self.agents}
        info = {}

        return observations, info

    def step(
        self,
        actions: dict[str, Action] = {},
        messages: dict[str, Any] = None,
        **kwargs,
    ) -> tuple[
        dict[str, Any],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict],
    ]:

        # Communication Vector Generation for each agent
        ec = self.env.unwrapped.environment_controller
        if messages is None:
            messages = {
                a: cvg.create_comm_message(ec.get_last_observation(a), ec.get_last_action(a), self.env.environment_controller.hostname_ip_map)
                for a, v in Submission.AGENTS.items()
            }    
        
        obs, rews, dones, info = self.env.parallel_step(
            actions, messages=messages, **kwargs
        )

        for agent_name, status in dones.items():
            if "blue" in agent_name:
                dones[agent_name] = False

        if ALL_LLM_AGENTS:
            self.agents = [
            agent for agent, done in dones.items() if "blue" in agent and not done
        ]
        else:
            self.agents = [BLUE_AGENT_NAME]

        observations = {agent: self.observation_change(agent, o) for agent, o in obs.items() if agent in self.agents}

        rewards = {
            agent: sum(reward.values())
            for agent, reward in rews.items()
            if agent in self.agents
        }

        terminated = {agent: done for agent, done in dones.items() if agent in self.agents}
        truncated = {agent: done for agent, done in dones.items() if agent in self.agents}

        return observations, rewards, terminated, truncated, {}

    def action_space(self, agent_name: str) -> Space:
        """Returns the discrete space corresponding to the given agent."""
        return None

class MessageWrapper(BaseWrapper):
    def step(self,
        actions: dict[str, Action] = {},
        messages: dict[str, Any] = None,
        **kwargs,
    ) -> tuple[
        dict[str, Any],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict],
    ]:
        if messages is None:
            env = self.env.unwrapped.environment_controller
            messages = {
                a: v.get_message(env.get_last_observation(a), env.get_message_space(a))
                for a, v in Submission.AGENTS.items()
            }
        return super().step(actions, messages, **kwargs)