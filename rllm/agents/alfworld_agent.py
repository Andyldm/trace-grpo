"""
ALFWorldAgent – rLLM BaseAgent for ALFWorld text-based household tasks.

The agent interacts with the ALFWorld TextWorld environment by issuing text
commands (e.g., "go to countertop 1", "take apple 1 from countertop 1") to
accomplish household tasks.

Privileged-info-injection (TRACE) is fully supported: the engine can supply a
draft response (from the same model with lower token budget), which is inserted
as an assistant turn followed by PRIVILEGED_REFINEMENT_PROMPT before the model
produces its final answer.
"""

from __future__ import annotations

import copy
import logging
import re
from typing import Any

from rllm.agents.agent import Action, BaseAgent, Step, Trajectory

logger = logging.getLogger(__name__)


class ALFWorldAgent(BaseAgent):
    """
    ReAct-style agent for ALFWorld environments.

    The agent formats the task observation as a system prompt with available
    commands, and generates text actions at each step.

    Args:
        max_steps: Max interaction steps.
        use_accumulate_thinking: Keep <think> blocks in message history.
    """

    # ------------------------------------------------------------------ #
    # Prompts                                                              #
    # ------------------------------------------------------------------ #

    PRIVILEGED_REFINEMENT_PROMPT: str = (
        "Above is a preliminary drafted action generated based on current context for your reference. "
        "It may be helpful but can be wrong or incomplete; you may follow it closely or revise it.\n"
        "Please produce your final action for this turn. "
        "Output ONLY a single valid action command inside a ```action ... ``` block."
    )

    SYSTEM_PROMPT_TEMPLATE: str = """\
You are an intelligent household robot operating in a text-based environment. \
Your goal is to complete household tasks by issuing text commands.

<task>
{task_description}
</task>

<environment>
{initial_observation}
</environment>

## Instructions
- At each turn, output exactly ONE action command inside a ```action``` block.
- Think step by step before acting. Put your reasoning before the ```action``` block.
- Available actions include: go to <receptacle>, take <object> from <receptacle>, \
put <object> in/on <receptacle>, open <receptacle>, close <receptacle>, \
use <appliance>, examine <object/receptacle>, look, inventory, clean <object> with <receptacle>, \
heat <object> with <receptacle>, cool <object> with <receptacle>.
- The admissible commands for the current state will be provided to guide you.
- Be precise with object and receptacle names (include the number, e.g., "apple 1", "countertop 2").

## Output Format
```action
<your action here>
```"""

    OBSERVATION_TEMPLATE: str = """\
Observation: {observation}

Admissible commands: {admissible_commands}

(Step {step}/{max_steps}) What is your next action?"""

    def __init__(
        self,
        max_steps: int | None = None,
        use_accumulate_thinking: bool = True,
    ):
        self._trajectory = Trajectory()
        self.messages: list[dict[str, str]] = []
        self.step_count: int = 0
        self.accumulate_thinking: bool = use_accumulate_thinking
        self.max_steps: int | None = max_steps
        self._current_observation: Any = None
        self._initial_obs: str = ""
        self._task_desc: str = ""
        self.reset()

    # ------------------------------------------------------------------ #
    # BaseAgent interface                                                  #
    # ------------------------------------------------------------------ #

    def update_from_env(
        self,
        observation: Any,
        reward: float,
        done: bool,
        info: dict,
        **kwargs,
    ):
        """
        Called after env.reset() (step_count==0) and after each env.step().

        observation is either:
          - str (initial observation from reset, or step observation)
        info contains:
          - "admissible_commands": list of valid actions
        """
        if self._trajectory.steps:
            last = self._trajectory.steps[-1]
            last.reward = reward
            last.done = done
            last.info = info

        self._current_observation = observation

        if self.step_count == 0:
            # Initial observation - build system prompt
            self._initial_obs = observation if isinstance(observation, str) else str(observation)
            # Prefer explicit task_description from info (from traj_data.json)
            self._task_desc = info.get("task_description") or self._extract_task(self._initial_obs)

            admissible = info.get("admissible_commands", [])
            admissible_str = ", ".join(admissible) if admissible else "look, inventory"

            # System prompt already contains the full initial observation;
            # the first user message only needs to show admissible commands and prompt the agent.
            system_content = self.SYSTEM_PROMPT_TEMPLATE.format(
                task_description=self._task_desc,
                initial_observation=self._initial_obs,
            )
            self.messages = [{"role": "system", "content": system_content}]

            user_content = (
                f"Admissible commands: {admissible_str}\n\n"
                f"(Step 1/{self.max_steps or '∞'}) What is your first action?"
            )
            self.messages.append({"role": "user", "content": user_content})

        elif isinstance(observation, str) and observation:
            # Subsequent step observation
            admissible = info.get("admissible_commands", [])
            admissible_str = ", ".join(admissible) if admissible else "look, inventory"

            user_content = self.OBSERVATION_TEMPLATE.format(
                observation=observation,
                admissible_commands=admissible_str,
                step=self.step_count + 1,
                max_steps=self.max_steps or "∞",
            )
            self.messages.append({"role": "user", "content": user_content})

    def update_from_model(self, response: str, **kwargs) -> Action:
        """
        Called with the raw LLM output. Parses the action from ```action ... ``` blocks.
        """
        content = self._strip_think(response) if not self.accumulate_thinking else response

        # Parse the action command
        action_text = self._parse_action(content)

        self.messages.append({"role": "assistant", "content": content})

        new_step = Step(
            chat_completions=copy.deepcopy(self.chat_completions),
            thought=content,
            action=action_text,
            model_response=content,
            observation=str(self._current_observation) if self._current_observation else "",
        )
        self._trajectory.steps.append(new_step)
        self.step_count += 1

        return Action(action=action_text)

    def update_from_privileged(self, response: str, **kwargs):
        """
        Inject a draft response as privileged context (TRACE mechanism).

        The draft is appended as an assistant message; a user message with
        PRIVILEGED_REFINEMENT_PROMPT follows so the model can refine it.
        """
        content = self._strip_think(response) if not self.accumulate_thinking else response
        self.messages.append({"role": "assistant", "content": content})
        self.messages.append({"role": "user", "content": self.PRIVILEGED_REFINEMENT_PROMPT})

    @property
    def chat_completions(self) -> list[dict[str, str]]:
        return self.messages

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory

    def reset(self) -> None:
        self._trajectory = Trajectory()
        self.messages = []
        self.step_count = 0
        self._current_observation = None
        self._initial_obs = ""
        self._task_desc = ""

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _strip_think(text: str) -> str:
        """Remove <think>...</think> prefix, keep everything after."""
        _, sep, after = text.partition("</think>")
        return after if sep else text

    @staticmethod
    def _parse_action(text: str) -> str:
        """Extract action from ```action ... ``` block or fall back to last line."""
        # Try ```action ... ``` block
        m = re.search(r"```action\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()

        # Try generic ``` ... ``` block
        m = re.search(r"```\s*\n(.*?)\n```", text, re.DOTALL)
        if m:
            action = m.group(1).strip()
            if action and len(action.split("\n")) == 1:
                return action

        # Fallback: look for the last non-empty line that looks like a command
        lines = text.strip().split("\n")
        for line in reversed(lines):
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("//"):
                # Check if it looks like an ALFWorld command
                cmd_keywords = [
                    "go to", "take", "put", "open", "close", "use",
                    "examine", "look", "inventory", "clean", "heat",
                    "cool", "move", "toggle",
                ]
                if any(line.lower().startswith(kw) for kw in cmd_keywords):
                    return line

        # Last resort: return "look" as a safe no-op
        return "look"

    @staticmethod
    def _extract_task(obs: str) -> str:
        """Extract the task description from the initial observation."""
        lines = obs.strip().split("\n")
        for line in lines:
            if "your task is to" in line.lower():
                return line.strip()
        return lines[0] if lines else "Complete the household task."
