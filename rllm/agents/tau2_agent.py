"""
Tau2Agent – rLLM BaseAgent for the tau2-bench environment.

The agent reads the domain policy, available tools, and the task ticket, then
interacts via tool calls **and messages to the user** until it calls ###STOP###
or the environment terminates the episode.

At each turn the agent may either:
  - Make a tool call (```tool_call ... ```)
  - Send a message to the user (plain text, no tool_call block)
  - Stop the episode (###STOP### or ``done`` tool)

When the agent sends a message to the user, the environment forwards it to a
user simulator whose response is returned as the next observation.

Privileged-info-injection is fully supported: the engine can supply a draft
response (from the same model with lower token budget), which is inserted as an
assistant turn followed by PRIVILEGED_REFINEMENT_PROMPT before the model
produces its final answer – exactly the same pattern used in FrozenLakeAgent
and AppWorldReactAgent.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any

from rllm.agents.agent import Action, BaseAgent, Step, Trajectory

logger = logging.getLogger(__name__)

STOP_TOKEN = "###STOP###"


class Tau2Agent(BaseAgent):
    """
    ReAct-style agent for tau2-bench environments.

    The agent formats the initial observation (policy, tools, ticket) as the
    system prompt and converts each subsequent environment response into a
    ``user`` turn.  Its own outputs become ``assistant`` turns.

    Args:
        max_steps:               Max interaction steps (forwarded from trainer config).
        use_accumulate_thinking: When True the full model output (including
                                 ``<think>…</think>``) is kept in the messages; when
                                 False the ``<think>`` block is stripped before
                                 appending to the conversation.
    """

    # ------------------------------------------------------------------ #
    # Prompts                                                              #
    # ------------------------------------------------------------------ #

    PRIVILEGED_REFINEMENT_PROMPT: str = (
        "Above is a preliminary drafted tool call (reasoning + JSON) generated based on current context for your reference. "
        "It may be helpful but can be wrong or incomplete; you may follow it closely or revise it.\n"
        "Please produce your final reply for this turn.  "
        "If you want to call a tool, wrap the JSON in a ```tool_call ... ``` block.  "
        "If the task is finished, call the `done` tool or output ###STOP###."
    )

    SYSTEM_PROMPT_TEMPLATE: str = """\
<instructions>
You are a customer service agent that helps the user according to the <policy> provided below.
You will be provided with a ticket that contains the user's request.
You will need to plan and call the appropriate tools to solve the ticket.

In each turn you can either:
- Make a tool call to gather information or perform an action.
- Send a message to the user (e.g. to inform them of the outcome, ask for clarification, or confirm an action).
You cannot do both in the same turn.

When the task is complete, output ###STOP### or call the `done` tool.
Always follow the policy. Always make sure you generate valid JSON only.

Format for tool calls (exactly ONE per turn):
  ```tool_call
  {{"name": "<tool_name>", "arguments": {{<arg_name>: <value>, ...}}}}
  ```
To send a message to the user, simply write your message without any ```tool_call``` block.
Think step by step before acting. Put reasoning before the ```tool_call``` block.
Never fabricate information; use tools to look things up.
</instructions>
<policy>
{policy}
</policy>
<available_tools>
{tools_text}
</available_tools>
<ticket>
{task_description}
</ticket>"""

    TOOL_RESULT_TEMPLATE: str = "Tool result for `{name}`:\n```\n{result}\n```"
    USER_MESSAGE_TEMPLATE: str = "User: {content}"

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
        self._last_tool_name: str = ""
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
          - dict  → initial obs: {"policy", "tools", "task_description"}
          - str   → JSON tool result from a previous step
          - ""    → episode over (after stop)
        """
        if self._trajectory.steps:
            last = self._trajectory.steps[-1]
            last.reward = reward
            last.done = done
            last.info = info

        self._current_observation = observation

        if isinstance(observation, dict) and "policy" in observation:
            # Initial observation – build the system prompt
            system_content = self._format_system_prompt(observation)
            self.messages = [{"role": "system", "content": system_content}]
            user_content = (
                "Please begin. Use tools to investigate and resolve the ticket. "
                "Send messages to the user when you need to inform them of the outcome. "
                "Call `done` or output ###STOP### when the task is fully resolved."
            )
            if self.max_steps is not None:
                user_content += f"\n(You have at most {self.max_steps} turns.)"
            self.messages.append({"role": "user", "content": user_content})

        elif isinstance(observation, dict) and observation.get("type") == "user_message":
            # Response from user simulator
            user_content = self.USER_MESSAGE_TEMPLATE.format(
                content=observation.get("content", ""),
            )
            remaining = (
                f"\n(Steps remaining: {self.max_steps - self.step_count})"
                if self.max_steps is not None
                else ""
            )
            self.messages.append({"role": "user", "content": user_content + remaining})

        elif isinstance(observation, str) and observation:
            # Tool result
            user_content = self.TOOL_RESULT_TEMPLATE.format(
                name=self._last_tool_name or "unknown",
                result=observation,
            )
            remaining = (
                f"\n(Steps remaining: {self.max_steps - self.step_count})"
                if self.max_steps is not None
                else ""
            )
            self.messages.append({"role": "user", "content": user_content + remaining})

        # done / empty observation: nothing to add (episode ending)

    def update_from_model(self, response: str, **kwargs) -> Action:
        """
        Called with the raw LLM output.  Strips think-block if required, records
        a Step, and returns the full response text as the action (the env will
        parse it).
        """
        content = self._strip_think(response) if not self.accumulate_thinking else response

        # Extract tool name for use in the next TOOL_RESULT_TEMPLATE message
        self._last_tool_name = self._extract_tool_name(content)

        self.messages.append({"role": "assistant", "content": content})

        new_step = Step(
            chat_completions=copy.deepcopy(self.chat_completions),
            thought=content,
            action=content,
            model_response=content,
            observation=str(self._current_observation),
        )
        self._trajectory.steps.append(new_step)
        self.step_count += 1

        return Action(action=content)

    def update_from_privileged(self, response: str, **kwargs):
        """
        Inject a draft response as privileged context.

        The draft is appended as an ``assistant`` message; a ``user`` message
        with PRIVILEGED_REFINEMENT_PROMPT follows so the model can refine it.
        This turn does NOT create a Step (no env interaction).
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
        self._last_tool_name = ""

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _strip_think(text: str) -> str:
        """Remove <think>…</think> prefix, keep everything after.</s>"""
        _, sep, after = text.partition("</think>")
        return after if sep else text

    @staticmethod
    def _extract_tool_name(text: str) -> str:
        """Try to find the tool name from a ```tool_call``` block."""
        m = re.search(
            r"```(?:tool_call|json)\s*\n(.*?)\n```",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if m:
            try:
                data = json.loads(m.group(1).strip())
                return str(data.get("name", ""))
            except json.JSONDecodeError:
                pass
        return ""

    def _format_system_prompt(self, obs: dict) -> str:
        """Render the system prompt from the initial observation dict."""
        policy: str = obs.get("policy", "No policy provided.")
        tool_schemas: list[dict] = obs.get("tools", [])
        task_description: str = obs.get("task_description", "No task description.")

        # Compact tool listing: name + description only
        tool_lines: list[str] = []
        for t in tool_schemas:
            name = t.get("name") or t.get("function", {}).get("name", "?")
            desc = (
                t.get("description")
                or t.get("function", {}).get("description", "")
            )
            # Extract parameter names
            props = (
                (t.get("parameters") or t.get("function", {}).get("parameters", {}))
                .get("properties", {})
            )
            param_str = ", ".join(props.keys()) if props else ""
            tool_lines.append(f"• {name}({param_str}) – {desc}")

        tools_text = "\n".join(tool_lines) if tool_lines else "No tools available."

        return self.SYSTEM_PROMPT_TEMPLATE.format(
            policy=policy,
            tools_text=tools_text,
            task_description=task_description,
        )
