"""
BFCLAgent — rLLM BaseAgent for BFCL v4 multi-turn function-calling tasks.

Output protocol (must match BFCLEnv parser):

  Reasoning (optional)…

  ```python
  cd(folder='document')
  mkdir(dir_name='temp')
  mv(source='final_report.pdf', destination='temp')
  ```

  • Multiple calls within a single block are executed in order on the
    SAME simulator state, and the model can see their results before the
    next assistant turn.
  • To say "I have no more calls for this user request", emit any text
    WITHOUT a ```python``` (or ```tool_call```) block, optionally with the
    sentinel ``###TURN_DONE###``. The env then runs the GT for this turn
    and advances to the next user request.

Privileged-info injection (TRACE privileged-info injection):
  ``update_from_privileged(draft)`` injects the draft as an assistant
  turn followed by a refinement prompt; identical pattern to the other
  agents in this codebase.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any

from rllm.agents.agent import Action, BaseAgent, Step, Trajectory

logger = logging.getLogger(__name__)


class BFCLAgent(BaseAgent):
    PRIVILEGED_REFINEMENT_PROMPT: str = (
        "Above is a draft set of function calls generated for your reference. "
        "It may be correct or may need adjustment – review it carefully.\n"
        "Please produce your **final** function calls for this turn in a "
        "```python``` block (one call per line). "
        "If no further calls are needed, respond without any code block "
        "(optionally with ``###TURN_DONE###``)."
    )

    SYSTEM_PROMPT_TEMPLATE: str = """\
You are a function-calling assistant for the Berkeley Function Calling Leaderboard (BFCL) v4 multi-turn benchmark.

For every user request, you may issue one or more function calls. After each
batch of calls you receive their execution results, then decide whether to
issue more calls or move on. The available functions for this task are:

{functions_text}

# Output format

Wrap calls in a ```python``` code block, one call per line, using Python
keyword-argument syntax. Example:

  ```python
  cd(folder='document')
  mkdir(dir_name='temp')
  mv(source='final_report.pdf', destination='temp')
  ```

# When you are done with the current user request

Respond WITHOUT any code block (you may include ``###TURN_DONE###``). The
environment will then move on to the next user request (if any).

# Important rules
1. Do NOT invent function or argument names — use exactly the schemas above.
2. Respect required arguments and their types (string, integer, etc.).
3. You may chain several calls in one block; they are executed in order.
4. Do not repeat calls that already succeeded in earlier turns; the
   simulator state is preserved across turns.
{thinking_instruction}"""

    BRIEF_THINKING_INSTRUCTION: str = """
# Thinking style (STRICT)
You MUST think inside <think>...</think> before acting, but keep it SHORT:
- Maximum **2 sentences**: (1) what the user wants, (2) which function(s) to call.
- Do NOT restate function schemas, list parameters, or analyse edge cases.
- Do NOT exceed 50 words inside <think>.
Example of good thinking: <think>User wants to create a folder "docs". I'll call mkdir.</think>
"""

    DELIBERATION_INSTRUCTION: str = """
# Deliberation (required)
Before each ```python``` block, write ONE short line beginning with "Deliberation:" that
states what the user wants and which function(s) you will call. Keep it under 2 sentences
/ 50 words, then output the function calls.

Example:
Deliberation: User wants the nearest airport for Rivermist; I'll call get_nearest_airport_by_city.

```python
get_nearest_airport_by_city(location='Rivermist')
```
"""

    TURN_FEEDBACK_TEMPLATE: str = (
        "Tool execution results:\n{results}\n\n"
        "If you need to issue more calls for the SAME user request, output "
        "another ```python``` block. Otherwise respond without a code block "
        "to move on."
    )

    NEXT_TURN_TEMPLATE: str = (
        "Previous user request finished ({status}).\n\n"
        "**Next user request:**\n{next_user_content}"
    )

    def __init__(
        self,
        max_steps: int | None = None,
        use_accumulate_thinking: bool = True,
        use_brief_thinking: bool = False,
        use_deliberation_prompt: bool = False,
    ):
        self._trajectory = Trajectory()
        self.messages: list[dict[str, str]] = []
        self.step_count: int = 0
        self.accumulate_thinking: bool = use_accumulate_thinking
        self.brief_thinking: bool = use_brief_thinking
        self.deliberation_prompt: bool = use_deliberation_prompt
        self.max_steps: int | None = max_steps
        self._current_observation: Any = None
        self.reset()

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    def update_from_env(
        self,
        observation: Any,
        reward: float,
        done: bool,
        info: dict,
        **kwargs,
    ):
        if self._trajectory.steps:
            last = self._trajectory.steps[-1]
            last.reward = reward
            last.done = done
            last.info = info

        self._current_observation = observation

        if isinstance(observation, dict) and "functions" in observation:
            system_content = self._format_system_prompt(observation)
            self.messages = [{"role": "system", "content": system_content}]
            user_content = self._extract_user_content(
                observation.get("first_user_messages", [])
            )
            hint = ""
            total_turns = observation.get("total_turns", 0)
            if total_turns > 1:
                hint += f"\n\n*(This task has {total_turns} user request(s) total.)*"
            if self.max_steps is not None:
                hint += f"\n*(You have at most {self.max_steps} agent steps.)*"
            self.messages.append({"role": "user", "content": user_content + hint})

        elif isinstance(observation, dict) and "tool_call_results" in observation:
            results = observation.get("tool_call_results", [])
            results_text = "\n".join(f"{i+1}. {r}" for i, r in enumerate(results))
            self.messages.append({
                "role": "user",
                "content": self.TURN_FEEDBACK_TEMPLATE.format(results=results_text),
            })

        elif isinstance(observation, dict) and "next_user_messages" in observation:
            next_text = self._extract_user_content(
                observation.get("next_user_messages", [])
            )
            status = observation.get("turn_result", "done")
            self.messages.append({
                "role": "user",
                "content": self.NEXT_TURN_TEMPLATE.format(
                    status=status,
                    next_user_content=next_text,
                ),
            })

    def update_from_model(self, response: str, **kwargs) -> Action:
        content = self._strip_think(response) if not self.accumulate_thinking else response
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
        content = self._strip_think(response) if not self.accumulate_thinking else response
        self.messages.append({"role": "assistant", "content": content})
        self.messages.append({
            "role": "user",
            "content": self.PRIVILEGED_REFINEMENT_PROMPT,
        })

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

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_think(text: str) -> str:
        _, sep, after = text.partition("</think>")
        return after if sep else text

    def _format_system_prompt(self, obs: dict) -> str:
        functions = obs.get("functions", [])
        lines: list[str] = []
        for fn in functions:
            name = fn.get("name", "?")
            desc = fn.get("description", "")
            params = fn.get("parameters", {}) or {}
            props = params.get("properties", {}) or {}
            required = set(params.get("required", []))
            param_parts = []
            for p_name, p_schema in props.items():
                p_type = p_schema.get("type", "any")
                req_marker = " [required]" if p_name in required else ""
                p_desc = p_schema.get("description", "")
                line = f"    {p_name}: {p_type}{req_marker}"
                if p_desc:
                    line += f"  # {p_desc[:120]}"
                param_parts.append(line)
            lines.append(f"### {name}")
            if desc:
                lines.append(desc[:400])
            if param_parts:
                lines.append("Parameters:")
                lines.extend(param_parts)
            lines.append("")
        functions_text = "\n".join(lines) if lines else "(no functions available)"
        if self.deliberation_prompt:
            thinking_instruction = self.DELIBERATION_INSTRUCTION
        elif self.brief_thinking:
            thinking_instruction = self.BRIEF_THINKING_INSTRUCTION
        else:
            thinking_instruction = ""
        return self.SYSTEM_PROMPT_TEMPLATE.format(
            functions_text=functions_text,
            thinking_instruction=thinking_instruction,
        )

    @staticmethod
    def _extract_user_content(messages: list[dict]) -> str:
        parts: list[str] = []
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content", "")
                if content:
                    parts.append(str(content))
        return "\n".join(parts) if parts else ""
