"""
Tau2-bench environment wrapper for rLLM.

This module wraps the tau2-bench Environment into the rLLM BaseEnv interface so it
can be used with AgentExecutionEngine + privileged-info-injection PPO training.

The environment prefers **solo mode** when the tau2 domain supports it (e.g. telecom):
the agent drives the episode purely by making tool calls (no live user simulator).
Domains such as retail/airline reject solo_mode in tau2-bench; for those domains a
**user simulator** (powered by ``user_sim_llm``, default gpt-4.1-mini) is used so
that the agent can send text messages to the user and get realistic responses.  This
enables the COMMUNICATE evaluation dimension (≈35% of retail tasks).

Reward is computed using the **official tau2 evaluate_simulation** pipeline
(EvaluationType.ALL), which combines:
  - ENV (DB hash comparison + env assertions)
  - ACTION (golden tool-call matching)
  - COMMUNICATE (information communicated to user)

weighted by each task's ``evaluation_criteria.reward_basis``.

If the agent does not terminate within ``max_steps``, the episode is treated as
MAX_STEPS termination and reward is 0.0 (matching official behaviour).
"""

from __future__ import annotations

import importlib
import json
import logging
import re
import uuid
from typing import Any

from rllm.environments.base.base_env import BaseEnv

logger = logging.getLogger(__name__)

# tau2-bench rejects ``solo_mode=True`` for some domains (see domains/*/environment.py).
# Prefer a static allowlist-style opt-out so we do not WARN on every env.reset().
_TAU2_KNOWN_NON_SOLO_DOMAINS: frozenset[str] = frozenset({"retail", "airline"})
_tau2_non_solo_domains_runtime: set[str] = set()

# ---------------------------------------------------------------------------
# Lazy tau2 import helpers
# ---------------------------------------------------------------------------

_tau2_available: bool | None = None


def _ensure_tau2():
    """Raise a clear error if the tau2 package is not importable."""
    global _tau2_available
    if _tau2_available is None:
        try:
            importlib.import_module("tau2.registry")
            _tau2_available = True
        except ImportError as exc:
            _tau2_available = False
            raise ImportError(
                "tau2 package not found.  Add tau2-bench/src to PYTHONPATH or "
                "install it: pip install -e examples/tau2-bench-main/"
            ) from exc
    elif not _tau2_available:
        raise ImportError("tau2 package is not available.")


# ---------------------------------------------------------------------------
# Env class
# ---------------------------------------------------------------------------

STOP_TOKEN = "###STOP###"
DONE_TOOL_NAME = "done"


class Tau2Env(BaseEnv):
    """
    Tau2-bench environment for rLLM reinforcement learning.

    Interface contract (matches AppWorldEnv / FrozenLakeEnv style):
      - reset(task_dict)  ->  (observation: dict, info: dict)
      - step(action: str) ->  (observation: str, reward: float, done: bool, info: dict)
      - from_dict(info)

    Action format produced by Tau2Agent (and parsed here):

        Tool call:
            ```tool_call
            {"name": "cancel_booking", "arguments": {"booking_id": "XY123"}}
            ```

        Stop / done:
            Any message containing ###STOP### or a tool_call to "done"

    Observation format returned to the agent:
      - After reset:  dict with keys "policy", "tools", "task_description"
      - After tool call: str (JSON tool result)
      - On done:       empty str ""
    """

    _TOOL_CALL_RE = re.compile(
        r"```(?:tool_call|json)\s*\n(.*?)\n```",
        re.DOTALL | re.IGNORECASE,
    )

    def __init__(
        self,
        task: dict | None = None,
        max_steps: int = 30,
        reward_mode: str = "binary",
        user_sim_llm: str | None = None,
        force_non_solo: bool = False,
        **kwargs,
    ):
        """
        Args:
            task: Dict with keys "domain", "task_id" (and optional "index", "uid").
            max_steps: Maximum tool-call steps before forced episode end.
            reward_mode:
                ``"binary"`` (default / for validation):
                    Official evaluate_simulation with EvaluationType.ALL.
                    All-or-nothing reward (matches tau2 leaderboard).
                ``"ratio"`` (training):
                    Replaces ACTION component with matched/total ratio.
                    Also gives partial credit on max_steps truncation, so the
                    model gets a non-zero gradient signal even before it
                    learns to STOP.
            user_sim_llm: LLM model name for the user simulator (e.g.
                ``"gpt-4.1-mini"``).  When set and the domain does not support
                solo_mode, a tau2 ``UserSimulator`` is instantiated so the agent
                can communicate with the user.  When ``None``, text-only agent
                outputs are treated as implicit stop (backward-compatible).
            force_non_solo: When True, disable solo_mode even for domains that
                support it (e.g. telecom).  This makes the agent interact with a
                live user simulator instead of calling user-tools directly,
                matching the official ``default`` evaluation mode.
        """
        self.task_dict: dict | None = task
        self.max_steps: int = max_steps
        self.reward_mode = reward_mode
        self.user_sim_llm: str | None = user_sim_llm
        self.force_non_solo: bool = force_non_solo

        self._domain: str = ""
        self._tau2_env = None
        self._tau2_task = None
        self._solo_mode: bool = True
        self._executed_tool_calls: list = []
        self._tau2_messages: list = []
        self._current_step: int = 0
        self._done: bool = False
        self._termination_reason: str = "agent_stop"

        # User simulator (created in reset() for non-solo domains)
        self._user_sim = None
        self._user_state = None

        # Last-episode reward decomposition. Both numbers are always populated
        # by ``_compute_reward`` regardless of ``reward_mode`` so we can log
        # the official binary score alongside the ratio score used for PPO.
        self.last_binary_reward: float = 0.0
        self.last_ratio_reward: float = 0.0

    # ------------------------------------------------------------------
    # BaseEnv interface
    # ------------------------------------------------------------------

    def reset(self) -> tuple[dict, dict]:
        """
        Reset the environment for the task supplied at construction (or via .task_dict).

        Returns:
            obs: dict with keys:
                "policy"          - domain policy text
                "tools"           - list of OpenAI-schema dicts (includes "done" tool)
                "task_description"- ticket string (or user instructions fallback)
            info: {}
        """
        _ensure_tau2()

        from tau2.registry import registry  # type: ignore[import]

        task_dict = self.task_dict
        if task_dict is None:
            raise ValueError("task_dict must be set before calling reset()")

        domain: str = task_dict["domain"]
        task_id: str = str(task_dict["task_id"])
        self._domain = domain

        env_constructor = registry.get_env_constructor(domain)
        # solo_mode=True merges user_tools into assistant tools so the agent
        # can call diagnostic tools like check_status_bar / check_network_status
        # mentioned in the telecom policy.  Must match solo_mode passed to
        # evaluate_simulation in _compute_reward.
        unsupported_solo = (
            self.force_non_solo
            or domain in _TAU2_KNOWN_NON_SOLO_DOMAINS
            or domain in _tau2_non_solo_domains_runtime
        )
        if unsupported_solo:
            self._tau2_env = env_constructor()
            self._solo_mode = False
        else:
            try:
                self._tau2_env = env_constructor(solo_mode=True)
                self._solo_mode = True
            except (ValueError, TypeError) as e:
                _tau2_non_solo_domains_runtime.add(domain)
                logger.info(
                    "Domain %r does not support solo_mode (%s); using multi-agent mode "
                    "(cached for this process; solo_mode will not be retried).",
                    domain,
                    e,
                )
                self._tau2_env = env_constructor()
                self._solo_mode = False

        tasks_loader = registry.get_tasks_loader(domain)
        all_tasks = tasks_loader()
        matched = [t for t in all_tasks if str(t.id) == task_id]
        if not matched:
            raise ValueError(f"Task '{task_id}' not found in domain '{domain}'.")
        self._tau2_task = matched[0]

        task = self._tau2_task
        init_data = task.initial_state.initialization_data if task.initial_state else None
        init_actions = task.initial_state.initialization_actions if task.initial_state else None
        self._tau2_env.set_state(
            initialization_data=init_data,
            initialization_actions=init_actions,
            message_history=[],
        )

        self._executed_tool_calls = []
        self._tau2_messages = []
        self._current_step = 0
        self._done = False
        self._termination_reason = "agent_stop"
        self.last_binary_reward = 0.0
        self.last_ratio_reward = 0.0

        # Initialize user simulator for non-solo domains when user_sim_llm is set
        self._user_sim = None
        self._user_state = None
        if not self._solo_mode and self.user_sim_llm:
            self._init_user_simulator()

        obs = self._build_initial_obs()
        return obs, {}

    def step(self, action: str) -> tuple[Any, float, bool, dict]:
        """
        Execute one step.

        Args:
            action: Raw text output from the agent.  Should contain a
                    ```tool_call ... ``` block with JSON, or ###STOP###.

        Returns:
            (observation, reward, done, info)
        """
        if self._done:
            return "", 0.0, True, {"error": "episode already done"}

        self._current_step += 1
        force_done = self._current_step >= self.max_steps

        # Check for explicit stop token
        if STOP_TOKEN in action:
            self._done = True
            self._termination_reason = "agent_stop"
            self._record_assistant_message(action, is_stop=True)
            reward = self._compute_reward()
            return "", reward, True, {"stop": "agent_stop"}

        # Parse tool call
        tool_call = self._parse_tool_call(action)

        if tool_call is None:
            # No tool call – either forward to user simulator or treat as stop
            if self._user_sim is not None:
                return self._handle_user_message(action, force_done)
            # No user simulator → implicit stop (backward compatible)
            self._done = True
            self._termination_reason = "agent_stop"
            self._record_assistant_message(action, is_stop=True)
            reward = self._compute_reward()
            return "", reward, True, {"stop": "no_tool_call"}

        tool_name = tool_call.get("name", "")
        tool_args = tool_call.get("arguments", {})

        # Handle "done" tool call as stop
        if tool_name == DONE_TOOL_NAME:
            self._done = True
            self._termination_reason = "agent_stop"
            self._record_assistant_message(action, is_stop=True)
            reward = self._compute_reward()
            return "", reward, True, {"stop": "done_tool"}

        # Execute via tau2 env
        from tau2.data_model.message import ToolCall as Tau2ToolCall  # type: ignore[import]

        tc = Tau2ToolCall(
            id=str(uuid.uuid4()),
            name=tool_name,
            arguments=tool_args,
            requestor="assistant",
        )
        tool_msg = self._tau2_env.get_response(tc)

        self._executed_tool_calls.append(tc)

        # Record messages for official evaluation
        self._record_assistant_message(action, tool_calls=[tc])
        self._tau2_messages.append(tool_msg)

        obs = tool_msg.content or ""  # tau2 content is usually str; guard against None
        error = tool_msg.error

        if force_done:
            self._done = True
            self._termination_reason = "max_steps"
            reward = self._compute_reward()
            return obs, reward, True, {"error": error, "stop": "max_steps"}

        return obs, 0.0, False, {"error": error}

    def close(self):
        self._tau2_env = None
        self._tau2_task = None
        self._user_sim = None
        self._user_state = None

    @staticmethod
    def from_dict(info: dict) -> "Tau2Env":
        merged = dict(info)
        rm = merged.pop("tau2_reward_mode", merged.pop("reward_mode", "binary"))
        ms = merged.pop("max_steps", 30)
        usl = merged.pop("user_sim_llm", None)
        fns = merged.pop("force_non_solo", False)
        if isinstance(fns, str):
            fns = fns.lower() in ("true", "1", "yes")
        return Tau2Env(
            task=merged, max_steps=int(ms), reward_mode=str(rm),
            user_sim_llm=str(usl) if usl else None,
            force_non_solo=bool(fns),
        )

    @staticmethod
    def is_multithread_safe() -> bool:
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_initial_obs(self) -> dict:
        """Build the initial observation dict shown to the agent."""
        task = self._tau2_task
        env = self._tau2_env

        policy = env.get_policy()

        # In solo mode the agent is also the "user", so expose user_tools
        # (device-diagnostic tools like check_status_bar, check_network_status)
        # alongside the regular assistant tools.  get_tools() only returns
        # assistant tools even after set_solo_mode(True).
        tools = env.get_tools()
        if self._solo_mode and getattr(env, "user_tools", None) is not None:
            try:
                tools = tools + env.get_user_tools()
            except Exception as exc:
                logger.warning("Could not fetch user_tools for solo mode: %s", exc)
        tool_schemas = [t.openai_schema for t in tools]

        # Inject the "done" stop tool so the agent knows how to terminate
        done_tool_schema = {
            "type": "function",
            "function": {
                "name": DONE_TOOL_NAME,
                "description": "Call this function when you have completed the task.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
        tool_schemas.append(done_tool_schema)

        if task.ticket:
            task_description = task.ticket
        else:
            instructions = task.user_scenario.instructions
            task_description = str(instructions)

        return {
            "policy": policy,
            "tools": tool_schemas,
            "task_description": task_description,
        }

    def _init_user_simulator(self):
        """Create a tau2 UserSimulator for non-solo domains (retail, airline)."""
        from tau2.user.user_simulator import UserSimulator  # type: ignore[import]

        task = self._tau2_task
        instructions = None
        if task.user_scenario and task.user_scenario.instructions:
            instructions = task.user_scenario.instructions

        self._user_sim = UserSimulator(
            tools=None,
            instructions=instructions,
            llm=self.user_sim_llm,
            llm_args={"temperature": 0.0},
        )
        self._user_state = self._user_sim.get_init_state()

    def _handle_user_message(
        self, action: str, force_done: bool,
    ) -> tuple[Any, float, bool, dict]:
        """Forward a text-only agent output to the user simulator and return the response."""
        from tau2.data_model.message import AssistantMessage  # type: ignore[import]
        from tau2.user.user_simulator import UserSimulator  # type: ignore[import]

        # Record assistant's text message (not a stop, not a tool call)
        self._record_assistant_message(action)

        # Build an AssistantMessage to pass to the user simulator
        clean_text = self._strip_thinking(action)
        agent_msg = AssistantMessage(role="assistant", content=clean_text)

        try:
            user_msg, self._user_state = self._user_sim.generate_next_message(
                agent_msg, self._user_state,
            )
        except Exception as e:
            logger.warning("User simulator failed (%s); treating as agent_stop", e)
            self._done = True
            self._termination_reason = "agent_stop"
            reward = self._compute_reward()
            return "", reward, True, {"stop": "user_sim_error", "error": str(e)}

        self._tau2_messages.append(user_msg)

        # Check if user wants to stop
        if UserSimulator.is_stop(user_msg):
            self._done = True
            self._termination_reason = "user_stop"
            reward = self._compute_reward()
            return "", reward, True, {"stop": "user_stop"}

        user_reply = user_msg.content or ""

        if force_done:
            self._done = True
            self._termination_reason = "max_steps"
            reward = self._compute_reward()
            return (
                {"type": "user_message", "content": user_reply},
                reward, True, {"stop": "max_steps"},
            )

        return {"type": "user_message", "content": user_reply}, 0.0, False, {}

    @staticmethod
    def _strip_thinking(text: str) -> str:
        """Remove <think>…</think> block, keep everything after."""
        _, sep, after = text.partition("</think>")
        return after.strip() if sep else text

    def _record_assistant_message(
        self,
        text: str,
        tool_calls: list | None = None,
        is_stop: bool = False,
    ):
        """Record an AssistantMessage in tau2 format for evaluation."""
        from tau2.data_model.message import AssistantMessage  # type: ignore[import]

        if is_stop:
            msg = AssistantMessage(
                role="assistant",
                content=STOP_TOKEN,
                tool_calls=None,
            )
        elif tool_calls:
            msg = AssistantMessage(
                role="assistant",
                content=text,
                tool_calls=tool_calls,
            )
        else:
            msg = AssistantMessage(
                role="assistant",
                content=text,
                tool_calls=None,
            )
        self._tau2_messages.append(msg)

    def _parse_tool_call(self, text: str) -> dict | None:
        """Extract the first JSON tool call from the agent's text output."""
        m = self._TOOL_CALL_RE.search(text)
        if m:
            raw = m.group(1).strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Failed to parse tool_call JSON: %s", raw[:200])
                return None
        # Fallback: try to parse the whole text as JSON
        try:
            parsed = json.loads(text.strip())
            if isinstance(parsed, dict) and "name" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass
        return None

    def _compute_reward(self) -> float:
        """
        Compute episode reward.

        reward_mode="binary"  (default / validation):
            Uses official evaluate_simulation (EvaluationType.ALL).  Each
            component (ENV/ACTION/COMMUNICATE) is 0-or-1; they are multiplied
            together.  Matches the official tau2 leaderboard metric.

        reward_mode="ratio"  (training):
            Replaces the ACTION component with a *partial-credit ratio*
            (matched_golden_actions / total_golden_actions) while keeping the
            ENV/DB component binary.  This ensures a non-zero gradient signal
            even when the model only partially succeeds.

        For monitoring we always populate ``self.last_binary_reward`` and
        ``self.last_ratio_reward`` so the trainer can log both side-by-side.
        Binary is 0.0 on max_steps termination (matching official behaviour);
        ratio still gives partial credit on max_steps.
        """
        binary, ratio = self._compute_both_rewards()
        self.last_binary_reward = float(binary)
        self.last_ratio_reward = float(ratio)
        return self.last_ratio_reward if self.reward_mode == "ratio" else self.last_binary_reward

    def _compute_both_rewards(self) -> tuple[float, float]:
        """Compute (binary, ratio) reward simultaneously for monitoring."""
        from tau2.data_model.simulation import SimulationRun, TerminationReason  # type: ignore[import]
        from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation  # type: ignore[import]

        # Official: non agent_stop/user_stop terminations get binary 0.
        # Ratio mode still gives partial credit so the model has a gradient
        # signal even when it forgets to STOP.
        if self._termination_reason == "max_steps":
            return 0.0, self._compute_reward_action_ratio()

        if self._termination_reason == "user_stop":
            termination = TerminationReason.USER_STOP
        else:
            termination = TerminationReason.AGENT_STOP

        try:
            sim = SimulationRun(
                id=str(uuid.uuid4()),
                task_id=str(self._tau2_task.id),
                start_time="",
                end_time="",
                duration=0.0,
                termination_reason=termination,
                messages=self._tau2_messages,
            )

            reward_info = evaluate_simulation(
                simulation=sim,
                task=self._tau2_task,
                evaluation_type=EvaluationType.ALL,
                solo_mode=getattr(self, "_solo_mode", True),
                domain=self._domain,
            )

            binary = float(reward_info.reward)
            ratio = self._blend_ratio_reward(reward_info)
            return binary, ratio

        except Exception as e:
            logger.warning(
                "Official evaluate_simulation failed, falling back to action-only: %s", e
            )
            return self._compute_reward_action_only(), self._compute_reward_action_ratio()

    def extra_trajectory_metrics(self) -> dict:
        """
        Hook read by AgentExecutionEngine to add per-trajectory monitoring
        metrics (mean/min/max are aggregated by the trainer as ``traj/<k>_*``).

        We expose both reward modes so swanlab shows the official binary
        leaderboard score next to the partial-credit ratio used for PPO.
        """
        return {
            "binary_reward": self.last_binary_reward,
            "ratio_reward": self.last_ratio_reward,
        }

    def _blend_ratio_reward(self, reward_info) -> float:
        """
        Replace the all-or-nothing ACTION component in *reward_info* with a
        ratio of matched golden actions, keeping the ENV/DB component binary.

        Formula (when both ACTION and ENV are in reward_basis):
            ratio_reward = env_reward * (matched_actions / total_actions)

        If only ACTION is in the basis:
            ratio_reward = matched_actions / total_actions

        If only ENV is in the basis (no actions to match):
            ratio_reward = env_reward  (unchanged binary)
        """
        from tau2.data_model.tasks import RewardType  # type: ignore[import]
        from tau2.evaluator.evaluator_action import ActionEvaluator  # type: ignore[import]

        task = self._tau2_task
        if task is None or task.evaluation_criteria is None:
            return float(reward_info.reward)

        reward_basis = set(task.evaluation_criteria.reward_basis)

        # Compute action ratio (partial credit)
        action_ratio: float | None = None
        if RewardType.ACTION in reward_basis:
            golden_actions = task.evaluation_criteria.actions or []
            if golden_actions:
                action_checks = ActionEvaluator.evaluate_actions(
                    self._tau2_messages, golden_actions
                )
                matched = sum(1 for ac in action_checks if ac.action_match)
                action_ratio = matched / len(action_checks)
            else:
                action_ratio = 1.0  # no actions required → full credit

        # Extract env binary reward from breakdown
        env_reward: float = 1.0
        env_types = {RewardType.DB, RewardType.ENV_ASSERTION}
        if reward_info.reward_breakdown and (reward_basis & env_types):
            for rt in env_types:
                if rt in reward_basis and rt in reward_info.reward_breakdown:
                    env_reward *= float(reward_info.reward_breakdown[rt])

        # Combine
        if action_ratio is None:
            # No ACTION component – return env binary unchanged
            return env_reward
        if not (reward_basis & env_types):
            # No ENV component
            return action_ratio
        return env_reward * action_ratio

    def _compute_reward_action_only(self) -> float:
        """
        Fallback: ACTION-only reward matching (legacy behaviour).
        1.0 only if all assistant golden actions are matched, else 0.0.
        """
        task = self._tau2_task
        if task is None or task.evaluation_criteria is None:
            return 0.0

        expected_actions = task.evaluation_criteria.actions or []
        agent_actions = [a for a in expected_actions if a.requestor == "assistant"]

        if not agent_actions:
            return 0.0

        matched = 0
        used_indices: set[int] = set()
        for expected in agent_actions:
            for idx, tc in enumerate(self._executed_tool_calls):
                if idx in used_indices:
                    continue
                if expected.compare_with_tool_call(tc):
                    matched += 1
                    used_indices.add(idx)
                    break

        return 1.0 if matched == len(agent_actions) else 0.0

    def _compute_reward_action_ratio(self) -> float:
        """
        Fallback for ratio mode when evaluate_simulation crashes.
        Returns matched_golden_actions / total_golden_actions (partial credit).
        """
        from tau2.evaluator.evaluator_action import ActionEvaluator  # type: ignore[import]

        task = self._tau2_task
        if task is None or task.evaluation_criteria is None:
            return 0.0

        golden_actions = task.evaluation_criteria.actions or []
        if not golden_actions:
            return 1.0

        try:
            action_checks = ActionEvaluator.evaluate_actions(
                self._tau2_messages, golden_actions
            )
            matched = sum(1 for ac in action_checks if ac.action_match)
            return matched / len(action_checks) if action_checks else 0.0
        except Exception as e:
            logger.warning("Action ratio computation failed: %s", e)
            return 0.0
