"""
BFCL v4 multi-turn environment for rLLM.

Faithfully implements the official BFCL multi-turn evaluation protocol
(state-based + response-based) as in:

  github.com/ShishirPatil/gorilla
    berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval/
      multi_turn_checker.py

== Episode protocol ==

  reset()  →  obs = {functions, first_user_messages, task_id, total_turns}
  step(action) →
      • If action contains a parsable Python-call code block, execute the calls
        on the model's simulator instances and STAY in the current turn
        (so the model can see results and decide whether to call more).
      • If action contains NO calls (or a "###STOP###" sentinel), TURN ENDS:
          - execute the GT calls for this turn on the GT simulator instances
          - run state_checker (model_instances vs gt_instances)
          - run response_checker (cumulative model results vs GT this-turn results)
          - any failure → episode FAILED (subsequent turns will keep failing,
            but we still continue executing on the model side so cross-turn
            state remains consistent)
          - advance to next turn

  reward (binary) → 1.0 iff every non-empty GT turn passed both checks.
  reward (ratio)  → fraction of GT turns that passed both checks.

== Action format ==

Model output should contain a fenced ```python``` block with one or more
function calls (one per line):

  ```python
  cd(folder='document')
  mkdir(dir_name='temp')
  mv(source='final_report.pdf', destination='temp')
  ```

To signal "this turn is done" (no more calls needed), output ANY response
without a parsable ```python```/```tool_call```/```json``` code block,
or include the literal sentinel ``###TURN_DONE###``.

== Data stored in DatasetRegistry ==

Each row: id, uid, index, category, task_data (JSON str of the full sample).
The full sample MUST contain ``ground_truth`` (list[list[str]]) merged
from the official ``possible_answer`` file.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from rllm.environments.base.base_env import BaseEnv
from rllm.environments.bfcl.api_backend import (
    MultiTurnExecutor,
    response_checker,
    state_checker,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------


_CODE_BLOCK_RE = re.compile(
    r"```(?:python|tool_call|json)\s*\n(.*?)\n```",
    re.DOTALL | re.IGNORECASE,
)
_TURN_DONE_SENTINEL = "###TURN_DONE###"
_STOP_SENTINEL = "###STOP###"


def _split_top_level_calls(block: str) -> list[str]:
    """Split a code block of Python calls into individual call strings.

    Calls may be on separate lines or chained with ``;``. Empty lines and
    Python comments (``# ...``) are skipped. We do not parse arguments;
    the official executor handles that via ``eval``.
    """
    out: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        for piece in line.split(";"):
            piece = piece.strip()
            if piece:
                out.append(piece)
    return out


def _parse_func_calls(text: str) -> list[str]:
    """Extract a list of Python-call source strings from the model output.

    Returns ``[]`` when no callable code block is found OR when the text
    contains an explicit "this turn is done" sentinel.
    """
    if _TURN_DONE_SENTINEL in text or _STOP_SENTINEL in text:
        return []
    calls: list[str] = []
    for m in _CODE_BLOCK_RE.finditer(text):
        body = m.group(1).strip()
        if not body:
            continue
        try:
            parsed_json = json.loads(body)
        except (ValueError, json.JSONDecodeError):
            parsed_json = None
        if isinstance(parsed_json, dict) and "name" in parsed_json:
            calls.append(_dict_to_call_string(parsed_json))
            continue
        if isinstance(parsed_json, list):
            for item in parsed_json:
                if isinstance(item, dict) and "name" in item:
                    calls.append(_dict_to_call_string(item))
            continue
        calls.extend(_split_top_level_calls(body))
    return calls


def _dict_to_call_string(d: dict) -> str:
    """Convert ``{"name": "f", "arguments": {...}}`` into ``"f(k=v, ...)"``."""
    name = str(d.get("name", ""))
    args = d.get("arguments", {}) or {}
    if not isinstance(args, dict):
        return name + "()"
    parts = []
    for k, v in args.items():
        parts.append(f"{k}={v!r}" if not isinstance(v, str) else f"{k}={v!r}")
    return f"{name}({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Function schema loading (official multi_turn_func_doc/*.json)
# ---------------------------------------------------------------------------


_SCHEMA_DIR = os.path.join(os.path.dirname(__file__), "multi_turn_func_doc")
_SCHEMA_FILE_MAP = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
}

_SCHEMA_CACHE: dict[str, list[dict]] = {}


def _load_schemas_for_class(cls_name: str) -> list[dict]:
    if cls_name in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[cls_name]
    fname = _SCHEMA_FILE_MAP.get(cls_name)
    if not fname:
        return []
    path = os.path.join(_SCHEMA_DIR, fname)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        items = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    _SCHEMA_CACHE[cls_name] = items
    return items


def _get_schemas_for_classes(
    involved_classes: list[str],
    excluded_function: list[str] | None = None,
) -> list[dict]:
    """Return concatenated schemas for the involved classes.

    Honours the ``excluded_function`` field used by the ``miss_func`` category
    (a flat ``[func_name, ...]`` list of function names to hide).
    """
    excluded = set(excluded_function or [])
    out: list[dict] = []
    for cls in involved_classes:
        for fn in _load_schemas_for_class(cls):
            if fn.get("name") in excluded:
                continue
            out.append(fn)
    return out


# ---------------------------------------------------------------------------
# BFCLEnv
# ---------------------------------------------------------------------------


class BFCLEnv(BaseEnv):
    """rLLM environment implementing the official BFCL multi-turn protocol."""

    def __init__(
        self,
        task: dict | None = None,
        max_turns: int = 30,
        max_steps_per_turn: int = 10,
        reward_mode: str = "binary",
        **kwargs,
    ):
        if reward_mode not in ("binary", "ratio"):
            raise ValueError(f"reward_mode must be 'binary' or 'ratio'; got {reward_mode!r}")
        self.task_dict = task
        self.max_turns = max_turns
        self.max_steps_per_turn = max_steps_per_turn
        self.reward_mode = reward_mode

        # Episode state
        self._question_turns: list[list[dict]] = []
        self._gt_per_turn: list[list[str]] = []
        self._functions: list[dict] = []
        self._involved: list[str] = []
        self._initial_config: dict = {}
        self._long_context: bool = False

        self._model_exec: MultiTurnExecutor = MultiTurnExecutor()
        self._gt_exec: MultiTurnExecutor = MultiTurnExecutor()

        self._cur_turn_idx: int = 0
        self._in_turn_step_count: int = 0
        self._step_count: int = 0
        self._done: bool = False

        # Per-turn pass record (for ratio reward)
        self._turn_outcomes: list[bool] = []
        # Cumulative model execution results across turns (for response_checker)
        self._cum_model_results: list[str] = []
        # Whether the episode has hit any failure already
        self._episode_failed: bool = False

    # ------------------------------------------------------------------
    # BaseEnv interface
    # ------------------------------------------------------------------

    def reset(self) -> tuple[dict, dict]:
        if self.task_dict is None:
            raise ValueError("task_dict must be set before calling reset()")

        self._question_turns = self.task_dict.get("question", [])
        self._gt_per_turn = self.task_dict.get("ground_truth", []) or []
        self._involved = list(self.task_dict.get("involved_classes", []))
        self._initial_config = self.task_dict.get("initial_config", {})

        category = self.task_dict.get("id", "").rsplit("_", 1)[0]
        self._long_context = ("long_context" in category) or ("composite" in category)

        excluded = self.task_dict.get("excluded_function") or {}
        self._functions = _get_schemas_for_classes(self._involved, excluded)

        # Initialize TWO simulators (model & ground-truth) from the same config
        self._model_exec.load_scenario(self._initial_config, self._involved, self._long_context)
        self._gt_exec.load_scenario(self._initial_config, self._involved, self._long_context)

        self._cur_turn_idx = 0
        self._in_turn_step_count = 0
        self._step_count = 0
        self._done = False
        self._turn_outcomes = []
        self._cum_model_results = []
        self._episode_failed = False

        obs = {
            "task_id": self.task_dict.get("id", "unknown"),
            "functions": self._functions,
            "involved_classes": list(self._involved),
            "first_user_messages": (
                self._question_turns[0] if self._question_turns else []
            ),
            "total_turns": len(self._question_turns),
        }
        return obs, {}

    def step(self, action: str) -> tuple[Any, float, bool, dict]:
        if self._done:
            return "", 0.0, True, {"error": "episode already done"}

        self._step_count += 1
        self._in_turn_step_count += 1

        info: dict = {
            "turn_idx": self._cur_turn_idx,
            "step_in_turn": self._in_turn_step_count,
        }

        if self._step_count >= self.max_turns * self.max_steps_per_turn:
            return self._finalize(info, termination="MAX_STEPS")

        calls = _parse_func_calls(action)
        info["parsed_calls"] = calls

        # Case A: model emitted callable code → execute on model sim, stay in turn
        if calls:
            results = self._model_exec.execute_calls(calls)
            self._cum_model_results.extend(results)
            info["execution_results"] = results

            # Per-turn step limit → force-end turn even if model wants more
            if self._in_turn_step_count >= self.max_steps_per_turn:
                return self._end_turn(info, forced=True)

            # Continue same turn — feed back execution results
            results_str = self._stringify_results(results)
            obs = {
                "tool_call_results": results_str,
                "continue_turn": True,
            }
            return obs, 0.0, False, info

        # Case B: no callable code → end current turn (run GT, score it, advance)
        return self._end_turn(info, forced=False)

    # ------------------------------------------------------------------
    # Turn-ending logic
    # ------------------------------------------------------------------

    def _end_turn(self, info: dict, forced: bool) -> tuple[Any, float, bool, dict]:
        turn_idx = self._cur_turn_idx
        gt_calls = self._gt_per_turn[turn_idx] if turn_idx < len(self._gt_per_turn) else []

        if not gt_calls:
            # Irrelevance turn: pass iff model also produced no calls.
            # `info["parsed_calls"]` is set by step(); if forced=True we got here
            # because the per-turn step cap kicked in, which means the model
            # did emit calls -> irrelevance fail.
            model_made_calls = self._in_turn_step_count > 1 or forced
            outcome = not model_made_calls
            self._turn_outcomes.append(outcome)
            if not outcome:
                self._episode_failed = True
            return self._advance_or_finish(info, turn_outcome=outcome)

        # Execute GT calls on the GT simulator (always, to keep state consistent)
        gt_results = self._gt_exec.execute_calls(gt_calls)
        info["gt_execution_results"] = gt_results

        # If the model has already failed an earlier turn, don't waste check time
        if self._episode_failed:
            self._turn_outcomes.append(False)
            return self._advance_or_finish(info, turn_outcome=False)

        # State check: model_instances vs gt_instances
        st = state_checker(self._model_exec.instances, self._gt_exec.instances)
        if not st["valid"]:
            info["state_check"] = st
            self._episode_failed = True
            self._turn_outcomes.append(False)
            return self._advance_or_finish(info, turn_outcome=False)

        # Response check: cumulative model results vs GT results for THIS turn
        rc = response_checker(self._cum_model_results, gt_results, turn_idx)
        if not rc["valid"]:
            info["response_check"] = rc
            self._episode_failed = True
            self._turn_outcomes.append(False)
            return self._advance_or_finish(info, turn_outcome=False)

        self._turn_outcomes.append(True)
        return self._advance_or_finish(info, turn_outcome=True)

    def _advance_or_finish(self, info: dict, turn_outcome: bool) -> tuple[Any, float, bool, dict]:
        info["turn_outcome"] = turn_outcome
        self._cur_turn_idx += 1
        self._in_turn_step_count = 0

        if self._cur_turn_idx >= len(self._question_turns):
            return self._finalize(info, termination="ALL_TURNS_DONE")

        next_msgs = self._question_turns[self._cur_turn_idx]
        obs = {
            "turn_result": "valid" if turn_outcome else "invalid",
            "next_user_messages": next_msgs,
        }
        return obs, 0.0, False, info

    def _finalize(self, info: dict, termination: str) -> tuple[Any, float, bool, dict]:
        self._done = True
        info["termination"] = termination
        info["turn_outcomes"] = list(self._turn_outcomes)
        reward = self._compute_reward()
        info["reward"] = reward
        return "", reward, True, info

    def close(self):
        pass

    @staticmethod
    def from_dict(env_args: dict) -> "BFCLEnv":
        task_data_str = env_args.get("task_data", "{}")
        if isinstance(task_data_str, bytes):
            task_data_str = task_data_str.decode()
        task_data = json.loads(task_data_str)
        return BFCLEnv(
            task=task_data,
            max_turns=int(env_args.get("max_turns", 30)),
            max_steps_per_turn=int(env_args.get("max_steps_per_turn", 10)),
            reward_mode=str(
                env_args.get("bfcl_reward_mode", env_args.get("reward_mode", "binary"))
            ),
        )

    @staticmethod
    def is_multithread_safe() -> bool:
        return True

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        # Count only turns whose GT was non-empty (or were irrelevance turns).
        scorable = list(self._turn_outcomes)
        if not scorable:
            return 0.0
        if self.reward_mode == "binary":
            return 1.0 if all(scorable) else 0.0
        return sum(1 for x in scorable if x) / float(len(scorable))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _stringify_results(results: list[str], max_chars: int = 2000) -> list[str]:
        out: list[str] = []
        for r in results:
            s = r if isinstance(r, str) else json.dumps(r, ensure_ascii=False, default=str)
            if len(s) > max_chars:
                s = s[:max_chars] + "...(truncated)"
            out.append(s)
        return out
