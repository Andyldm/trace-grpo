# Adapted by the TRACE authors from the BFCL multi-turn evaluation code.
"""
Faithful port of BFCL v4 official multi-turn executor.

Sources (verbatim, with package paths adjusted):
  github.com/ShishirPatil/gorilla
    berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval/
      multi_turn_utils.py
      multi_turn_checker.py

Differences vs official:
  • Class instances are stored *per executor instance* (not in module globals)
    so multiple BFCLEnv (Ray actors / threads) don't collide.
  • Otherwise identical: state_checker compares public attrs;
    response_checker uses unordered subsequence on stringified results.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import re
from typing import Any

# Class-name → module path inside this package
_CLASS_FILE_PATH_MAPPING = {
    "GorillaFileSystem": "rllm.environments.bfcl.api_backend.gorilla_file_system",
    "MathAPI": "rllm.environments.bfcl.api_backend.math_api",
    "MessageAPI": "rllm.environments.bfcl.api_backend.message_api",
    "TwitterAPI": "rllm.environments.bfcl.api_backend.posting_api",
    "TicketAPI": "rllm.environments.bfcl.api_backend.ticket_api",
    "TradingBot": "rllm.environments.bfcl.api_backend.trading_bot",
    "TravelAPI": "rllm.environments.bfcl.api_backend.travel_booking",
    "VehicleControlAPI": "rllm.environments.bfcl.api_backend.vehicle_control",
}

_STATELESS_CLASSES = {"MathAPI"}

# Functions that are dangerous to eval; mirror the official block list
_DENY_FUNCS = {"kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run"}


# ---------------------------------------------------------------------------
# Function-call source-string parsing (Python expression)
# ---------------------------------------------------------------------------


def _process_method_calls(function_call_string: str, instance_mapping: dict) -> str:
    """Prepend instance attribute name to bare method names."""

    def replace_function(match: re.Match) -> str:
        func_name = match.group(1)
        if func_name in instance_mapping:
            return f"{instance_mapping[func_name]}.{func_name}"
        return func_name

    pattern = r"\b([a-zA-Z_]\w*)\s*(?=\()"
    return re.sub(pattern, replace_function, function_call_string)


# ---------------------------------------------------------------------------
# Per-env executor (instance-scoped; replaces gorilla's `globals()` cache)
# ---------------------------------------------------------------------------


class MultiTurnExecutor:
    """
    Holds one set of API instances and executes Python-source function calls.

    Used twice per episode by BFCLEnv:
      - once for the model (apply model's calls turn-by-turn)
      - once for the ground truth (apply GT's calls turn-by-turn)

    Then state_checker / response_checker compare the two MultiTurnExecutors.
    """

    def __init__(self):
        self.instances: dict[str, Any] = {}
        # method_name → instance attribute key in self._eval_globals
        self._method_to_name: dict[str, str] = {}
        # eval globals: {instance_attr_key: instance_obj, ...}
        self._eval_globals: dict[str, Any] = {}

    def load_scenario(
        self,
        initial_config: dict,
        involved_classes: list[str],
        long_context: bool = False,
    ) -> None:
        self.instances.clear()
        self._method_to_name.clear()
        self._eval_globals.clear()

        for cls_name in involved_classes:
            if cls_name not in _CLASS_FILE_PATH_MAPPING:
                raise ValueError(f"Unknown BFCL class: {cls_name}")

            module = importlib.import_module(_CLASS_FILE_PATH_MAPPING[cls_name])
            class_ = getattr(module, cls_name)
            instance = class_()

            if cls_name not in _STATELESS_CLASSES:
                cfg = initial_config.get(cls_name, {})
                instance._load_scenario(copy.deepcopy(cfg), long_context=long_context)

            attr_key = f"_inst_{cls_name}"
            self.instances[cls_name] = instance
            self._eval_globals[attr_key] = instance

            for method_name, _ in inspect.getmembers(instance, predicate=inspect.ismethod):
                if method_name.startswith("_"):
                    continue
                self._method_to_name[method_name] = attr_key

    def execute_calls(self, func_call_list: list[str]) -> list[str]:
        """Execute each Python source call string; return stringified results."""
        results: list[str] = []
        for func_call in func_call_list:
            processed = _process_method_calls(func_call, self._method_to_name)
            try:
                head = processed
                if "(" in head:
                    head = head.split("(", 1)[0]
                if "." in head:
                    head = head.rsplit(".", 1)[1]
                if head in _DENY_FUNCS:
                    raise RuntimeError(f"Function call {head} is not allowed.")

                value = eval(processed, self._eval_globals)  # noqa: S307

                if isinstance(value, str):
                    pass
                elif isinstance(value, dict):
                    try:
                        value = json.dumps(value)
                    except Exception:
                        value = str(value)
                else:
                    value = str(value)
                results.append(value)
            except Exception as exc:
                results.append(f"Error during execution: {exc}")
        return results


# ---------------------------------------------------------------------------
# State-based and response-based checkers (verbatim port)
# ---------------------------------------------------------------------------


def _compare_instances(model_obj, gt_obj) -> tuple[bool, dict]:
    if type(model_obj) is not type(gt_obj):
        return False, {"_type_mismatch": (type(model_obj).__name__, type(gt_obj).__name__)}
    differences: dict = {}
    valid = True
    for attr_name in vars(gt_obj):
        if attr_name.startswith("_"):
            continue
        if getattr(model_obj, attr_name) != getattr(gt_obj, attr_name):
            valid = False
            differences[attr_name] = {
                "model": getattr(model_obj, attr_name),
                "ground_truth": getattr(gt_obj, attr_name),
            }
    return valid, differences


def state_checker(model_instances: dict, gt_instances: dict) -> dict:
    for cls_name, gt_inst in gt_instances.items():
        m_inst = model_instances.get(cls_name)
        if m_inst is None:
            return {
                "valid": False,
                "error_type": "multi_turn:missing_instance",
                "error_message": f"Missing model instance for {cls_name}",
            }
        valid, diffs = _compare_instances(m_inst, gt_inst)
        if not valid:
            return {
                "valid": False,
                "error_type": "multi_turn:instance_state_mismatch",
                "error_message": f"State mismatch on {cls_name}",
                "differences": diffs,
            }
    return {"valid": True}


def _is_subsequence_unordered(list1, list2) -> tuple[bool, list]:
    list2_copy = list(list2)
    missing: list = []
    for item in list1:
        try:
            list2_copy.remove(item)
        except ValueError:
            missing.append(item)
    return (len(missing) == 0), missing


def response_checker(model_results_so_far: list[str], gt_results_this_turn: list[str], turn_index: int) -> dict:
    ok, missing = _is_subsequence_unordered(gt_results_this_turn, model_results_so_far)
    if not ok:
        return {
            "valid": False,
            "error_type": "multi_turn:execution_response_mismatch",
            "error_message": f"Missing GT response on turn {turn_index}",
            "missing": missing,
        }
    return {"valid": True}
