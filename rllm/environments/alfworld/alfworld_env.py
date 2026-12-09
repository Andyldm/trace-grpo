"""
ALFWorld environment wrapper for rLLM.

Wraps the ALFWorld TextWorld environment into the rLLM BaseEnv interface for use
with AgentExecutionEngine + TRACE (privileged-info-injection) GRPO training.

The environment runs interactive text-based household tasks where the agent must
issue text commands (e.g., "go to countertop 1", "take apple 1 from countertop 1")
to accomplish goals like "put a clean apple in the fridge".

Reward:
  - binary: 1.0 on task completion, 0.0 otherwise
  - shaped: normalized game score (score / max_score)

If the agent exceeds max_steps without completing the task, reward is 0.0.

Note: This implementation uses the TextWorld API directly (not the ALFWorld high-level
agents API) which requires a YAML config file. The TextWorld PDDL backend requires
libstdc++ >= GLIBCXX_3.4.29. Set LD_PRELOAD to a newer libstdc++ if needed:
  export LD_PRELOAD=/path/to/libstdc++.so.6.0.29
"""

from __future__ import annotations

import importlib
import json
import logging
import os
from typing import Any

from rllm.environments.base.base_env import BaseEnv

logger = logging.getLogger(__name__)

_textworld_available: bool | None = None


def _ensure_textworld():
    """Raise a clear error if textworld is not importable."""
    global _textworld_available
    if _textworld_available is None:
        try:
            importlib.import_module("textworld")
            _textworld_available = True
        except ImportError as exc:
            _textworld_available = False
            raise ImportError(
                f"textworld package not found (original error: {exc}). Install it: pip install alfworld"
            ) from exc
    elif not _textworld_available:
        raise ImportError("textworld package is not available.")


class ALFWorldEnv(BaseEnv):
    """
    ALFWorld TextWorld environment for rLLM reinforcement learning.

    Interface contract (matches FrozenLakeEnv / BFCLEnv / Tau2Env style):
      - reset()       -> (observation: str, info: dict)
      - step(action)  -> (observation: str, reward: float, done: bool, info: dict)
      - from_dict(info)

    Action format: plain text commands (e.g., "go to shelf 1", "take book 1")
    Observation format: text description of current environment state + admissible commands

    Performance note: The underlying ALFWorld/TextWorld environment is created
    lazily on first reset() and reused across subsequent episodes (only
    game_files is updated before each env.reset() call). This avoids the
    expensive per-episode Lua process startup.
    """

    TASK_COMPLETE_INDICATORS = ["you win", "task completed", "congratulations"]

    def __init__(
        self,
        task: dict | None = None,
        max_steps: int = 30,
        reward_mode: str = "binary",
        **kwargs,
    ):
        """
        Args:
            task: Dict with keys "game_file" (path to .tw-pddl file) and optionally
                  "task_type", "task_id", "split".
            max_steps: Maximum steps before forced episode end (reward=0).
            reward_mode: "binary" (1.0 on success, else 0.0) or
                         "shaped" (cumulative game score).
        """
        self.task_dict: dict | None = task
        self.max_steps: int = max_steps
        if reward_mode not in ("binary", "shaped"):
            raise ValueError(f"reward_mode must be 'binary' or 'shaped', got {reward_mode!r}")
        self.reward_mode = reward_mode

        # TextWorld env instance – created once and reused across episodes for the same game
        self._tw_env = None
        self._current_game_file: str = ""

        # Per-episode state
        self._game_file: str = ""
        self._current_step: int = 0
        self._done: bool = False
        self._current_score: float = 0.0
        self._admissible_commands: list[str] = []

    # ------------------------------------------------------------------
    # BaseEnv interface
    # ------------------------------------------------------------------

    def reset(self) -> tuple[str, dict]:
        """
        Reset the environment for the task specified in task_dict.

        Returns:
            obs: Initial text observation (task goal + room description)
            info: dict with "admissible_commands", "task_type", "game_file"
        """
        _ensure_textworld()

        task_dict = self.task_dict
        if task_dict is None:
            raise ValueError("task_dict must be set before calling reset()")

        self._game_file = task_dict["game_file"]
        self._current_step = 0
        self._done = False
        self._current_score = 0.0
        self._admissible_commands = []

        obs_text, admissible = self._reset_tw_env(self._game_file)
        self._admissible_commands = admissible

        task_description = task_dict.get("task_description") or self._get_task_description(self._game_file)

        info = {
            "admissible_commands": admissible,
            "task_type": task_dict.get("task_type", ""),
            "task_description": task_description,
            "game_file": self._game_file,
        }
        return obs_text, info

    def step(self, action: str) -> tuple[str, float, bool, dict]:
        """
        Execute one step with the given text action.

        Args:
            action: Text command (e.g., "go to fridge 1")

        Returns:
            (observation, reward, done, info)
        """
        if self._done:
            return "", 0.0, True, {"error": "episode already done"}

        self._current_step += 1
        action = action.strip() or "look"

        obs_text, score, done = self._step_tw_env(action)
        self._current_score = score

        task_complete = done or self._check_task_complete(obs_text)
        force_done = self._current_step >= self.max_steps

        if task_complete:
            self._done = True
            reward = 1.0 if self.reward_mode == "binary" else float(score)
            return obs_text, reward, True, {
                "admissible_commands": [],
                "stop": "task_complete",
            }

        if force_done:
            self._done = True
            return obs_text, 0.0, True, {
                "admissible_commands": [],
                "stop": "max_steps",
            }

        return obs_text, 0.0, False, {
            "admissible_commands": self._admissible_commands,
        }

    def close(self):
        if self._tw_env is not None:
            try:
                self._tw_env.close()
            except Exception:
                pass
            self._tw_env = None

    @staticmethod
    def from_dict(info: dict) -> "ALFWorldEnv":
        merged = dict(info)
        rm = merged.pop("alfworld_reward_mode", merged.pop("reward_mode", "binary"))
        ms = merged.pop("max_steps", 30)
        return ALFWorldEnv(task=merged, max_steps=int(ms), reward_mode=str(rm))

    @staticmethod
    def is_multithread_safe() -> bool:
        # Each ALFWorldEnv instance owns its own _tw_env (independent TextWorld game
        # process), so multiple instances can run concurrently in separate threads.
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_task_description(self, game_file: str) -> str:
        """
        Read task description from traj_data.json alongside the game.tw-pddl file.
        Falls back to the task type derived from the directory name.
        """
        traj_file = os.path.join(os.path.dirname(game_file), "traj_data.json")
        try:
            with open(traj_file) as f:
                traj = json.load(f)
            anns = traj.get("turk_annotations", {}).get("anns", [])
            for ann in anns:
                task_desc = ann.get("task_desc", "").strip()
                if task_desc:
                    return task_desc
            return traj.get("task_type", "complete the household task").replace("_", " ")
        except Exception:
            task_type = os.path.basename(os.path.dirname(os.path.dirname(game_file)))
            return task_type.replace("_", " ").split("-")[0]

    def _reset_tw_env(self, game_file: str) -> tuple[str, list[str]]:
        """
        Reset the TextWorld game environment using the TextWorld API directly.

        Creates the underlying TextWorld env lazily on first call, then reuses
        it for all subsequent episodes (only swaps the game file before reset).
        """
        import textworld  # type: ignore[import]

        request_infos = textworld.EnvInfos(
            admissible_commands=True,
            description=True,
            inventory=True,
            won=True,
            lost=True,
        )

        if self._tw_env is None or self._current_game_file != game_file:
            # Close old env if switching game files
            if self._tw_env is not None and self._current_game_file != game_file:
                try:
                    self._tw_env.close()
                except Exception:
                    pass
                self._tw_env = None

            self._tw_env = textworld.start(game_file, request_infos=request_infos)
            self._current_game_file = game_file

        game_state = self._tw_env.reset()

        obs_text = game_state.feedback or game_state.description or ""
        admissible: list[str] = list(game_state.admissible_commands or [])

        return obs_text, admissible

    def _step_tw_env(self, action: str) -> tuple[str, float, bool]:
        """Step the TextWorld env with a single text action."""
        game_state, reward, done = self._tw_env.step(action)

        obs_text = game_state.feedback or game_state.description or ""

        # Detect task completion via the 'won' flag
        task_won = bool(getattr(game_state, "won", False))
        done = done or task_won

        # Update cached admissible commands
        self._admissible_commands = list(game_state.admissible_commands or [])

        return obs_text, float(reward), done

    def _check_task_complete(self, obs: str) -> bool:
        obs_lower = obs.lower()
        return any(ind in obs_lower for ind in self.TASK_COMPLETE_INDICATORS)
