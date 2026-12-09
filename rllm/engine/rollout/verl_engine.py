# Modified by the TRACE authors from the rLLM version.
import asyncio
import logging
import os
import uuid

from omegaconf import OmegaConf
from verl.experimental.agent_loop.agent_loop import AgentLoopManager, AsyncLLMServerManager
from verl.workers.rollout.replica import TokenOutput

from rllm.engine.rollout.rollout_engine import ModelOutput, RolloutEngine
from rllm.parser import ChatTemplateParser
from rllm.workflows import TerminationEvent, TerminationReason

logger = logging.getLogger(__name__)


class VerlEngine(RolloutEngine):
    def __init__(self, config, rollout_manager, tokenizer, processor=None, **kwargs):
        self.config = config

        if config.actor_rollout_ref.rollout.name not in ["vllm", "sglang"]:
            raise ValueError(f"VerlEngine only supports vllm or sglang rollout, but got {config.actor_rollout_ref.rollout.name}")

        self.rollout_manager: AgentLoopManager = rollout_manager
        self.server_manager = AsyncLLMServerManager(config, server_handles=rollout_manager.server_handles)
        self.tokenizer = tokenizer
        self.processor = processor
        self.chat_parser = ChatTemplateParser.get_parser(tokenizer, processor=processor, disable_thinking=config.get("rllm", {}).get("disable_thinking", False))

        self.max_prompt_length = config.data.max_prompt_length
        self.max_response_length = config.data.max_response_length
        self.accumulate_reasoning = config.get("rllm", {}).get("accumulate_reasoning", False)

        rcfg = config.actor_rollout_ref.rollout
        # verl vLLMHttpServer overwrites RolloutConfig.max_model_len to
        # prompt_length + response_length (see verl/.../vllm_async_server.py:155),
        # then computes max_tokens = that value - len(prompt_ids). Hydra's
        # actor_rollout_ref.rollout.max_model_len is often set *larger* for the FSDP
        # side; if we use it here we under-truncate prompts and the server throws
        # ValueError: max_tokens ... got -N.
        _data_seq_budget = int(self.max_prompt_length) + int(self.max_response_length)
        _headroom = max(0, int(os.environ.get("RLLM_VLLM_SEQ_BUDGET_HEADROOM", "0")))
        _seq_budget = _data_seq_budget + _headroom
        _mml = rcfg.get("max_model_len") if hasattr(rcfg, "get") else getattr(rcfg, "max_model_len", None)
        _rollout_mml = int(_mml) if _mml is not None else _seq_budget
        self._vllm_max_model_len = max(1, min(_rollout_mml, _seq_budget))
        if _rollout_mml != self._vllm_max_model_len or _headroom:
            logger.info(
                "VerlEngine: effective max_model_len=%d = min(rollout.max_model_len=%d, max_prompt+max_response+headroom=%d); "
                "data_sum=%d headroom=%d (RLLM_VLLM_SEQ_BUDGET_HEADROOM).",
                self._vllm_max_model_len,
                _rollout_mml,
                _seq_budget,
                _data_seq_budget,
                _headroom,
            )

        # verl vllm_async_server: `logprobs = 0 if pop(logprobs) else None` —— 当 rLLM 传 logprobs=1 时会给 vLLM 设
        # logprobs=0，而 vLLM 里 logprobs=0 仍会走 per-token logprob 张量，触发 V1 _bookkeeping_sync/tolist 的 CUDA assert。
        # 正确关断：不要带 logprobs 键，verl 会设为 None。PPO 用 compute_log_prob 重算即可。
        self._vllm_rollout_logprobs = int(OmegaConf.select(config, "rllm.vllm_rollout_logprobs", default=-1))

        self.train_sampling_params = dict(
            temperature=0.0 if config.actor_rollout_ref.rollout.do_sample is False else config.actor_rollout_ref.rollout.temperature,
            top_k=config.actor_rollout_ref.rollout.top_k,
            top_p=config.actor_rollout_ref.rollout.top_p,
        )
        self.val_sampling_params = dict(
            temperature=0.0 if config.actor_rollout_ref.rollout.val_kwargs.do_sample is False else config.actor_rollout_ref.rollout.val_kwargs.temperature,
            top_k=config.actor_rollout_ref.rollout.val_kwargs.top_k,
            top_p=config.actor_rollout_ref.rollout.val_kwargs.top_p,
        )
        if self._vllm_rollout_logprobs > 0:
            self.train_sampling_params["logprobs"] = self._vllm_rollout_logprobs
            self.val_sampling_params["logprobs"] = self._vllm_rollout_logprobs
            # verl 会把它转成 0 传给 vLLM；仅当你明确需要 rollout logprob 时再用

        print(f"train_sampling_params: {self.train_sampling_params}")
        print(f"val_sampling_params: {self.val_sampling_params}")
        print(
            f"rllm.vllm_rollout_logprobs: {self._vllm_rollout_logprobs} "
            f"(default -1: omit 'logprobs' so vLLM uses None; set >0 to request top-k logprobs, may retrigger V1 assert)"
        )

        self.validate = False  # flag enabled/disabled by AgentWorkflowEngine.execute_tasks_verl

    async def get_model_response(self, messages: list[dict], **kwargs) -> ModelOutput:
        application_id = kwargs.pop("application_id", str(uuid.uuid4()))
        validate = self.validate or kwargs.pop("validate", False)
        enforce_max_prompt_length = kwargs.pop("enforce_max_prompt_length", True)

        # these go to the parser
        tools = kwargs.pop("tools", [])
        accumulate_reasoning = kwargs.pop("accumulate_reasoning", self.accumulate_reasoning)

        sampling_params = self.val_sampling_params.copy() if self.validate or validate else self.train_sampling_params.copy()
        sampling_params.update(kwargs)
        # 上层可能传入 logprobs=1，会经 verl 变成 vLLM logprobs=0 并再次触发 V1 bookkeeping assert；未显式要求时去掉
        if self._vllm_rollout_logprobs <= 0:
            sampling_params.pop("logprobs", None)

        max_tokens = sampling_params.pop("max_tokens", sampling_params.pop("max_new_tokens", self.max_response_length))

        prompt = self.chat_parser.parse(messages, add_generation_prompt=True, is_first_msg=True, tools=tools, accumulate_reasoning=accumulate_reasoning)
        request_prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)  # list[int]

        if any(msg.get("images", None) is not None and msg["role"] == "user" for msg in messages) and self.processor is not None:
            image_data = self.chat_parser.process_image_data(messages)  # list[PIL.Image.Image]
            model_inputs = self.processor(text=[prompt], images=image_data)
            prompt_ids = model_inputs.pop("input_ids")[0]  # list[int]
            model_inputs.pop("attention_mask")
            multi_modal_inputs = dict(model_inputs)
        else:
            image_data = None
            multi_modal_inputs = None
            prompt_ids = request_prompt_ids

        if enforce_max_prompt_length and len(prompt_ids) > self.max_prompt_length:
            raise TerminationEvent(TerminationReason.MAX_PROMPT_LENGTH_EXCEEDED)

        # verl vLLM server uses max_tokens = max_model_len - len(prompt_ids) and ignores
        # client max_tokens. Truncate the text token sequence so the server never gets negative.
        # The engine's usable max seq len can be slightly below Hydra `max_model_len` (KV budget);
        # without slack, len(prompt) can still exceed effective max and yield negative max_tokens (-83, etc.).
        if image_data is None:
            slack = int(os.environ.get("RLLM_VLLM_MAX_MODEL_LEN_SLACK", "1024"))
            max_prompt_tokens = max(1, int(self._vllm_max_model_len) - 1 - slack)
            if len(request_prompt_ids) > max_prompt_tokens:
                n_drop = len(request_prompt_ids) - max_prompt_tokens
                logger.warning(
                    "Prompt length %d exceeds vLLM budget (keep last %d tokens, max_model_len=%d slack=%d; dropped %d from the start).",
                    len(request_prompt_ids),
                    max_prompt_tokens,
                    int(self._vllm_max_model_len),
                    slack,
                    n_drop,
                )
                request_prompt_ids = request_prompt_ids[-max_prompt_tokens:]
                prompt_ids = request_prompt_ids

        # Clamp max_tokens to at least 1 — vLLM raises ValueError on max_tokens <= 0.
        # Also cap it so prompt + max_tokens never exceeds the model's KV budget.
        effective_budget = int(self._vllm_max_model_len) - len(request_prompt_ids)
        max_tokens = max(1, min(max_tokens, effective_budget))

        # vllm_async_server always computes its own max_tokens = max_model_len - len(prompt_ids).
        # We must ensure len(request_prompt_ids) < max_model_len so the server never gets negative.
        # The truncation above already handles this, but as a final safeguard, hard-cap the prompt.
        server_budget = int(self._vllm_max_model_len) - 1
        if len(request_prompt_ids) > server_budget:
            request_prompt_ids = request_prompt_ids[-server_budget:]
            prompt_ids = request_prompt_ids

        prompt_length = len(prompt_ids)

        token_output: TokenOutput = await self.server_manager.generate(request_id=application_id, prompt_ids=request_prompt_ids, image_data=image_data, sampling_params=sampling_params)  # type: ignore
        completion_ids: list[int] = token_output.token_ids
        _lp = token_output.log_probs
        logprobs: list[float] = list(_lp) if _lp is not None else []

        finish_reason = "stop"
        if len(completion_ids) >= max_tokens:
            finish_reason = "length"
            completion_ids = completion_ids[:max_tokens]
            logprobs = logprobs[:max_tokens]

        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        # TODO: implement parse_completion for the standard parser
        parsed_output = self.chat_parser.parse_completion(completion_ids)

        return ModelOutput(
            text=completion_text,
            content=parsed_output["content"],
            reasoning=parsed_output["reasoning"],
            tool_calls=parsed_output["tool_calls"],
            prompt_ids=prompt_ids,
            completion_ids=completion_ids,
            multi_modal_inputs=multi_modal_inputs,
            logprobs=logprobs,
            prompt_length=prompt_length,
            completion_length=len(completion_ids),
            finish_reason=finish_reason,
        )

    async def wake_up(self):
        """Wake up all rollout replica instances asynchronously."""
        await asyncio.gather(*[replica.wake_up() for replica in self.rollout_manager.rollout_replicas])

    async def sleep(self):
        """Sleep all rollout replica instances asynchronously."""
        await asyncio.gather(*[replica.sleep() for replica in self.rollout_manager.rollout_replicas])
