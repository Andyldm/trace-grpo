# Third-party notices

## rLLM

TRACE builds on rLLM. The training engine, agents, environments, trainers, and examples include code from the rLLM authors under Apache License 2.0. Files changed from the local upstream revision carry a modification notice. The original in-file credits, including those to Agentica and ByteDance, are retained. [rLLM source revision](https://github.com/rllm-org/rllm/tree/f47d3b3341441e34b41bbb27e1878062f5c76d69) · [Apache License 2.0](LICENSE)

## Berkeley Function Calling Leaderboard (BFCL)

The Gorilla / BFCL contributors at UC Berkeley provide the simulated API implementations and multi-turn evaluation logic used in `rllm/environments/bfcl/`. TRACE adapts the imports for rLLM and keeps simulator instances separate for each executor. The BFCL package declares Apache License 2.0. [Upstream evaluator](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval) · [Package license declaration](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/pyproject.toml)

The eight JSON files in `rllm/environments/bfcl/multi_turn_func_doc/` contain BFCL's function descriptions for the file system, math, messaging, posting, ticketing, trading, travel, and vehicle APIs. The upstream data README identifies its license as Apache 2.0. The BFCL training example reads task records from the user's local dataset. [BFCL data and license declaration](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/README.md) · [BFCL paper, Patil et al. (2025)](https://proceedings.mlr.press/v267/patil25a.html)

## Other components included through rLLM

| Component in this release | Upstream credit | License and notices |
| --- | --- | --- |
| FrozenLake environment and prompts | [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) and [RAGEN](https://github.com/RAGEN-AI/RAGEN) | [Gymnasium MIT](licenses/Gymnasium-MIT.txt) and [RAGEN MIT](licenses/RAGEN-MIT.txt) |
| MiniWoB agent | [BrowserGym demo agent](https://github.com/ServiceNow/BrowserGym), Copyright 2024 ServiceNow | [Apache 2.0](LICENSE) and [BrowserGym notice](licenses/BrowserGym.txt) |
| Training and experiment tracking | [verl](https://github.com/verl-project/verl), ByteDance Ltd. and/or its affiliates | [Apache 2.0](LICENSE), with original notices in the source files |
| Tinker data processing and scheduling helpers | [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook), Copyright 2025 Thinking Machines Lab | [Apache 2.0](LICENSE) |
| Code evaluation and prompt utilities | [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) and [APPS](https://github.com/hendrycks/apps) | [LiveCodeBench MIT](licenses/LiveCodeBench-MIT.txt) and [APPS MIT](licenses/APPS-MIT.txt) |
| TACO evaluator | [SkyThought](https://github.com/NovaSky-AI/SkyThought), Copyright 2025 NovaSky Team, and APPS | [Apache 2.0](LICENSE) and [APPS MIT](licenses/APPS-MIT.txt) |
| Firejail execution helper | [code-r1](https://github.com/ganler/code-r1) | [Apache 2.0](LICENSE), [code-r1 attribution](licenses/code-r1.txt), and [upstream notice](licenses/code-r1-NOTICE.txt) |
| Python runtime module helper in `pyext2.py` | [PyExt](https://github.com/refi64/pyext), Ryan Gonzalez | [PyExt MIT](licenses/PyExt-MIT.txt) |
