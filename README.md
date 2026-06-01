# MELE

MELE is an LLM-driven evolutionary search framework. An LLM proposes Python
implementations of a `next_generation(...)` operator for multi-objective
optimization. Each candidate is scored by running a problem-specific
evaluator in a subprocess. Three problems are supported: MOP (continuous
benchmarks via pymoo), MOKP (multi-objective knapsack), and MOTSP
(multi-objective travelling salesman).

## Installation

    pip install -r requirements.txt

## Configuration

Set your LLM API key in `cfg/llm_client/openai.yaml`:

    api_key: "XXX"        # replace with your key
    base_url: https://api.openai.com/v1

Other providers have configs under `cfg/llm_client/`; selecting one may
require installing that provider's SDK.


## Layout

    main.py        entry point (Hydra)
    MELE.py        evolution driver
    cfg/           Hydra configs (problem/, llm_client/)
    experts/       seed operators per problem
    promoter/      prompt builders and output-format specs
    utils/         LLM clients and helpers
    evaluators/    per-problem evaluators (MOP, MOKP, motsp)
