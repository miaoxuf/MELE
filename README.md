# MELE

MELE is an LLM-driven evolutionary search framework. An LLM proposes Python
implementations of a `next_generation(...)` operator for multi-objective
optimization; each candidate is scored by running a problem-specific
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

## Running

    python main.py                 # default problem=MOP, llm_client=openai
    python main.py problem=mokp
    python main.py problem=motsp

Override loop parameters from the command line:

    python main.py problem=motsp pop_size=10 max_fe=400 repeat=5

Running `main.py` resets the workspace: it clears `evolve/`,
`generation_best/`, `outputs/` and truncates `thoughtbase/`.

## Evaluating a single candidate

Each evaluator can score one candidate file directly. Point `GPT_PATH` at any
Python file that defines `next_generation(...)` (the seeds in `experts/` are
valid examples once the `<next_generation>` wrapper tags are removed) and
`MELA_DATASET` at the matching dataset:

    set GPT_PATH=path\to\candidate.py
    set MELA_DATASET=evaluators\motsp\dataset\motsp_train.pkl
    python evaluators\motsp\main.py . test

The evaluator prints the aggregated metric on the last line of stdout.

## Layout

    main.py        entry point (Hydra)
    MELE.py        evolution driver
    cfg/           Hydra configs (problem/, llm_client/)
    experts/       seed operators per problem
    promoter/      prompt builders and output-format specs
    utils/         LLM clients and helpers
    evaluators/    per-problem evaluators (MOP, MOKP, motsp)
