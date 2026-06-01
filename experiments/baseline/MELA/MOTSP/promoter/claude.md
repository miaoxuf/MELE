Promoter (LLM Prompts & Templates)

This directory provides the system prompts and code templates for the LLM, used to generate/repair the “next generation generator.”

Template: init_code_ops.txt

Require the model to output exactly one <next_generation>...</next_generation> code block.

Inside the block, only include the four functions:

def select_op(pop, costs, rng)
def crossover_op(p1, p2, rng)
def mutate_op(child, rng)
def next_generation(pop, dist_mats, rng)

System Role: system_role.py

Constrains the output format (only one XML code block, matching function signatures, no explanatory text, etc.).

Development Notes

The template and the evaluator must have identical function signatures ((pop, dist_mats, rng)).

If you want to guide the LLM to add monitoring/assertions, you may insert lightweight self-checks in the template (enabled during training/integration testing).