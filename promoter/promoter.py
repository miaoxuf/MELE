from typing import List, Dict

def problem_prompt(problem):
    prompt = f'''I have an existing problem with the code as follows:{problem}.
Please analyze the problem.
Your analysis must be within 50 words.
'''
    return prompt
def error_prompt(str_error, code_str):
    prompt = f'''The code you generated {code_str} has the following error {str_error}.
Please make it correct and functional.
'''
    return prompt
def _join_parents_with_scores(parents_with_scores: List[Dict]) -> str:
    rows = []
    for i, p in enumerate(parents_with_scores or []):
        sc = p.get("score", float("inf"))
        xml = (p.get("code_xml") or "").strip()
        rows.append(f"[PARENT {i} | score={sc}]\n{xml}\n[/PARENT {i}]")
    return "\n\n".join(rows)


def init_prompt(context_hint: str, format_spec: str) -> str:
    return f"""
[INSTRUCTIONS]
Use ONLY the PROBLEM CONTEXT that appears ABOVE in this message:
- [Problem Analysis]: encoding, objectives, constraints, evaluation goal;
Do NOT assume any other problem; do NOT generalize beyond the given context.

[CONTEXT-HINT]
{context_hint}

[FORMAT SPEC]
{format_spec}

[TASK]
Write a COMPLETE implementation for THIS MULTI-OBJECTIVE Optimization problem that strictly follows the FORMAT SPEC:
- Return EXACTLY ONE XML block: <next_generation>...</next_generation>.
- Use ONLY numpy (import numpy as np). NO external libraries.
- ALL variables must be defined. If you need helper functions, define them INSIDE the function.
- Do NOT use undefined functions.
- No IO, no prints.
- Not violate constraints
- Use the provided rng for all randomness.
- Maintain or repair permutation feasibility if needed.

[OUTPUT]
<next_generation>
# ... your Python code here ...
</next_generation>
""".strip()


def crossover_prompt(context_hint: str, format_spec: str, parents_with_scores: List[Dict]) -> str:
    parents_blob = _join_parents_with_scores(parents_with_scores)
    return f"""
[INSTRUCTIONS]
Use ONLY the PROBLEM CONTEXT ABOVE (Problem Analysis + Problem Code/API). Do not generalize.

[CONTEXT-HINT]
{context_hint}

[FORMAT SPEC]
{format_spec}

[PARENTS WITH SCORES]
{parents_blob}

[TASK]
Fuse the strongest fragments from parents FOR THIS MULTI-OBJECTIVE PROBLEM and make SMALL, SAFE improvements:
- Output EXACTLY ONE XML block: <next_generation>...</next_generation>.
- FORBIDDEN: Do NOT generate heuristics(), heuristics_v2(), or other problem's functions
- Keep required function name/signature as specified in the FORMAT SPEC.
- ALL variables must be defined.         
- Do NOT use undefined functions. If you need helper functions, define them INSIDE the function.
- use rng for randomness; maintain/repair feasibility.
- Prefer fragments from better (lower-score) parents; avoid risky rewrites.

[OUTPUT]
<next_generation>
# ... your fused Python code here ...
</next_generation>
""".strip()


def repair_prompt(context_hint: str, error_msg: str, code_xml: str) -> str:
    return f"""
[INSTRUCTIONS]
Use ONLY the PROBLEM CONTEXT ABOVE (Problem Analysis + Problem Code/API). Fix the code for THIS problem.

[CONTEXT-HINT]
{context_hint}

[ERROR LOG]
{error_msg}

[PREVIOUS CODE]
{code_xml}

[TASK]
Apply the MINIMAL viable fix so the code compiles and runs while preserving the required function
name/signature and public API defined in the FORMAT SPEC.
- use rng for randomness; maintain/repair feasibility.
- No new imports, no IO, no prints.

[OUTPUT]
<next_generation>
# ... your fixed Python code here ...
</next_generation>
""".strip()


def e_learning_prompt(thoughts: str, errors: str, elite_code: str) -> str:
    return f"""The thinking process and score of each algorithm are as follows:{thoughts}.
The errors are as follows:{errors}.
You should avoid the errors and ensure that no new error.
The optimal algorithm is as follows:{elite_code}.
Please conduct metacognitive reflection on your own thinking process, scores and mistakes.
1.Analyze the important considerations for optimizing objective values.
2.The excellent components that should be retained in the optimal algorithm.
3.The components with better performance that need to be retained.
4.Try to explore better algorithms.
5.Your output content must be within 80 words.
"""


def code_pattern_learning_prompt(successful_codes: list, elite_code: str, elite_curve: str) -> str:
    if not successful_codes:
        code_examples = "No successful code history available."
    else:
        code_examples = "\n\n".join([
            f"Example {i+1} (Iter {code['iteration']}, ID {code['individual_id']}):\n{code['code'][:300]}..."
            for i, code in enumerate(successful_codes[:5])
        ])

    return f"""Based on these successful algorithm implementations from history:

{code_examples}

Current best algorithm:
{elite_code}
Performance: {elite_curve}

Please analyze the successful code patterns and suggest improvements:
1. Identify common algorithmic structures in successful implementations
2. Extract effective programming patterns and techniques
3. Learn from proven algorithmic approaches in the history
4. Apply successful patterns to enhance the current algorithm

Focus on code-level improvements based on historical success patterns.
Your analysis should be within 80 words and focus on actionable improvements."""


def metacognition_prompt(metacognition: str, code: str, init_code: str, init_eval: str, problem: str) -> str:
    return f"""The reflection results of metacognition are as follows:{metacognition}.
I have a existing algorithm with their codes as follows:{init_code}.
The optimization history it presents in the optimization problem is as follows:{init_eval}.
Please innovate to improve the algorithm.
1.You will notice that there are <next_generation> and </next_generation> XML tags in the following code. The code within these tags is the part that you need to optimize.
2.The code:{code}. Analyze the algorithm, optimize the algorithm.Record your thought process in the {{}} brackets. 
3.Your thought process must be within 50 words.
"""
