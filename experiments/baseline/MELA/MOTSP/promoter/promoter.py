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
    """
    Utility: pretty-join parents and their scores for crossover prompts.
    Each item should look like:
        {"score": float, "code_xml": "<next_generation>...</next_generation>"}
    """
    rows = []
    for i, p in enumerate(parents_with_scores or []):
        sc = p.get("score", float("inf"))
        xml = (p.get("code_xml") or "").strip()
        rows.append(f"[PARENT {i} | score={sc}]\n{xml}\n[/PARENT {i}]")
    return "\n\n".join(rows)


def init_prompt(context_hint: str, format_spec: str) -> str:
    """
    Initialize (or 'from-scratch' diversify) operator code for THIS problem.
    The PROBLEM CONTEXT (Problem Analysis + Problem Code/API) is expected to be
    placed ABOVE this message by the caller. Keep the template micro and strict.
    """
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
- Design an innovative optimization approach for THIS MULTI-OBJECTIVE problem:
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
    """
    Fuse multiple parent operator codes into a stronger child (small, safe changes).
    Parents come with scores (lower is better). Keep the signature strict.
    """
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
    """
    Minimal-fix repair: take the previous code and error log, produce the smallest viable change
    that compiles and runs under the same constraints. Keep names/signatures intact.
    """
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


def e_learning_prompt(thoughts: str, errors: str, elite_code: str, curves) -> str:
    """
    Standard MELA e_learning reflection prompt.
    """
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


def metacognition_prompt(metacognition: str, code: str, init_code: str, init_eval: str, problem: str) -> str:
    """
    Optimized MELA metacognition prompt with clear focus on elite code improvement.
    """
    return f"""Based on the metacognitive reflection: {metacognition}

CURRENT BEST ALGORITHM (to be improved):
{code}

INTERFACE SPECIFICATION:
{init_code}

HISTORICAL PERFORMANCE:
{init_eval}

TASK: Please analyze the algorithm, optimize the algorithm.
- Develop the better algorithm based on the metacognitive insights above.
- Use the interface specification only for format guidance
- Record your optimization thought process in {{}} brackets (max 50 words)

Return the improved algorithm in <next_generation>...</next_generation> XML tags.
"""
