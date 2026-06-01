# Problem type signature configuration - supports multiple optimization problems
PROBLEM_SIGNATURES = {
    "MOTSP": {
        "signature": "def next_generation(pop, dist_mats, rng)",
        "params": "pop, dist_mats, rng",
        "description": "MULTI-OBJECTIVE TSP (MOTSP)",
        "imports": "from motsp import evaluate_population, nondominated_mask, pareto_ranks",
        "param_desc": "pop is a list of feasible permutations, dist_mats has shape (K,N,N)"
    },
    "MOKP": {
        "signature": "def next_generation(pops, W, C, V, POP_SIZE, N_P)",
        "params": "pops, W, C, V, POP_SIZE, N_P",
        "description": "MULTI-OBJECTIVE KNAPSACK PROBLEM (MOKP)",
        "imports": "import numpy as np",
        "param_desc": "pops contains individuals (P,N) binary array, W is weights, V is (K,N) values, C is capacity"
    },
    "MOP": {
        "signature": "def next_generation(pops, search_trajectory, xlb, xub, POP_SIZE, N_P, current_gen, max_gen)",
        "params": "pops, search_trajectory, xlb, xub, POP_SIZE, N_P, current_gen, max_gen",
        "description": "MULTI-OBJECTIVE CONTINUOUS OPTIMIZATION (MOP)",
        "imports": "import numpy as np",
        "param_desc": "pops contains individuals (P,N) continuous array, xlb/xub are bounds, search_trajectory has history"
    },
    "PPDM": {
        "signature": "def next_generation(pop, network, rng)",
        "params": "pop, network, rng",
        "description": "PRODUCTION PLANNING & DECISION MAKING (PPDM)",
        "imports": "from ppdm import PPDMEvaluator, DecisionVariables, evaluate_population",
        "param_desc": "pop is list of binary decision vectors, network is ProductionNetwork instance with nodes and topology"
    }
}

def problem_role():
    prompt = f'''Act as a NP-hard multi-objective optimization problem analyst. 
Please analyze the characteristics and solutions of the NP-hard multi-objective problem.
'''
    return prompt

def system_role():
    prompt = '''Act as an expert evolutionary computing optimizer.  
Please analyze and improve the provided algorithm implementation.
Generate clean, optimized Python code that follows best practices.
Return your implementation in <next_generation>...</next_generation> XML tags.
Focus on algorithmic improvements while maintaining functionality.
Keep time complexity not exceed O(n log n) and ensure all solutions remain valid.
'''
    return prompt

def error_role():
    prompt = '''You are an elite Code Debugger.
Please analyze and fix the provided Python code errors.
Generate corrected code that resolves the issues while maintaining the original functionality.
Return your fixed implementation in <next_generation>...</next_generation> XML tags.
Focus on minimal changes that fix the specific errors reported.
'''
    return prompt

def e_learning_role():
    prompt = f'''You are another version of yourself, a process of thinking and a set of errors through which you come to understand yourself.
Please analyze the thought process records, errors and the optimal algorithm. 
'''
    return prompt

def meta_learning_role():
    return (
        "You are a metacognitive reflector for THIS problem. Read past thoughts, errors and the current elite's gist, "
        "then distill concise, actionable guidance to improve the NEXT operator generation. "
        "Take into account the generalization ability of the operators. "
        "Return ONLY short English text (<=80 words) with exactly three rules: "
    )


def crossover_role():
    return ("You are an expert in evolutionary operators. "
            "Combine multiple parent codes into a novel 'next_generation' function. "
            "Keep the exact input/output signature. Return ONLY XML <next_generation>...</next_generation>.")

def s ():
    return ("You are an elite Code Debugger. Fix the code strictly by error logs. "
            "Keep the function name/signature unchanged. Return ONLY XML <next_generation>...</next_generation>.")


def op_system_role(problem_type="MOTSP"):
    config = PROBLEM_SIGNATURES.get(problem_type, PROBLEM_SIGNATURES["MOTSP"])
    
    return (
        f"You are a rigorous algorithm engineer. Generate a COMPLETE Python implementation "
        f"for evolutionary operators ONLY for {config['description']}. "
        f"STRICT RULES:\n"
        f"- Return ONLY one XML block: <next_generation>...</next_generation>.\n"
        f"- Inside it, define ONLY one main function with EXACT signature (no additional parameters):\n"
        f"  {config['signature']}  # EXACTLY {len(config['params'].split(', '))} parameters, no defaults\n"
        f"- MANDATORY FRAMEWORK USAGE: At the beginning of next_generation, ALWAYS include:\n"
        f"  {config['imports']}\n"
        f"- NUMPY API: Use modern numpy random API:\n"
        f"  ✓ rng.integers() for random integers\n"
        f"  ✓ rng.choice() for random selection\n"
        f"  ✗ DO NOT use rng.randint() (deprecated)\n"
        f"- You may define helper functions inside next_generation for selection/crossover/mutation.\n"
        f"- Parameter details: {config['param_desc']}\n"
        f"- next_generation MUST return the same type and shape as input population.\n"
        f"- Keep time complexity not exceed O(n log n) and ensure all solutions remain valid."
    )

def op_crossover_role(problem_type="MOTSP"):
    config = PROBLEM_SIGNATURES.get(problem_type, PROBLEM_SIGNATURES["MOTSP"])
    
    return (
        f"You are a code synthesizer that FUSES multiple parent operator codes into a better one "
        f"for {config['description']} ONLY. "
        f"ALL variables must be defined. If you need helper functions, define them INSIDE the function. "
        f"Produce a COMPLETE Python implementation following the given FORMAT SPEC. "
        f"STRICT RULES: same as system role; return only "
        f"one <next_generation>...</next_generation> block with EXACTLY one function: "
        f"{config['signature']}  # EXACTLY {len(config['params'].split(', '))} parameters, no defaults. "
        f"MANDATORY: Use framework functions ({config['imports']}). "
        f"MANDATORY: Use modern numpy API (rng.integers, not rng.randint). "
        f"Prefer inheriting proven snippets from strong parents; make small safe improvements. "
        f"Keep time complexity not exceed O(n log n)."
    )

def op_repair_role(problem_type="MOTSP"):
    config = PROBLEM_SIGNATURES.get(problem_type, PROBLEM_SIGNATURES["MOTSP"])
    
    return (
        f"You are a code fixer for {config['description']} ONLY. Given an error log and the previous code, "
        f"produce a MINIMAL change that compiles and runs. STRICT RULES: keep function names/signatures; "
        f"do not change the public API; return ONLY one <next_generation>...</next_generation> block "
        f"with EXACTLY one function: {config['signature']}  # EXACTLY {len(config['params'].split(', '))} parameters, no defaults. "
        f"MANDATORY: Use framework functions ({config['imports']}). "
        f"CRITICAL: If error involves numpy random, use rng.integers() instead of rng.randint()! "
        f"ALL variables must be defined. If you need helper functions, define them INSIDE the function. "
        f"Keep time complexity not exceed O(n log n)."
    )
