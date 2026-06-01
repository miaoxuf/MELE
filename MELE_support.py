import os
import logging
import re

def load_thought_history(root_dir: str) -> str:
    try:
        thought_file = os.path.join(root_dir, 'thoughtbase', 'thought_history.txt')
        if os.path.exists(thought_file):
            with open(thought_file, 'r', encoding='utf-8', errors='replace') as f:
                return f.read()
    except Exception as e:
        logging.warning(f"Failed to load thought history: {e}")
    return "No thought history available."

def load_error_history(root_dir: str) -> str:
    try:
        error_file = os.path.join(root_dir, 'thoughtbase', 'error_history.txt')
        if os.path.exists(error_file):
            with open(error_file, 'r', encoding='utf-8', errors='replace') as f:
                return f.read()
    except Exception as e:
        logging.warning(f"Failed to load error history: {e}")
    return "No error history available."

def save_e_learning_record(root_dir: str, iteration: int, reflection: str):
    try:
        record_file = os.path.join(root_dir, 'thoughtbase', 'e_learning_record.txt')
        with open(record_file, 'a', encoding='utf-8', errors='replace') as f:
            f.write(f'\n[Gen {iteration}] {reflection}\n')
    except Exception as e:
        logging.warning(f"Failed to save e-learning record: {e}")

def get_init_code(root_dir: str, problem_type: str = "mokp") -> str:
    try:
        init_file = os.path.join(root_dir, 'promoter', f'init_code_{problem_type.lower()}.txt')
        if os.path.exists(init_file):
            with open(init_file, 'r', encoding='utf-8', errors='replace') as f:
                return f.read()
        else:
            logging.warning(f"Init code file not found: {init_file}")
    except Exception as e:
        logging.warning(f"Failed to load init code: {e}")
    return "# No initial code available"

def get_init_eval() -> str:
    return "Initial evaluation results not available for this session."

def get_problem_analysis(root_dir: str) -> str:
    try:
        analysis_file = os.path.join(root_dir, 'thoughtbase', 'problem_analyze.txt')
        if os.path.exists(analysis_file):
            with open(analysis_file, 'r', encoding='utf-8', errors='replace') as f:
                return f.read()
    except Exception as e:
        logging.warning(f"Failed to load problem analysis: {e}")
    return "Multi-objective Traveling Salesman Problem optimization."

def extract_thought_from_response(response: str) -> str:
    try:
        thoughts = re.findall(r'\{([^}]+)\}', response)
        if thoughts:
            return " ".join(thoughts)
    except Exception as e:
        logging.warning(f"Failed to extract thought: {e}")
    return "No thought process recorded."
