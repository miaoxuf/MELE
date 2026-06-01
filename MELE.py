from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os.path
import subprocess
import numpy as np
import multiprocessing as mp
import platform
import time
from omegaconf import DictConfig
from utils.utils import *
from utils.llm_client.base import BaseClient
from promoter.system_role import op_system_role, op_crossover_role, op_repair_role
from promoter.promoter import *
from promoter.system_role import *
import sys, os, subprocess
import pickle
from pathlib import Path
from utils.visualization import create_convergence_visualization
from utils.role_history_manager import (
    create_role_manager,
    record_problem_analysis,
    record_generation_result,
    record_error_repair,
    record_learning_experience,
    get_context_for_llm_role,
    LLMRole
)


class MELE:
    def __init__(self, cfg: DictConfig, root_dir: str, llm: BaseClient):
        self.cfg = cfg
        self.root_dir = root_dir
        self.iteration = 0
        self.function_evals = 0
        self.elitist = None
        self.llm = llm

        self.explore_ratio = getattr(self.cfg, 'explore_ratio', 0.7)

        self.best_obj_overall = None
        self.best_code_overall = None
        self.best_code_path_overall = None
        self.global_best_individual = None

        self.mela_logger = logging.getLogger("MELA")
        self.llmmop_logger = logging.getLogger("LLMMOP") 
        self.eval_logger = logging.getLogger("EVAL")
        self.init_logger = logging.getLogger("INIT")
        self.config_logger = logging.getLogger("CONFIG")
        self.error_logger = logging.getLogger("ERROR")

        self.problem = self.cfg.problem.problem_name
        self.func_name = self.cfg.problem.func_name
        self.obj_type = self.cfg.problem.obj_type
        self.problem_type = self.cfg.problem.problem_type
        self.metric_type = getattr(self.cfg.problem, 'metric', '1-HV')

        self.config_logger.info(f"Problem: {self.problem}")
        self.config_logger.info(f"Metric type: {self.metric_type}")

        self.promoter_dir = f"{self.root_dir}/promoter"
        self.problem_role = problem_role()
        self.system_role = system_role()
        self.error_role = error_role()
        self.meta_learning_role = meta_learning_role()

        problem_name = self.cfg.problem.problem_name.upper()
        self.op_system_role = op_system_role(problem_name)
        self.op_crossover_role = op_crossover_role(problem_name)
        self.op_repair_role = op_repair_role(problem_name)

        self.thoughtbase_dir = os.path.join(self.root_dir, "thoughtbase")
        os.makedirs(self.thoughtbase_dir, exist_ok=True)

        self.path_thought_history = os.path.join(self.thoughtbase_dir, "thought_history.txt")

        if "MELE_N_JOBS" not in os.environ:
            cpu = os.cpu_count() or 2
            auto_jobs = min(self.cfg.pop_size, max(2, cpu - 1))
            os.environ["MELE_N_JOBS"] = str(auto_jobs)

        self.n_jobs = int(os.environ.get("MELE_N_JOBS", getattr(self.cfg, "n_jobs", 2)))
        self.n_jobs = min(self.n_jobs, self.cfg.pop_size, os.cpu_count() or 2)

        self.is_windows = platform.system() == "Windows"
        if self.is_windows:
            try:
                mp.set_start_method('spawn', force=True)
            except RuntimeError:
                pass

        self.experience_manager = ExperienceManager(self.llm, logging.getLogger(__name__), system_role())

        self.role_history_manager = create_role_manager(f"{self.root_dir}/thoughtbase")
        self.init_logger.info("Role-specific history manager initialized")

        self.obj_history = []
        self.best_individuals_history = []

        self.operator_mutation_prob = getattr(self.cfg, 'operator_mutation_prob', 0.2)

        self.init_optimize()

    def problem_analyze(self):
        problem_file = f"{self.root_dir}/evaluators/{self.cfg.problem.problem_name}/{self.cfg.problem.problem_name}.py"
        main_file = f"{self.root_dir}/evaluators/{self.cfg.problem.problem_name}/main.py"
        
        problem = ""
        
        try:
            with open(problem_file, 'r',encoding='utf-8',errors='replace') as f:
                problem = f.read()
        except FileNotFoundError:
            self.error_logger.warning(f"Problem file not found: {problem_file}")
            
        try:
            with open(main_file, 'r',encoding='utf-8',errors='replace') as f:
                main_content = f.read()
                problem += f"\n\n# === {self.cfg.problem.problem_name.upper()} Main Implementation (main.py) ===\n{main_content}"
        except FileNotFoundError:
            self.error_logger.warning(f"Main implementation file not found: {main_file}")

        user = problem_prompt(problem)

        problem_context = get_context_for_llm_role(
            self.role_history_manager,
            'problem_role',
            self.iteration
        )

        enhanced_user = f"{problem_context}\n\n{user}" if problem_context.strip() != "No previous problem analysis available." else user
        messages = [{"role": "system", "content": self.problem_role}, {"role": "user", "content": enhanced_user}]
        self.init_logger.info("Initial Population Prompt:")
        response = self.llm.multi_chat_completion([messages])[0]

        record_problem_analysis(
            self.role_history_manager,
            self.iteration,
            response,
            self.cfg.problem.problem_name
        )

        current_dir = Path(__file__).parent
        file_path = current_dir / 'thoughtbase' / 'problem_analyze.txt'
        with open(file_path, 'w', encoding='utf-8', errors='replace') as file:
            file.write(response + '\n')

        return response

    def strip_ansi(self, text: str) -> str:
        import re
        return re.sub(r'\x1b\[[0-9;]*[mK]', '', text)

    def extract_complete_error(self, exception: Exception) -> str:
        error_str = self.strip_ansi(str(exception))
        lines = [line.strip() for line in error_str.split('\n') if line.strip()]

        if not lines:
            return str(exception)

        error_type_line = None
        for i, line in enumerate(lines):
            if 'Error:' in line or 'Exception:' in line:
                error_type_line = i
                break

        if error_type_line is None:
            return lines[-1]

        return '\n'.join(lines[error_type_line:])

    def init_optimize(self):
        self.init_logger.info("Analyze the problem...")
        self.problem_a = self.problem_analyze()
        self.eval_logger.info("Evaluating init algorithm...")
        current_dir = Path(__file__).parent
        (current_dir / 'thoughtbase').mkdir(exist_ok=True)

        analysis_text = getattr(self, "problem_a", "") or ""
        analysis_text = analysis_text[:1500]

        problem_file = f"{self.root_dir}/evaluators/{self.problem}/{self.problem}.py"
        try:
            with open(problem_file, 'r', encoding='utf-8', errors='replace') as f:
                problem_code_text = f.read()
        except Exception:
            problem_code_text = ""
        problem_code_text = problem_code_text[:2000]

        problem_name = self.cfg.problem.problem_name.lower()
        tpl_path = Path(self.root_dir) / 'promoter' / f'init_code_{problem_name}.txt'
        with open(tpl_path, 'r', encoding='utf-8', errors='replace') as f:
            format_spec = f.read()

        seed_path = current_dir / 'experts' / f'{problem_name}.txt'
        if not seed_path.is_file():
            raise FileNotFoundError(f"Seed file not found: {seed_path}")
        with open(seed_path, 'r', encoding='utf-8', errors='replace') as f:
            self.code_init = f.read()

        import re
        xml_match = re.search(r'<next_generation>\s*(.*?)\s*</next_generation>', self.code_init, re.DOTALL)
        if xml_match:
            code_init_raw = xml_match.group(1).strip()
        else:
            code_init_raw = extract_code_from_generator(self.code_init)
        
        if code_init_raw:
            if "def next_generation" not in code_init_raw:
                self.error_logger.warning("Seed code missing required next_generation function")
        else:
            print("ERROR: No seed code extracted from experts file!")
        seed_code = self._wrap_seed_as_nextgen(code_init_raw, format_spec=format_spec)
        seed_ind = self._seed_init_individual(seed_code)
        evaluated = self.codebase_evaluate([seed_ind])
        self.seed_ind = evaluated[0]

        self._update_best_individuals_history([self.seed_ind])

        with open(self.path_thought_history, 'a', encoding='utf-8', errors='replace') as f:
            f.write(self.code_init + '\nThe init score:' + str(self.seed_ind.get('obj', float('inf'))) + '\n')

        if not self.seed_ind.get("exec_success", False):
            self.error_logger.error("Seed evaluation failed - detailed information:")
            print(f"  exec_success: {self.seed_ind.get('exec_success', 'Not set')}")
            print(f"  obj: {self.seed_ind.get('obj', 'Not set')}")
            print(f"  raw_obj: {self.seed_ind.get('raw_obj', 'Not set')}")
            print(f"  error: {self.seed_ind.get('error', 'No error message')}")
            
            stdout_path = self.seed_ind.get("stdout_filepath", "")
            print(f"  stdout_filepath: {stdout_path}")
            if stdout_path and Path(stdout_path).exists():
                try:
                    with open(stdout_path, 'r', encoding='utf-8', errors='replace') as f:
                        stdout_content = f.read().strip()
                    print(f"  stdout content: {stdout_content}")
                except Exception as e:
                    print(f"  Failed to read stdout: {e}")
            else:
                print(f"  stdout file does not exist or path is empty")
            
            print(f"  Seed code length: {len(seed_code) if seed_code else 0}")
            if seed_code:
                print(f"  Seed code (first 200 chars): {seed_code[:200]}")
            
            raise RuntimeError(f"Seed function is invalid. Error: {self.seed_ind.get('error', 'Unknown error')}")

        context = f"[Problem Analysis]\n{analysis_text}\n\n[Problem Code]\n{problem_code_text}\n\n"
        n_llm = max(0, self.cfg.pop_size - 1)
        new_inds = [self.seed_ind]
        if n_llm > 0:
            user = context + init_prompt("USE CONTEXT ABOVE", format_spec)
            msgs = [{"role": "system", "content": self.op_system_role},
                    {"role": "user", "content": user}]
            responses = self.llm.multi_chat_completion([msgs], n_llm, temperature=self.llm.temperature + 0.3)
            llm_inds = [self.response_to_individual(r, i + 1, individual_id=f"gen{self.iteration}_base_{i}") for i, r in enumerate(responses)]
            llm_inds = self.codebase_evaluate(llm_inds)
            new_inds.extend(llm_inds)

            self._update_best_individuals_history(new_inds)

        self.codebase = new_inds

        self.next_gen()

    def _llmmop_algorithm_crossover(self, parent1, parent2, generation_index):
        from promoter.promoter import crossover_prompt

        parents_with_scores = [
            {"score": parent1.get('obj', float('inf')), "code_xml": parent1.get('code', '')},
            {"score": parent2.get('obj', float('inf')), "code_xml": parent2.get('code', '')}
        ]

        if self.problem == 'MOKP':
            format_spec = "Return EXACTLY ONE XML block: <next_generation>...</next_generation>. MUST contain EXACTLY one function: def next_generation(pops, W, C, V, POP_SIZE, N_P)."
        else:
            format_spec = "Return EXACTLY ONE XML block: <next_generation>...</next_generation>. MUST contain EXACTLY one function: def next_generation(pop, dist_mats, rng)"

        user_prompt = crossover_prompt(
            context_hint="Multi-objective optimization focus: balanced approach",
            format_spec=format_spec,
            parents_with_scores=parents_with_scores
        )

        problem_context = f"[Problem Analysis]\n{self.problem_a}"
        user_prompt = f"{problem_context}\n\n{user_prompt}"

        messages = [
            {"role": "system", "content": self.op_crossover_role},
            {"role": "user", "content": user_prompt}
        ]

        try:
            response = self.llm.multi_chat_completion([messages])[0]
            individual_id = f"gen{self.iteration}_cross_{generation_index}"
            crossover_individual = self.response_to_individual(response, f"llmmop_cross_{generation_index}", individual_id=individual_id)
            crossover_individual["id"] = individual_id
            return crossover_individual
        except Exception as e:
            self.llmmop_logger.error(f"Crossover failed: {e}")
            return parent1

    def _llmmop_algorithm_mutation(self, individual, generation_index):
        if np.random.random() > self.operator_mutation_prob:
            return individual

        from promoter.promoter import repair_prompt

        user_prompt = repair_prompt(
            context_hint="Multi-objective optimization improvement",
            error_msg="No error - applying beneficial mutation for algorithm enhancement",
            code_xml=individual.get('code', '')
        )

        problem_context = f"[Problem Analysis]\n{self.problem_a}"
        user_prompt = f"{problem_context}\n\n{user_prompt}"

        messages = [
            {"role": "system", "content": self.op_repair_role},
            {"role": "user", "content": user_prompt}
        ]

        try:
            response = self.llm.multi_chat_completion([messages])[0]
            individual_id = f"gen{self.iteration}_mut_{generation_index}"
            mutation_individual = self.response_to_individual(response, f"llmmop_mut_{generation_index}", individual_id=individual_id)
            mutation_individual["id"] = individual_id
            return mutation_individual
        except Exception as e:
            self.llmmop_logger.error(f"Mutation failed: {e}")
            return individual

    def response_to_individual(self, response: str, response_id, file_name: str = None, individual_id: str = None) -> dict:
        base = file_name if file_name is not None else f"problem_iter{self.iteration}_response{response_id}"
        with open(base + ".txt", 'w', encoding='utf-8', errors='replace') as f:
            f.writelines(response + '\n')

        import re
        m = re.search(r"<next_generation>(.*?)</next_generation>", response, re.S | re.I)
        if not m:
            m = re.search(r"<next generation>(.*?)</next generation>", response, re.S | re.I)

        if m:
            code = m.group(1).strip()
            raw_xml = m.group(0).strip()
        else:
            code = extract_code_from_generator(response) or ""
            raw_xml = f"<next_generation>\n{code}\n</next_generation>"

        thought = trim_thought_from_response(response)
        if thought is not None:
            thought = thought.replace('{', '').replace('}', '')

        self._record_thought_history(response_id, thought, code, response)

        file_prefix = individual_id if individual_id else f"problem_iter{self.iteration}_response_{response_id}"
        individual = {
            "stdout_filepath": f"{file_prefix}_stdout.txt",
            "stderr_filepath": f"{file_prefix}_stderr.txt", 
            "code_path": f"{file_prefix}.py",
            "code": code,
            "raw_xml": raw_xml,
            "response_id": response_id,
            "thought": thought
        }

        if individual_id:
            individual["id"] = individual_id

        if code.strip():
            validation_result = self._validate_generated_code(code)
            if not validation_result["is_valid"]:
                self.eval_logger.info(f"Code validation failed for {response_id}: {validation_result['error']}")
                repaired_individual = self._llmmop_repair_with_failure_tolerance(
                    code, validation_result['error'], individual
                )
                return repaired_individual
        else:
            individual.update({
                "obj": float('inf'),
                "raw_obj": float('inf'),
                "exec_success": False,
                "error": "No code extracted from response",
                "error_analysis": {
                    "error_type": "no_code",
                    "failure_reason": "extraction_failed"
                }
            })

        return individual

    def _wrap_seed_as_nextgen(self, seed_text: str, format_spec: str | None = None) -> str:
        import re
        has_next = re.search(r"\bdef\s+next_generation\s*\(", seed_text or "") is not None
        if has_next:
            return (seed_text or "").strip() + "\n"

    def _seed_init_individual(self, code_text: str) -> dict:
        xml = f"<next_generation>\n{code_text}\n</next_generation>"
        return self.response_to_individual(xml, response_id="seed_0", file_name=f"seed_response", individual_id=f"gen{self.iteration}_seed_0")

    def _generate_candidates(self, failures: dict, max_candidates: int) -> list:
        if not failures:
            return []

        batch_messages = []
        for idx, failure in failures.items():
            for i in range(max_candidates):
                failure_global_id = failure["individual"]["id"]
                unique_candidate_id = f"{failure_global_id}_cand{i}"

                user_msg = error_prompt(failure["error_msg"], failure["individual"]["code"])
                messages = [
                    {"role": "system", "content": self.error_role},
                    {"role": "user", "content": user_msg}
                ]
                batch_messages.append((unique_candidate_id, idx, messages))

        responses = self.llm.multi_chat_completion([msg for _, _, msg in batch_messages], temperature=self.llm.temperature + 0.3)

        candidates = []
        for (unique_id, original_idx, _), response in zip(batch_messages, responses):
            failure_data = failures[original_idx]
            
            candidate = self.response_to_individual(response, unique_id, individual_id=f"{failure_data['individual']['id']}_cand{unique_id.split('_cand')[1]}")

            candidate.update({
                "id": f"{failure_data['individual']['id']}_cand{unique_id.split('_cand')[1]}",
                "parent_id": failure_data["individual"].get("parent_id"),
                "retry_reason": failure_data["error_msg"],
                "original_index": original_idx
            })
            candidates.append(candidate)

        return candidates
    
    def _hv_based_environmental_selection(self, all_individuals):
        if not all_individuals:
            return []

        sorted_individuals = sorted(
            all_individuals,
            key=lambda x: x.get("hv_score", 0.0),
            reverse=True
        )

        selected = sorted_individuals[:self.cfg.pop_size]

        for individual in selected:
            if "hv_score" not in individual:
                individual["hv_score"] = 0.0
            if "obj" not in individual:
                individual["obj"] = float('inf')
        
        self.mela_logger.info(f"Obj-based selection: selected {len(selected)} individuals, "
                              )
        
        return selected
    
    def _mela_metacognitive_complete(self, generation_count):
        if not self.codebase:
            return []

        try:
            elite_individual = self._select_elite_for_mela()
            if not elite_individual:
                self.mela_logger.warning("No elite individual found for MELA learning")
                return []

            self.mela_logger.info(f"=== Generation {self.iteration} - HV-based Evolution ===")
            self.mela_logger.info(f"Starting E-learning metacognitive reflection...")
            elite_obj = elite_individual.get('obj', 'unknown')
            elite_id = elite_individual.get('id', 'unknown')
            self.mela_logger.info(f"Current elite: obj={elite_obj}, id={elite_id}")
            metacognition_reflection = self._e_learning_stage(elite_individual)
            if not metacognition_reflection:
                self.mela_logger.warning("E-learning stage failed")
                return []

            new_individuals = self._metacognition_generation_stage(
                metacognition_reflection, elite_individual, generation_count
            )
            
            return new_individuals
            
        except Exception as e:
            self.mela_logger.error(f"Metacognitive learning failed: {e}")
            return []
    
    def _llmmop_style_evolution_simplified(self, generation_count):
        if not self.codebase:
            return []

        new_individuals = []

        for i in range(generation_count):
            try:
                parents = self._hv_guided_parent_selection()

                if len(parents) >= 2:
                    offspring = self._llmmop_algorithm_crossover(parents[0], parents[1], i)
                    if offspring:
                        mutated_offspring = self._llmmop_algorithm_mutation(offspring, i)
                        if mutated_offspring:
                            new_individuals.append(mutated_offspring)
                            
            except Exception as e:
                self.llmmop_logger.warning(f"Evolution failed for individual {i}: {e}")
                continue
        
        return new_individuals
    
    def _select_elite_for_mela(self):
        current_elite = self._get_current_elite()

        if current_elite is None:
            return self.elitist

        current_obj = current_elite.get("obj", float('inf'))
        old_obj = self.elitist.get("obj", float('inf')) if self.elitist else float('inf')

        if current_obj < old_obj:
            self.elitist = current_elite.copy()
            elite_id = self.elitist.get("id", "unknown")
            old_hv = 1.0 - old_obj if old_obj != float('inf') else 0.0
            new_hv = 1.0 - current_obj if current_obj != float('inf') else 0.0
            print(f"[Elite Updated] Gen {self.iteration}: {elite_id} hv={new_hv:.6f} (prev={old_hv:.6f})")
        
        return self.elitist
    
    def _e_learning_stage(self, elite_individual):
        if not elite_individual or not elite_individual.get("exec_success", False):
            return None

        try:
            from MELE_support import load_thought_history, load_error_history
            thoughts = load_thought_history(self.root_dir)
            errors = load_error_history(self.root_dir)

            elite_code = elite_individual.get("code", "")

            e_learning_context = get_context_for_llm_role(
                self.role_history_manager, 'e_learning_role', self.iteration
            )

            from promoter.promoter import e_learning_prompt
            user_prompt = e_learning_prompt(thoughts, errors, elite_code)
            if e_learning_context and e_learning_context.strip() != "No previous learning experiences available.":
                user_prompt = f"{e_learning_context}\n\n{user_prompt}"

            from promoter.system_role import meta_learning_role
            messages = [{"role": "system", "content": meta_learning_role()},
                       {"role": "user", "content": user_prompt}]

            self.mela_logger.info("Starting E-learning metacognitive reflection...")
            response = self.llm.multi_chat_completion([messages])[0]

            from MELE_support import save_e_learning_record
            save_e_learning_record(self.root_dir, self.iteration, response)

            try:
                elite_obj = elite_individual.get("obj", float('inf'))
                elite_hv = (1.0 - elite_obj) if (elite_obj != float('inf') and not np.isnan(elite_obj)) else 0.0
                record_learning_experience(
                    self.role_history_manager,
                    self.iteration,
                    elite_individual.get("id", f"gen{self.iteration}_elite"),
                    elite_obj,
                    elite_hv,
                    "",
                    response[:500] if isinstance(response, str) else ""
                )
            except Exception as rec_err:
                logging.warning(f"Failed to record learning experience: {rec_err}")

            return response

        except Exception as e:
            logging.error(f"E-learning stage failed: {e}")
            return None
    
    def _metacognition_generation_stage(self, metacognition_reflection, elite_individual, generation_count):
        try:
            elite_code = elite_individual.get("code", "")

            from MELE_support import get_init_code, get_init_eval, get_problem_analysis
            problem_name = self.cfg.problem.problem_name.lower()
            init_code = get_init_code(self.root_dir, problem_name)
            init_eval = get_init_eval()
            problem_analysis = get_problem_analysis(self.root_dir)

            from promoter.promoter import metacognition_prompt
            user_prompt = metacognition_prompt(
                metacognition_reflection, elite_code, init_code, init_eval, problem_analysis
            )

            from promoter.system_role import system_role, op_system_role
            messages = [{"role": "system", "content": op_system_role(self.problem)},
                       {"role": "user", "content": user_prompt}]

            self.mela_logger.info(f"Starting metacognition generation for {generation_count} individuals...")

            responses = self.llm.multi_chat_completion(
                [messages], generation_count,
                temperature=self.llm.temperature + 0.3
            )

            new_individuals = []
            for i, response in enumerate(responses):
                individual_id = f"gen{self.iteration}_mela_{i}"
                individual = self._response_to_individual_mela(response, individual_id)
                if individual:
                    new_individuals.append(individual)
            
            self.mela_logger.info(f"Generated {len(new_individuals)} individuals from metacognition")
            return new_individuals
            
        except Exception as e:
            logging.error(f"Metacognition generation stage failed: {e}")
            return []
    
    def _response_to_individual_mela(self, response: str, individual_id: str) -> dict:
        try:
            from utils.utils import extract_code_from_generator
            code = extract_code_from_generator(response)
            if not code:
                self.mela_logger.warning(f"No code extracted from MELA response {individual_id}")
                return None

            from MELE_support import extract_thought_from_response
            thought = extract_thought_from_response(response)

            individual = {
                "stdout_filepath": f"{individual_id}_stdout.txt",
                "stderr_filepath": f"{individual_id}_stderr.txt",
                "code_path": f"{individual_id}.py",
                "response_id": individual_id,
                "code": code,
                "thought": thought,
                "exec_success": False,
                "obj": 1.0,
                "hv_score": 0.0,
                "id": individual_id
            }
            
            return individual
            
        except Exception as e:
            self.mela_logger.error(f"Failed to convert MELA response to individual: {e}")
            return None
    
    def _hv_guided_parent_selection(self):
        valid_individuals = [ind for ind in self.codebase if ind.get("exec_success", False)]
        if len(valid_individuals) < 2:
            return self.codebase[:2] if len(self.codebase) >= 2 else self.codebase

        sorted_individuals = sorted(valid_individuals, key=lambda x: x.get("hv_score", 0.0), reverse=True)
        return sorted_individuals[:2]

    def _update_global_best(self, individual: dict) -> bool:
        if individual.get("obj", float('inf')) == float('inf'):
            return False

        current_obj = individual["obj"]

        if (self.global_best_individual is None or
            current_obj < self.global_best_individual.get("obj", float('inf'))):

            self.global_best_individual = individual.copy()
            self.global_best_individual["global_best_generation"] = self.iteration

            self.best_obj_overall = current_obj
            self.best_code_overall = individual.get("code", "")
            self.best_code_path_overall = individual.get("code_path", "")

            source = "seed" if individual.get('id', '').endswith('_0_0') else "evolved"
            logging.info(f"New global best found: obj={current_obj:.6f} id={individual.get('id', 'unknown')} source={source}")

            self._update_best_code_file_immediately(individual)
            
            return True
        return False

    def _update_best_code_file_immediately(self, individual: dict):
        try:
            code = individual.get("code", "")
            if not code.strip():
                self.eval_logger.warning("Best individual has empty code, skipping best_code.py update")
                return

            best_dir = os.path.join(self.root_dir, "best")
            os.makedirs(best_dir, exist_ok=True)

            best_code_path = os.path.join(best_dir, "best_code.py")
            with open(best_code_path, 'w', encoding='utf-8') as f:
                f.write(code)
            
            logging.info(f"Updated best_code.py with global best {individual.get('id', 'unknown')}")
            
        except Exception as e:
            logging.error(f"Failed to update best_code.py: {e}")

    def _collect_obj_history(self, population: list):
        if not population:
            return

        for individual in population:
            obj_val = individual.get('obj', float('inf'))
            hv_val = individual.get('hv', None)

            if obj_val != float('inf') and not np.isnan(obj_val):
                self.obj_history.append({
                    'iteration': self.iteration,
                    'obj': obj_val,
                    'hv': hv_val,
                    'individual_id': individual.get('id', 'unknown')
                })

        if len(self.obj_history) > 1000:
            self.obj_history = self.obj_history[-1000:]

    def _update_best_individuals_history(self, population: list):
        if not population:
            return

        valid_individuals = [ind for ind in population
                           if ind.get('obj', float('inf')) != float('inf')]

        if valid_individuals:
            current_best = min(valid_individuals, key=lambda x: x.get('obj', float('inf')))
            current_obj = current_best.get('obj', float('inf'))

            if self.best_individuals_history:
                historical_best_obj = self.best_individuals_history[-1]['obj']
                if current_obj < historical_best_obj:
                    best_obj = current_obj
                    best_individual = current_best
                else:
                    best_obj = historical_best_obj
                    best_individual = current_best
            else:
                best_obj = current_obj
                best_individual = current_best

            best_record = {
                'iteration': self.iteration,
                'obj': best_obj,
                'hv': best_individual.get('hv', None),
                'function_evals': self.function_evals,
                'code': best_individual.get('code', ''),
                'individual_id': best_individual.get('id', 'unknown')
            }

            self.best_individuals_history.append(best_record)

            if len(self.best_individuals_history) > 100:
                self.best_individuals_history = self.best_individuals_history[-100:]

    def _log_generation_summary(self, generation: int, population: list):
        valid_pop = [ind for ind in population if ind.get("obj", float('inf')) != float('inf')]
        
        if self.global_best_individual:
            global_obj = self.global_best_individual["obj"]
            global_hv = 1.0 - global_obj if global_obj != float('inf') else 0.0
            global_id = self.global_best_individual.get("id", "unknown")
            
            logging.info(f"[Gen {generation}] Global best obj={global_obj:.6f} "
                        f"id={global_id}")
        else:
            logging.info(f"[Gen {generation}] No global best yet")
        
        if valid_pop:
            avg_obj = sum(ind["obj"] for ind in valid_pop) / len(valid_pop)
            logging.info(f"  Valid individuals: {len(valid_pop)}/{len(population)}")
        else:
            logging.info(f"  No valid individuals in current population")

    def _record_thought_history(self, response_id, thought, code, full_response):
        current_dir = Path(self.root_dir)
        thoughtbase_dir = current_dir / 'thoughtbase'

        try:
            record_generation_result(
                self.role_history_manager,
                self.iteration,
                str(response_id),
                code,
                thought or '',
                True,
                None
            )
        except Exception as e:
            logging.warning(f"Failed to record to role history manager: {e}")

        pass

    def _record_error_history(self, individual_id, error_msg, stdout_content="", stderr_content="", timeout_occurred=False):
        current_dir = Path(self.root_dir)
        thoughtbase_dir = current_dir / 'thoughtbase'

        try:
            error_type = "timeout_error" if timeout_occurred else "execution_error"
            record_error_repair(
                self.role_history_manager,
                self.iteration,
                str(individual_id),
                error_msg,
                "",
                False,
                error_type
            )
        except Exception as e:
            logging.warning(f"Failed to record error to role history manager: {e}")

        history_file = thoughtbase_dir / 'error_history.txt'
        with open(history_file, 'a', encoding='utf-8', errors='replace') as f:
            if stderr_content and stderr_content.strip():
                f.write(f"{stderr_content.strip()}\n")
            elif error_msg and error_msg.strip():
                f.write(f"{error_msg.strip()}\n")

    def _record_success_learning(self, individual, code_summary=""):
        if isinstance(individual, dict):
            individual_id = individual.get("id", "unknown")
            objective_value = individual.get("obj", float('inf'))
            thought = individual.get("thought", "")
        else:
            individual_id = str(individual)
            objective_value = code_summary
            thought = ""

        current_dir = Path(self.root_dir)
        thoughtbase_dir = current_dir / 'thoughtbase'

        history_file = thoughtbase_dir / 'thought_history.txt'
        if thought and thought.strip():
            with open(history_file, 'a', encoding='utf-8', errors='replace') as f:
                f.write(f"{thought.strip()}\n")
                f.write(f"The score:{objective_value:.6f}\n")

    

    def _run_single_evaluation(self, individual_data):
        idx, individual = individual_data
        try:
            process = self._run_code(individual, idx)
            return idx, process, None
        except Exception as e:
            error_msg = str(e)
            logging.error(f"Initial execution failed for #{idx}: {error_msg}")
            return idx, None, error_msg
    
    def codebase_evaluate(self, codebase: list[dict]):
        max_candidates = 2
        
        start_time = time.time()
        failures = {}

        eval_tasks = []
        for idx, individual in enumerate(codebase):
            self.function_evals += 1
            individual.setdefault("id", f"gen{self.iteration}_base_{idx}")
            individual.setdefault("parent_id", None)
            
            if not individual.get("exec_success", False):
                eval_tasks.append((idx, individual))
        
        logging.debug(f"Starting parallel evaluation of {len(eval_tasks)} individuals using {self.n_jobs} workers")
        
        inner_runs = [None] * len(codebase)
        with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
            future_to_idx = {}
            for task in eval_tasks:
                future = executor.submit(self._run_single_evaluation, task)
                future_to_idx[future] = task[0]

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    task_idx, process, error_msg = future.result()
                    if error_msg:
                        failures[task_idx] = {
                            "individual": self.mark_code_individual(codebase[task_idx], error_msg), 
                            "error_msg": error_msg
                        }
                    else:
                        inner_runs[task_idx] = process
                except Exception as e:
                    logging.error(f"Task execution failed for #{idx}: {str(e)}")
                    failures[idx] = {
                        "individual": self.mark_code_individual(codebase[idx], str(e)), 
                        "error_msg": str(e)
                    }
        
        parallel_start_time = time.time() - start_time
        logging.debug(f"Parallel process startup completed in {parallel_start_time:.2f}s")

        collect_start = time.time()
        active_processes = [(idx, process) for idx, process in enumerate(inner_runs)
                          if process is not None and idx not in failures]

        if active_processes:
            def wait_for_process(proc_data):
                idx, process = proc_data
                try:
                    process.communicate(timeout=self.cfg.timeout)
                    return idx, None
                except subprocess.TimeoutExpired:
                    process.kill()
                    return idx, f"Timeout after {self.cfg.timeout} seconds"
                except Exception as e:
                    return idx, str(e)
            
            with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                future_to_idx = {executor.submit(wait_for_process, proc_data): proc_data[0] 
                               for proc_data in active_processes}
                
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        result_idx, error_msg = future.result()
                        if error_msg:
                            failures[result_idx] = {
                                "individual": self.mark_code_individual(codebase[result_idx], error_msg),
                                "error_msg": error_msg
                            }
                            continue
                    except Exception as e:
                        logging.error(f"Process wait failed for #{idx}: {str(e)}")
                        failures[idx] = {
                            "individual": self.mark_code_individual(codebase[idx], str(e)),
                            "error_msg": str(e)
                        }
                        continue
                    
                    individual = codebase[result_idx]
                    try:
                        with open(individual["stdout_filepath"], 'r', encoding='utf-8', errors='replace') as f:
                            stdout_str = f.read()
                        stdout_str = self.strip_ansi(stdout_str)
                        
                        stderr_filepath = individual["stdout_filepath"].replace("stdout", "stderr")
                        if os.path.exists(stderr_filepath):
                            with open(stderr_filepath, 'r', encoding='utf-8', errors='replace') as f:
                                stderr_str = f.read()
                            stderr_str = self.strip_ansi(stderr_str)
                            if stderr_str.strip():
                                logging.warning(f"Individual {result_idx} stderr: {stderr_str[:200]}...")

                        if traceback_msg := filter_traceback(stdout_str):
                            raise RuntimeError(traceback_msg)

                        lines = [line.strip() for line in stdout_str.split('\n') if line.strip()]
                        obj_value = float('inf')
                        
                        try:
                            obj_value = float(lines[-1]) if lines else float('inf')
                        except (ValueError, IndexError):
                            try:
                                obj_value = float(lines[-2]) if len(lines) > 1 else float('inf')
                            except (ValueError, IndexError):
                                logging.warning(f"Could not parse objective from stdout for individual {result_idx}")

                                if "select_op" in stdout_str and ("int" in stdout_str or "integer" in stdout_str):
                                    logging.warning(f"  POSSIBLE ISSUE: select_op may be returning permutations instead of indices")
                                if "list index out of range" in stdout_str:
                                    logging.warning(f"  POSSIBLE ISSUE: Invalid permutation or array access")
                                if "invalid literal" in stdout_str:
                                    logging.warning(f"  POSSIBLE ISSUE: Non-numeric output in final line")

                                individual = codebase[result_idx]
                                if individual.get("id", "").startswith("gen_") and "meta_learning" in str(individual.get("parent_ids", [])):
                                    logging.warning(f"  NOTE: This is a Meta-learning generated individual - may need stricter constraints")

                        if np.isnan(obj_value):
                            obj_value = float('inf')

                        final_obj = obj_value
                        is_valid = not np.isinf(final_obj) and not np.isnan(final_obj)
                        
                        individual.update({
                            "obj": final_obj,
                            "raw_obj": obj_value,
                            "exec_success": is_valid,
                            "curve": stdout_str
                        })
                        
                        if is_valid:
                            self._record_success_learning(
                                individual,
                                f"Objective achieved: {final_obj:.6f}"
                            )
                            self._update_global_best(individual)
                        else:
                            individual["error"] = f"Invalid objective value: {final_obj}"
                            stderr_content = ""
                            if "stderr_filepath" in individual:
                                try:
                                    with open(individual["stderr_filepath"], 'r', encoding='utf-8', errors='replace') as f:
                                        stderr_content = f.read()
                                except:
                                    pass
                            detailed_error_msg = f"Invalid objective value: {final_obj}"
                            if stderr_content.strip():
                                detailed_error_msg = stderr_content.strip()
                            else:
                                detailed_error_msg = f"Invalid objective value: {final_obj}"

                            if "repair_history" in individual and individual["repair_history"]:
                                technical_errors = []
                                for repair_attempt in individual["repair_history"]:
                                    if "error_info" in repair_attempt:
                                        technical_errors.append(repair_attempt["error_info"])
                                if technical_errors:
                                    detailed_error_msg += f" | Repair attempts: {'; '.join(technical_errors)}"

                            if "final_error" in individual and individual["final_error"]:
                                detailed_error_msg += f" | Final error: {individual['final_error']}"
                            
                            self._record_error_history(
                                individual.get("id", f"unknown_{result_idx}"),
                                detailed_error_msg,
                                stdout_str[:500] if stdout_str else "",
                                stderr_content[:500] if stderr_content else ""
                            )

                    except Exception as e:
                        error = self.extract_complete_error(e)
                        error = self.strip_ansi(str(error))
                        logging.error(f"Result processing failed for #{result_idx}: {error}")
                        failures[result_idx] = {"individual": self.mark_code_individual(individual, error), "error_msg": error}
                        
                        self._record_error_history(
                            individual.get("id", f"unknown_{result_idx}"),
                            error,
                            "",
                            str(e)
                        )
        
        collect_time = time.time() - collect_start
        logging.debug(f"Parallel result collection completed in {collect_time:.2f}s")

        if not failures:
            total_time = time.time() - start_time
            success_count = len([ind for ind in codebase if ind.get("exec_success", False)])
            logging.info(f"[EvalDone] n={len(codebase)} workers={self.n_jobs} startup={parallel_start_time:.2f}s run={total_time:.2f}s ok={success_count} fail={len(failures)}")
            return codebase

        candidates = self._generate_candidates(failures, max_candidates)
        if not candidates:
            total_time = time.time() - start_time
            success_count = len([ind for ind in codebase if ind.get("exec_success", False)])
            logging.info(f"[EvalDone] n={len(codebase)} workers={self.n_jobs} startup={parallel_start_time:.2f}s run={total_time:.2f}s ok={success_count} fail={len(failures)}")
            return codebase
        
        candidate_start = time.time()
        logging.info(f"Starting parallel candidate evaluation of {len(candidates)} candidates")

        candidate_tasks = [(candidate, candidate["response_id"]) for candidate in candidates]
        candidate_results = []
        
        def run_candidate_evaluation(task_data):
            candidate, response_id = task_data
            try:
                process = self._run_code(candidate, response_id)
                process.communicate(timeout=self.cfg.timeout)
                
                with open(candidate["stdout_filepath"], 'r', encoding='utf-8', errors='replace') as f:
                    stdout_str = f.read()

                if traceback_msg := filter_traceback(stdout_str):
                    raise RuntimeError(traceback_msg)

                lines = [line.strip() for line in stdout_str.split('\n') if line.strip()]
                obj_value = float('inf')
                try:
                    obj_value = float(lines[-1]) if lines else float('inf')
                except (ValueError, IndexError):
                    try:
                        obj_value = float(lines[-2]) if len(lines) > 1 else float('inf')
                    except (ValueError, IndexError):
                        pass

                if np.isnan(obj_value):
                    obj_value = float('inf')
                    
                if self.metric_type == "IGD":
                    final_obj = obj_value
                elif self.metric_type == "1-HV":
                    final_obj = obj_value
                else:
                    final_obj = obj_value
                is_valid = not np.isinf(final_obj) and not np.isnan(final_obj)
                
                candidate.update({
                    "obj": final_obj,
                    "raw_obj": obj_value,
                    "exec_success": is_valid,
                    "curve": stdout_str
                })
                
                if not is_valid:
                    candidate["error"] = f"Invalid objective value: {final_obj}"
                    
                return {"original_index": candidate["original_index"], "individual": candidate}
            
            except Exception as e:
                error = self.extract_complete_error(e)
                logging.error(f"Candidate processing failed for ID {response_id}: {error}")
                return None
        
        with ThreadPoolExecutor(max_workers=min(self.n_jobs, len(candidates))) as executor:
            future_results = list(executor.map(run_candidate_evaluation, candidate_tasks))
            candidate_results = [r for r in future_results if r is not None]
        
        candidate_time = time.time() - candidate_start
        logging.info(f"Candidate evaluation completed in {candidate_time:.2f}s ({len(candidate_results)} successful)")

        replacement_count = 0
        for idx in failures:
            valid_candidates = [res["individual"] for res in candidate_results if
                                res["original_index"] == idx and 
                                res["individual"]["exec_success"] and 
                                not np.isinf(res["individual"]["obj"]) and
                                not np.isnan(res["individual"]["obj"])]
            if valid_candidates:
                best_candidate = min(valid_candidates, key=lambda x: x["obj"])
                best_candidate["id"] = best_candidate["id"].split('_cand')[0]
                codebase[idx] = best_candidate
                replacement_count += 1
                logging.info(f"Successfully replaced failed individual {idx} with valid candidate (obj={best_candidate['obj']:.6f})")
            else:
                failed_individual = codebase[idx]
                failed_individual.update({
                    "obj": float('inf'), 
                    "raw_obj": float('inf'), 
                    "exec_success": False,
                    "curve": f"No valid candidates found for failure: {failures[idx]['error_msg']}",
                    "error": failures[idx]['error_msg']
                })
                logging.warning(f"Individual {idx} marked as failed with inf objective")

        total_time = time.time() - start_time
        final_success_count = sum(1 for ind in codebase if ind.get("exec_success", False))
        final_fail_count = len(codebase) - final_success_count
        
        logging.info(f"[EvalDone] n={len(codebase)} workers={self.n_jobs} startup={parallel_start_time:.2f}s run={total_time:.2f}s ok={final_success_count} fail={final_fail_count}")

        self._collect_hv_results()

        return codebase

    def _collect_hv_results(self):
        import os

        try:
            hv_result = os.environ.get("MOTSP_HV_RESULT", "")
            if hv_result and "|||" in hv_result:
                parts = hv_result.split("|||", 1)
                if len(parts) == 2:
                    algorithm_code, hv_score_str = parts
                    hv_score = float(hv_score_str)

                    if hasattr(self, 'experience_manager') and hv_score > 0:
                        self.experience_manager.add_successful_code(algorithm_code, hv_score)
                        logging.info(f"Collected HV result: score={hv_score:.6f} for experience learning")

                    os.environ.pop("MOTSP_HV_RESULT", None)
        except Exception as e:
            logging.warning(f"Failed to collect HV results: {e}")

    def mark_code_individual(self, individual: dict, error_msg: str) -> dict:
        return {
            **individual,
            "obj": float('inf'),
            "raw_obj": float('inf'),
            "exec_success": False,
            "error": error_msg,
            "curve": f"Execution failed: {error_msg}"
        }

    def _run_code(self, code: dict, code_id):

        job_dir = Path(self.root_dir) / "evolve" / f"iter_{self.iteration}" / f"job_{code_id}"
        job_dir.mkdir(parents=True, exist_ok=True)
        gpt_path = job_dir / "gpt.py"
        with open(gpt_path, 'w', encoding='utf-8', errors='replace') as f:
            f.write(code["code"] + '\n')
        
        import shutil
        motsp_src = Path(self.root_dir) / "evaluators" / self.problem / f"{self.problem}.py"
        if motsp_src.exists():
            motsp_dst = job_dir / f"{self.problem}.py"
            shutil.copy2(motsp_src, motsp_dst)

        env = os.environ.copy()
        env["GPT_PATH"] = str(gpt_path)
        env["PYTHONPATH"] = str(job_dir) + os.pathsep + env.get("PYTHONPATH", "")
        env["OUT_ROOT"] = str(Path(self.root_dir) / "outputs" / self.problem)
        env["METHOD_ITER"] = str(self.iteration)
        env["METHOD_IDX"] = str(code_id)

        env["PWD"] = str(Path(self.root_dir).resolve())
        evaluators_path = str(Path(self.root_dir) / "evaluators")
        if evaluators_path not in env.get("PYTHONPATH", ""):
            env["PYTHONPATH"] = evaluators_path + os.pathsep + env["PYTHONPATH"]
        
        if self.problem.startswith('motsp'):
            dataset_candidates = [
                Path(self.root_dir) / "evaluators" / "motsp" / "dataset" / "motsp_train.pkl",
            ]
            dataset_path = None
            for candidate in dataset_candidates:
                if candidate.exists():
                    dataset_path = str(candidate)
                    logging.debug(f"Using dataset: {dataset_path}")
                    break
        elif self.problem == 'MOKP':
            dataset_candidates = [
                Path(self.root_dir) / "evaluators" / "MOKP" / "dataset" / "MOKP.pkl",
            ]
            dataset_path = None
            for candidate in dataset_candidates:
                if candidate.exists():
                    dataset_path = str(candidate)
                    logging.debug(f"Using MOKP dataset: {dataset_path}")
                    break
        else:
            dataset_path = str(Path(self.root_dir) / "evaluators" / self.problem / "dataset" / f"{self.problem}_train.pkl")
        
        if not dataset_path or not Path(dataset_path).exists():
            logging.error(f"No valid dataset found. Tried: {dataset_candidates if self.problem.startswith('motsp') else [dataset_path]}")
            raise RuntimeError(f"Dataset file does not exist")
        
        env["MELA_DATASET"] = dataset_path
        
        
        if gpt_path.exists():
            pass
        else:
            logging.error(f"  GPT file not found: {gpt_path}")

        try:
            rep = getattr(self.cfg, "repeat", None)
        except Exception:
            rep = None
        if rep is not None:
            env["EVAL_REPEATS"] = str(int(rep))

        if hasattr(self.cfg, "timeout") and self.cfg.timeout:
            env["EVAL_TIMEOUT"] = str(int(self.cfg.timeout))

        stderr_filepath = code["stdout_filepath"].replace("stdout", "stderr")
        code["stderr_filepath"] = stderr_filepath
        with open(code["stdout_filepath"], 'w', encoding='utf-8', errors='replace') as f_out, \
             open(stderr_filepath, 'w', encoding='utf-8', errors='replace') as f_err:
            eval_file_path = f'{self.root_dir}/evaluators/{self.problem}/main.py'
            
            logging.debug(f"Starting evaluator for job {code_id}")
            logging.debug(f"stdout -> {code['stdout_filepath']}")
            logging.debug(f"stderr -> {stderr_filepath}")
            
            python_cmd = 'python' if self.is_windows else 'python3'

            process = subprocess.Popen(
                [python_cmd, '-u', eval_file_path, self.root_dir, "train"],
                stdout=f_out,
                stderr=f_err,
                encoding='utf-8',
                errors='replace',
                env=env,
                cwd=str(Path(self.root_dir).resolve()),
                shell=False,
                creationflags=subprocess.CREATE_NO_WINDOW if self.is_windows else 0,
            )
        return process

    def next_gen_new_dual_layer(self) -> None:
        import numpy as np

        logging.info(f"=== Generation {self.iteration} - HV-based Evolution ===")

        if hasattr(self, 'codebase') and self.codebase:
            if len(self.codebase) != self.cfg.pop_size:
                logging.error(f"Population size mismatch at start: {len(self.codebase)} != {self.cfg.pop_size}")
                self.codebase = self._ensure_population_integrity(self.codebase)
                logging.info(f"Population size corrected to: {len(self.codebase)}")

            self._collect_obj_history(self.codebase)
            self._update_best_individuals_history(self.codebase)

        all_individuals = []

        for individual in self.codebase:
            if not individual.get("exec_success", False):
                individual["hv_score"] = 0.0
                individual["obj"] = 1.0
            else:
                if "hv_score" not in individual:
                    if "obj" in individual and individual["obj"] != float('inf'):
                        individual["hv_score"] = 1 - individual["obj"]
                    else:
                        individual["hv_score"] = 0.0
                if "obj" not in individual:
                    individual["obj"] = 1.0
            all_individuals.append(individual)

        new_individuals = []

        mela_count = max(1, int( self.explore_ratio * self.cfg.pop_size))
        try:
            mela_individuals = self._mela_metacognitive_complete(mela_count)
            new_individuals.extend(mela_individuals)
            self.mela_logger.info(f"Generated {len(mela_individuals)} individuals from metacognitive learning")
        except Exception as e:
            self.mela_logger.warning(f"Failed to generate metacognitive individuals: {e}")

        llmmop_count = max(1, self.cfg.pop_size - len(new_individuals))
        try:
            llmmop_individuals = self._llmmop_style_evolution_simplified(llmmop_count)
            new_individuals.extend(llmmop_individuals)
            logging.info(f"[LLMMOP] Generated {len(llmmop_individuals)} individuals from LLMMOP evolution")
        except Exception as e:
            logging.warning(f"[LLMMOP] Failed to generate LLMMOP individuals: {e}")

        if new_individuals:
            logging.info(f"Evaluating {len(new_individuals)} new individuals")
            evaluated_new = self.codebase_evaluate(new_individuals)

            if len(evaluated_new) != len(new_individuals):
                logging.error(f"Evaluation size mismatch: input {len(new_individuals)} != output {len(evaluated_new)}")
                evaluated_new = evaluated_new[:len(new_individuals)]
                logging.info(f"Truncated evaluated individuals to: {len(evaluated_new)}")

            for ind in evaluated_new:
                if ind.get("exec_success", False):
                    if "hv_score" not in ind:
                        if "obj" in ind and ind["obj"] != float('inf'):
                            ind["hv_score"] = 1 - ind["obj"]
                        else:
                            ind["hv_score"] = 0.0
                    if "obj" not in ind:
                        ind["obj"] = 1.0
                    self._update_global_best(ind)
                else:
                    ind["hv_score"] = 0.0
                    ind["obj"] = 1.0

            all_individuals.extend(evaluated_new)

            if evaluated_new:
                self._collect_obj_history(evaluated_new)
        else:
            self.mela_logger.warning("No new individuals generated, using existing population")

        next_generation = self._hv_based_environmental_selection(all_individuals)

        if len(next_generation) != self.cfg.pop_size:
            logging.error(f"Environmental selection size mismatch: {len(next_generation)} != {self.cfg.pop_size}")
            next_generation = self._ensure_population_integrity(next_generation)
            logging.info(f"Population size corrected after selection: {len(next_generation)}")

        self.codebase = next_generation
        logging.info(f"Next generation size: {len(self.codebase)} (expected: {self.cfg.pop_size})")

        assert len(self.codebase) == self.cfg.pop_size, f"Final population size {len(self.codebase)} != {self.cfg.pop_size}"

        self._log_generation_summary(self.iteration, self.codebase)

        self._select_elite_for_mela()

        self.iteration += 1
    def next_gen(self) -> None:
        return self.next_gen_new_dual_layer()

    def run(self):
        if all([not individual["exec_success"] for individual in self.codebase]):
                raise RuntimeError(f"All individuals are invalid. Please check the stdout files in {os.getcwd()}.")

        while self.function_evals < self.cfg.max_fe:
            self.next_gen()

            current_elite = self._get_current_elite()

            logging.info(f"Generation {self.iteration}: Running e_learning with elite obj={current_elite.get('obj', 'unknown')}")
            new_population = self.e_learning(current_elite)

            self.codebase = new_population

        if not self.best_code_path_overall and self.global_best_individual:
            self.best_code_path_overall = self.global_best_individual.get("code_path", "")
            self.best_code_overall = self.global_best_individual.get("code", "")
            self.best_obj_overall = self.global_best_individual.get("obj", float('inf'))
            logging.info(f"Backup: Extracted best path from global_best_individual: {self.best_code_path_overall}")

        self._create_convergence_plot()

        return self.best_code_overall, self.best_code_path_overall
    
    def _get_current_elite(self):
        if (self.global_best_individual and
            self.global_best_individual.get("exec_success", False) and
            not np.isinf(self.global_best_individual.get("obj", float('inf')))):
            return self.global_best_individual

        if not self.codebase:
            return None

        valid_individuals = [ind for ind in self.codebase
                           if ind.get("exec_success", False) and not np.isinf(ind.get("obj", float('inf')))]

        if not valid_individuals:
            return None

        return min(valid_individuals, key=lambda x: x.get("obj", float('inf')))


    def _validate_generated_code(self, code: str) -> dict:
        try:
            try:
                compile(code, '<string>', 'exec')
            except SyntaxError as e:
                return {"is_valid": False, "error": f"Syntax error: {str(e)}"}

            motsp_pattern = r'def\s+next_generation\s*\(\s*pop\s*,\s*dist_mats\s*,\s*rng\s*[^)]*\)'
            mokp_pattern = r'def\s+next_generation\s*\(\s*pops\s*[^,]*,\s*W\s*[^,]*,\s*C\s*[^,]*,\s*V\s*[^,]*,\s*POP_SIZE\s*[^,]*,\s*N_P\s*[^,)]*[^)]*\)'
            mop_pattern = r'def\s+next_generation\s*\(\s*pops\s*[^,]*,\s*search_trajectory\s*[^,]*,\s*xlb\s*[^,]*,\s*xub\s*[^,]*,\s*POP_SIZE\s*[^,]*,\s*N_P\s*[^,]*,\s*current_gen\s*[^,]*,\s*max_gen\s*[^,)]*[^)]*\)'
            ppdm_pattern = r'def\s+next_generation\s*\(\s*pop\s*,\s*network\s*,\s*rng\s*[^)]*\)'
            
            if not (re.search(motsp_pattern, code) or re.search(mokp_pattern, code) or re.search(mop_pattern, code) or re.search(ppdm_pattern, code)):
                return {"is_valid": False, "error": "Missing correct function signature"}

            if not any(imp in code for imp in ["import numpy", "from numpy"]):
                return {"is_valid": False, "error": "Missing numpy import"}

            if self.problem == 'MOKP':
                required_patterns = ["return", "pops", "W", "C", "V"]
            elif self.problem == 'MOP':
                required_patterns = ["return", "pops", "search_trajectory", "xlb", "xub"]
            elif self.problem == 'PPDM':
                required_patterns = ["return", "pop", "network", "rng"]
            else:
                required_patterns = ["return", "pop", "dist_mats", "rng"]
            
            missing = [p for p in required_patterns if p not in code]
            if missing:
                return {"is_valid": False, "error": f"Missing required elements: {missing}"}
            
            return {"is_valid": True, "error": None}
            
        except Exception as e:
            return {"is_valid": False, "error": f"Validation error: {str(e)}"}

    def _llmmop_repair_with_failure_tolerance(self, failed_code: str, error_info: str, individual: dict) -> dict:

        repair_count = 0
        max_repairs = 2
        current_code = failed_code
        repair_history = []

        while repair_count < max_repairs:
            repair_count += 1

            try:
                if repair_count == 1:
                    repaired_code = self._quick_syntax_repair(current_code, error_info)
                    repair_type = "quick_syntax_repair"

                elif repair_count == 2:
                    repaired_code = self._deep_intelligent_rewrite(current_code, error_info, repair_history)
                    repair_type = "deep_intelligent_rewrite"

                repair_attempt = {
                    "attempt": repair_count,
                    "type": repair_type,
                    "original_code": current_code,
                    "repaired_code": repaired_code,
                    "error_info": error_info
                }
                repair_history.append(repair_attempt)
                
                validation_result = self._validate_generated_code(repaired_code)
                if validation_result["is_valid"]:
                    logging.info(f"Code repair successful after {repair_count} attempt(s)")

                    individual.update({
                        "code": repaired_code,
                        "repaired": True,
                        "repair_attempts": repair_count,
                        "repair_history": repair_history,
                        "repair_success": True
                    })
                    
                    return individual
                else:
                    current_code = repaired_code
                    error_info = validation_result.get('error', error_info)
                    
            except Exception as repair_error:
                logging.error(f"Repair attempt {repair_count} crashed: {repair_error}")
                repair_history.append({
                    "attempt": repair_count,
                    "type": f"{repair_type}_crashed",
                    "error": str(repair_error)
                })
        
        logging.warning(f"All {max_repairs} repair attempts failed for individual {individual.get('response_id', 'unknown')}")

        individual.update({
            "obj": float('inf'),
            "raw_obj": float('inf'),
            "exec_success": False,
            "repaired": True,
            "repair_success": False,
            "repair_attempts": max_repairs,
            "repair_history": repair_history,
            "final_error": error_info,
            "error_analysis": {
                "original_code": failed_code,
                "error_type": self._classify_error_type(error_info),
                "repair_attempts": repair_history,
                "failure_reason": "repair_exhausted"
            }
        })

        self._record_repair_failure_for_mela(individual)
        
        return individual

    def _quick_syntax_repair(self, code: str, error: str) -> str:
        prompt = f"""Quickly fix the basic issues in this MOTSP algorithm code:

Code:
{code}

Error message:
{error}

Repair focus:
1. Fix syntax errors (indentation, brackets, quotes, etc.).
2. Add any missing import statements (e.g., numpy as np).
3. Fix obvious variable-name errors.
4. Ensure the function signature is correct: def next_generation(pop, dist_mats, rng)
5. Keep the original algorithm logic unchanged.

Return the repaired code (code only, no explanations):"""
        
        messages = [
            {"role": "system", "content": self.op_repair_role},
            {"role": "user", "content": prompt}
        ]
        
        return self.llm.chat_completion(1, messages)[0]

    def _deep_intelligent_rewrite(self, code: str, error: str, repair_history: list) -> str:

        previous_attempts = "\n".join([
            f"Repair attempt {i+1}: {attempt['type']} - still failed"
            for i, attempt in enumerate(repair_history)
        ])

        prompt = f"""Deeply rewrite this MOTSP algorithm code; the previous quick repair failed:

Current code:
{code}

Error message:
{error}

Prior repair history:
{previous_attempts}

Deep-rewrite requirements: keep the current algorithmic ideas and reimplement the next_generation function.

The function signature must be: def next_generation(pop, dist_mats, rng)
Return type: a list representing the new population.

Reference safe implementation template:
```python
import numpy as np
from motsp import evaluate_population

def next_generation(pop, dist_mats, rng):
    try:
        # safe implementation logic
        # ...
        return new_pop
    except Exception as e:
        # error-handling fallback
        return pop  # simplest fallback
```

Return a complete, robust code implementation:"""
        
        messages = [
            {"role": "system", "content": self.op_repair_role},
            {"role": "user", "content": prompt}
        ]
        
        return self.llm.chat_completion(1, messages)[0]

    def _classify_error_type(self, error_info: str) -> str:
        error_lower = error_info.lower()
        
        if "syntaxerror" in error_lower:
            return "syntax_error"
        elif "nameerror" in error_lower:
            return "name_error"  
        elif "typeerror" in error_lower:
            return "type_error"
        elif "indexerror" in error_lower:
            return "index_error"
        elif "timeout" in error_lower:
            return "timeout_error"
        elif "import" in error_lower:
            return "import_error"
        else:
            return "unknown_error"

    def _record_repair_failure_for_mela(self, failed_individual: dict):
        
        failure_record = {
            "timestamp": time.time(),
            "individual_id": failed_individual.get("response_id"),
            "generation": self.iteration,
            "original_code": failed_individual.get("error_analysis", {}).get("original_code"),
            "error_type": failed_individual.get("error_analysis", {}).get("error_type"),
            "repair_attempts": failed_individual.get("repair_history", []),
            "final_error": failed_individual.get("final_error"),
            "problem_type": getattr(self, 'problem', 'unknown')
        }
        
        thoughtbase_dir = Path(self.root_dir) / 'thoughtbase'
        error_history_path = thoughtbase_dir / "repair_failure_history.jsonl"

        try:
            thoughtbase_dir.mkdir(exist_ok=True)

            sanitized_record = self._sanitize_for_json(failure_record)
            
            with open(error_history_path, "a", encoding="utf-8") as f:
                import json
                f.write(json.dumps(sanitized_record, ensure_ascii=False) + "\n")
            
            logging.info(f"Recorded repair failure for MELA analysis: {failed_individual.get('response_id')}")
            
        except Exception as e:
            logging.error(f"Failed to record repair failure: {e}")

    def _sanitize_for_json(self, obj):
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj

        elif isinstance(obj, dict):
            return {key: self._sanitize_for_json(value) for key, value in obj.items()}

        elif isinstance(obj, (list, tuple)):
            return [self._sanitize_for_json(item) for item in obj]

        elif hasattr(obj, 'message') and hasattr(obj.message, 'content'):
            return str(obj.message.content)

        elif hasattr(obj, 'content'):
            return str(obj.content)

        else:
            try:
                return str(obj)
            except Exception:
                return f"<non-serializable object of type {type(obj).__name__}>"

    def _ensure_population_integrity(self, codebase: list) -> list:
        
        valid_individuals = [ind for ind in codebase if ind.get("exec_success", False)]
        invalid_individuals = [ind for ind in codebase if not ind.get("exec_success", False)]
        
        target_size = self.cfg.pop_size
        valid_count = len(valid_individuals)
        
        logging.info(f"Population integrity check: {valid_count}/{len(codebase)}")
        if valid_count >= target_size:
            result = valid_individuals[:target_size]
            logging.info(f"Population integrity: Using {len(result)} valid individuals")
            return result

        result = valid_individuals[:]
        needed = target_size - valid_count

        logging.warning(f"Population integrity: Need to repair/duplicate {needed} individuals")

        if valid_individuals:
            valid_individuals.sort(key=lambda x: x.get("obj", float('inf')))
            best_individual = valid_individuals[0]

            for i in range(needed):
                duplicate = best_individual.copy()
                duplicate["id"] = f"{best_individual.get('id', 'unknown')}_repair{i}"
                duplicate["repair_reason"] = f"Duplicated to maintain population integrity (iter {self.iteration})"
                result.append(duplicate)

            logging.info(f"Population integrity: Duplicated best individual {needed} times")

        else:
            self.error_logger.error("No valid individuals found! Creating fallback individuals")
            for i in range(target_size):
                fallback = self._create_basic_fallback_individual(i)
                result.append(fallback)

        final_valid = len([ind for ind in result if ind.get("exec_success", False)])
        logging.info(f"Population integrity restored: {final_valid}/{len(result)} valid individuals")

        return result[:target_size]

    def _create_basic_fallback_individual(self, index: int) -> dict:
        import time

        if hasattr(self, 'seed_ind') and self.seed_ind:
            template = self.seed_ind.copy()
            fallback_id = f"gen{self.iteration}_seed_{index}"
            template.update({
                "id": fallback_id,
                "obj": template.get("obj", 1.0),
                "exec_success": template.get("exec_success", True),
                "fallback_reason": f"Created from seed template for population integrity"
            })
            return template


    def get_successful_code_history(self):
        from utils.role_history_manager import LLMRole

        successful_codes = []

        try:
            entries = self.role_history_manager.get_entries_for_role(LLMRole.SYSTEM_GENERATION)

            for entry in entries:
                if entry.content.get('exec_success', False):
                    code_snippet = entry.content.get('code_snippet', '')
                    if code_snippet.strip():
                        successful_codes.append({
                            'iteration': entry.iteration,
                            'code': code_snippet,
                            'individual_id': entry.individual_id,
                            'timestamp': entry.timestamp
                        })

            successful_codes.sort(key=lambda x: x['timestamp'], reverse=True)
            return successful_codes[:20]

        except Exception as e:
            logging.warning(f"Failed to extract successful code history: {e}")
            return []

    def e_learning(self, elite_individual):
        successful_codes = self.get_successful_code_history()

        elite_code = elite_individual.get('code', 'No code available')
        elite_curve = elite_individual.get('curve', f"Score: {elite_individual.get('obj', 'unknown')}")

        from promoter.promoter import code_pattern_learning_prompt
        user_msg = code_pattern_learning_prompt(successful_codes, elite_code, elite_curve)

        messages = [
            {"role": "system", "content": self.meta_learning_role},
            {"role": "user", "content": user_msg}
        ]

        self.mela_logger.info("E-learning reflection started...")
        learning_response = self.llm.multi_chat_completion([messages])[0]


        self.mela_logger.info("E-learning reflection completed, generating new population...")

        from MELE_support import get_init_code, get_init_eval, get_problem_analysis
        problem_name = self.cfg.problem.problem_name.lower()
        init_code = get_init_code(self.root_dir, problem_name)
        init_eval = get_init_eval()
        problem_analysis = get_problem_analysis(self.root_dir)

        from promoter.promoter import metacognition_prompt
        user_msg = metacognition_prompt(
            learning_response,
            elite_code,
            init_code,
            init_eval,
            problem_analysis
        )

        messages = [
            {"role": "system", "content": self.system_role},
            {"role": "user", "content": user_msg}
        ]

        self.mela_logger.info("Generating learning-guided population...")
        responses = self.llm.multi_chat_completion([messages], self.cfg.pop_size, temperature=self.llm.temperature + 0.3)

        new_population = [self.response_to_individual(response, response_id, individual_id=f"gen{self.iteration}_learn_{response_id}") for response_id, response in enumerate(responses)]
        evaluated_population = self.codebase_evaluate(new_population)

        for individual in evaluated_population:
            thought = individual.get('thought', '')
            obj_value = individual.get('obj', float('inf'))
            thoughts_path = os.path.join(self.root_dir, "thoughtbase", "thought_history.txt")
            with open(thoughts_path, 'a', encoding='utf-8', errors='replace') as f:
                if thought:
                    f.write(f"{thought}\n")
                f.write(f"The score:{obj_value:.6f}\n")

        return evaluated_population

    def _create_convergence_plot(self):
        try:
            if not self.best_individuals_history:
                logging.warning("No history data available for convergence plot")
                return

            problem_name = getattr(self.cfg, 'problem', {}).get('problem_name', 'Unknown')
            if not problem_name or problem_name == 'Unknown':
                problem_name = getattr(self.cfg, 'problem_name', 'MELE')

            output_dir = os.getcwd()

            viz_config = {
                'fontsize': 14,
                'save_data': True
            }

            success = create_convergence_visualization(
                best_individuals_history=self.best_individuals_history,
                problem_name=problem_name,
                output_dir=output_dir,
                max_fe=self.cfg.max_fe,
                config=viz_config
            )

            if success:
                logging.info(f"Convergence visualization created successfully in {output_dir}")
            else:
                logging.warning("Failed to create convergence visualization")

        except Exception as e:
            logging.error(f"Error creating convergence plot: {e}")


class ExperienceManager:

    def __init__(self, client, logger, system_role):
        self.client = client
        self.logger = logger
        self.system_role = system_role
        self.successful_codes = []

    def add_successful_code(self, code: str, performance_score: float):
        import time
        self.successful_codes.append({
            'code': code,
            'score': performance_score,
            'timestamp': time.time()
        })
        self.successful_codes = sorted(self.successful_codes,
                                     key=lambda x: x['score'], reverse=True)[:20]
