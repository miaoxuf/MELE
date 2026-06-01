import time
import hydra
import logging
import os
import shutil
from datetime import datetime
from utils.utils import init_client


ROOT_DIR = os.getcwd()
THOUGHTBASE_DIR = "thoughtbase"

_FILES_TO_TRUNCATE = [
    "record.txt",
    os.path.join(THOUGHTBASE_DIR, "e_learning_record.txt"),
    os.path.join(THOUGHTBASE_DIR, "thought_history.txt"),
    os.path.join(THOUGHTBASE_DIR, "error_history.txt"),
    os.path.join(THOUGHTBASE_DIR, "role_problem_analysis_history.jsonl"),
    os.path.join(THOUGHTBASE_DIR, "role_system_generation_history.jsonl"),
    os.path.join(THOUGHTBASE_DIR, "role_error_repair_history.jsonl"),
    os.path.join(THOUGHTBASE_DIR, "role_e_learning_history.jsonl"),
    os.path.join(THOUGHTBASE_DIR, "repair_failure_history.jsonl"),
]

_DIRS_TO_REMOVE = ["evolve", "generation_best", "outputs"]


def reset_workspace(root_dir: str):
    os.makedirs(THOUGHTBASE_DIR, exist_ok=True)
    for rel_path in _FILES_TO_TRUNCATE:
        open(rel_path, "w", encoding="utf-8").close()
    for name in _DIRS_TO_REMOVE:
        path = os.path.join(root_dir, name)
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
                logging.info(f"Cleared {path}")
            except Exception as e:
                raise RuntimeError(f"Could not clear {path}: {e}")


reset_workspace(ROOT_DIR)


@hydra.main(version_base=None, config_path="cfg", config_name="config")
def main(cfg):
    logging.info(f"Project Root: {ROOT_DIR}")
    logging.info(f"Using LLM: {cfg.get('model', cfg.llm_client.model)}")

    client = init_client(cfg)

    from MELE import MELE

    lhh = MELE(cfg, ROOT_DIR, client)

    start = time.time()
    start_time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    logging.info(f"Starting MELE evolution at {start_time_str} (timestamp: {start:.3f})")
    best_code_overall, best_code_path_overall = lhh.run()
    end = time.time()
    end_time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    logging.info(f"MELE evolution completed at {end_time_str} (timestamp: {end:.3f})")

    if best_code_path_overall:
        best_path = best_code_path_overall.replace(".py", ".txt").replace("code", "response")
        elapsed_time = end - start
        logging.info(f"Best Code Path Overall: {best_code_path_overall}, time:{elapsed_time:.3f}s")
        logging.info(f"Best Response Path: {best_path}")

        if best_code_overall:
            best_dir = os.path.join(ROOT_DIR, "best")
            os.makedirs(best_dir, exist_ok=True)
            best_file_path = os.path.join(best_dir, "best_code.py")
            with open(best_file_path, 'w', encoding='utf-8') as f:
                f.write(best_code_overall)
            logging.info(f"Global best individual saved to {best_file_path}")

        if hasattr(lhh, 'best_obj_overall') and lhh.best_obj_overall != float('inf'):
            logging.info(f"[HYDRA] Best Response Path: {best_path}, obj={lhh.best_obj_overall:.6f}")
    else:
        elapsed_time = end - start
        logging.info(f"Best Code Path Overall: None, time:{elapsed_time:.3f}s")


if __name__ == "__main__":
    main()
