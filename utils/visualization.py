
import os
import csv
import json
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None


def extract_convergence_data(best_individuals_history: List[Dict]) -> Tuple[List[int], List[float]]:
    if not best_individuals_history:
        return [], []

    function_evals = []
    obj_values = []

    for record in best_individuals_history:
        fe = record.get('function_evals', None)
        obj = record.get('obj', float('inf'))

        if fe is None or obj == float('inf'):
            continue

        function_evals.append(fe)
        obj_values.append(obj)

    return function_evals, obj_values


def plot_convergence_curve(function_evals: List[int],
                         obj_values: List[float],
                         title: str = "Convergence Curve",
                         xlabel: str = "Fitness Evaluation Times",
                         ylabel: str = "Averaged Score",
                         output_path: str = "convergence_curve",
                         max_fe: Optional[int] = None,
                         fontsize: int = 14) -> bool:
    if not MATPLOTLIB_AVAILABLE:
        logging.warning("Matplotlib not available, skipping convergence plot")
        return False

    if not function_evals or not obj_values:
        logging.warning("No data available for convergence plot")
        return False

    if len(function_evals) != len(obj_values):
        logging.warning(f"Data length mismatch: {len(function_evals)} vs {len(obj_values)}")
        return False

    try:
        plt.figure(figsize=(10, 6))
        plt.clf()

        plt.plot(function_evals, obj_values, 'b-', linewidth=2, marker='o',
                markersize=4, alpha=0.8, label='Best Objective')

        plt.title(title, fontsize=fontsize + 2, fontweight='bold')
        plt.xlabel(xlabel, fontsize=fontsize)
        plt.ylabel(ylabel, fontsize=fontsize)

        if max_fe:
            plt.xlim(0, max_fe)

        plt.grid(True, alpha=0.3, linestyle='--')

        plt.xticks(fontsize=fontsize - 2)
        plt.yticks(fontsize=fontsize - 2)

        plt.legend(fontsize=fontsize - 2, loc='upper right')

        plt.tight_layout()

        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        plt.savefig(f"{output_path}.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_path}.eps", bbox_inches='tight')

        plt.close()

        logging.info(f"Convergence curve saved to {output_path}.png and {output_path}.eps")
        return True

    except Exception as e:
        logging.error(f"Failed to create convergence plot: {e}")
        return False


def save_convergence_data(function_evals: List[int],
                         obj_values: List[float],
                         output_path: str,
                         additional_data: Optional[Dict] = None) -> bool:
    if not function_evals or not obj_values:
        logging.warning("No data to save")
        return False

    try:
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        csv_path = f"{output_path}.csv"
        with open(csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['function_evals', 'best_obj'])
            for fe, obj in zip(function_evals, obj_values):
                writer.writerow([fe, obj])

        json_data = {
            'convergence_data': [
                {'function_evals': fe, 'best_obj': obj}
                for fe, obj in zip(function_evals, obj_values)
            ],
            'summary': {
                'total_points': len(function_evals),
                'final_fe': function_evals[-1] if function_evals else 0,
                'final_obj': obj_values[-1] if obj_values else float('inf'),
                'best_obj': min(obj_values) if obj_values else float('inf')
            }
        }

        if additional_data:
            json_data['metadata'] = additional_data

        json_path = f"{output_path}.json"
        with open(json_path, 'w') as jsonfile:
            json.dump(json_data, jsonfile, indent=2)

        logging.info(f"Convergence data saved to {csv_path} and {json_path}")
        return True

    except Exception as e:
        logging.error(f"Failed to save convergence data: {e}")
        return False


def create_convergence_visualization(best_individuals_history: List[Dict],
                                   problem_name: str = "Unknown",
                                   output_dir: str = ".",
                                   max_fe: Optional[int] = None,
                                   config: Optional[Dict] = None) -> bool:
    if not best_individuals_history:
        logging.warning("No history data available for visualization")
        return False

    function_evals, obj_values = extract_convergence_data(best_individuals_history)

    if not function_evals:
        logging.warning("No valid convergence data extracted")
        return False

    base_name = f"{problem_name.lower()}_convergence"
    plot_path = os.path.join(output_dir, base_name)
    data_path = os.path.join(output_dir, f"{base_name}_data")

    default_config = {
        'fontsize': 14,
        'save_data': True
    }

    if config:
        default_config.update(config)

    title = f"{problem_name} - Convergence Curve"
    ylabel = "Averaged Score"

    plot_success = plot_convergence_curve(
        function_evals=function_evals,
        obj_values=obj_values,
        title=title,
        ylabel=ylabel,
        output_path=plot_path,
        max_fe=max_fe,
        **{k: v for k, v in default_config.items() if k in ['fontsize']}
    )

    data_success = True
    if default_config.get('save_data', True):
        additional_data = {
            'problem_name': problem_name,
            'max_fe': max_fe,
            'config': default_config
        }
        data_success = save_convergence_data(
            function_evals=function_evals,
            obj_values=obj_values,
            output_path=data_path,
            additional_data=additional_data
        )

    return plot_success and data_success
