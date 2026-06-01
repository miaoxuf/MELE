
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import numpy as np


logger = logging.getLogger(__name__)


class LLMRole(Enum):
    PROBLEM_ANALYSIS = "problem_analysis"
    SYSTEM_GENERATION = "system_generation"
    ERROR_REPAIR = "error_repair"
    E_LEARNING = "e_learning"
    META_LEARNING = "meta_learning"


@dataclass
class HistoryEntry:
    timestamp: float
    iteration: int
    phase: str
    role: LLMRole
    individual_id: str
    content: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp,
            'iteration': self.iteration, 
            'phase': self.phase,
            'role': self.role.value,
            'individual_id': self.individual_id,
            'content': self.content
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HistoryEntry':
        return cls(
            timestamp=data['timestamp'],
            iteration=data['iteration'],
            phase=data['phase'], 
            role=LLMRole(data['role']),
            individual_id=data['individual_id'],
            content=data['content']
        )


class TokenBudget:

    def __init__(self, total_limit: int = 100000):
        self.total_limit = total_limit
        self.role_budgets = {
            LLMRole.PROBLEM_ANALYSIS: int(0.05 * total_limit),
            LLMRole.SYSTEM_GENERATION: int(0.25 * total_limit),
            LLMRole.ERROR_REPAIR: int(0.20 * total_limit),
            LLMRole.E_LEARNING: int(0.15 * total_limit),
            LLMRole.META_LEARNING: int(0.05 * total_limit)
        }

    def get_budget(self, role: LLMRole) -> int:
        return self.role_budgets.get(role, int(0.1 * self.total_limit))

    def adjust_budget(self, role: LLMRole, new_budget: int):
        self.role_budgets[role] = min(new_budget, self.total_limit // 2)


class RoleSpecificHistoryManager:

    def __init__(self, thoughtbase_dir: str):
        self.thoughtbase_dir = Path(thoughtbase_dir)
        self.thoughtbase_dir.mkdir(exist_ok=True)

        self.role_files = {
            role: self.thoughtbase_dir / f"role_{role.value}_history.jsonl"
            for role in LLMRole
        }

        self.token_budget = TokenBudget()

        self._cache = {}
        self._cache_size_limit = 1000
        
    
    def record_entry(self, role: LLMRole, iteration: int, phase: str,
                    individual_id: str, content: Dict[str, Any]):
        entry = HistoryEntry(
            timestamp=time.time(),
            iteration=iteration,
            phase=phase,
            role=role,
            individual_id=individual_id,
            content=self._sanitize_content(content)
        )

        role_file = self.role_files[role]
        try:
            with open(role_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + '\n')
        except Exception as e:
            logger.error(f"Failed to write {role.value} history: {e}")

        self._update_cache(role, entry)
        
        logger.debug(f"Recorded {role.value} entry: iter={iteration} id={individual_id}")
    
    def get_context_for_role(self, role: LLMRole, current_iteration: int = None,
                            max_entries: int = None) -> str:
        try:
            token_budget = self.token_budget.get_budget(role)

            entries = self._load_role_entries(role, current_iteration, max_entries)

            if not entries:
                return self._get_default_context(role)

            context = self._build_role_specific_context(role, entries, token_budget)
            
            logger.info(f"Generated context for {role.value}: {len(context)} chars, "
                       f"budget: {token_budget}, entries: {len(entries)}")
            
            return context
            
        except Exception as e:
            logger.error(f"Failed to get context for {role.value}: {e}")
            return self._get_default_context(role)

    def get_entries_for_role(self, role: LLMRole, current_iteration: int = None,
                            max_entries: int = None) -> List[HistoryEntry]:
        return self._load_role_entries(role, current_iteration, max_entries)

    def _load_role_entries(self, role: LLMRole, current_iteration: int = None,
                          max_entries: int = None) -> List[HistoryEntry]:
        role_file = self.role_files[role]

        if not role_file.exists():
            return []

        entries = []
        try:
            with open(role_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entry_data = json.loads(line)
                        entry = HistoryEntry.from_dict(entry_data)

                        if current_iteration is None or entry.iteration <= current_iteration:
                            entries.append(entry)
        except Exception as e:
            logger.error(f"Failed to load {role.value} entries: {e}")
            return []

        entries.sort(key=lambda x: x.timestamp, reverse=True)

        if max_entries:
            entries = entries[:max_entries]
        
        return entries
    
    def _build_role_specific_context(self, role: LLMRole, entries: List[HistoryEntry],
                                   token_budget: int) -> str:
        if role == LLMRole.PROBLEM_ANALYSIS:
            return self._build_problem_analysis_context(entries, token_budget)
        
        elif role == LLMRole.SYSTEM_GENERATION:
            return self._build_system_generation_context(entries, token_budget)
        
        elif role == LLMRole.ERROR_REPAIR:
            return self._build_error_repair_context(entries, token_budget)
        
        elif role == LLMRole.E_LEARNING:
            return self._build_e_learning_context(entries, token_budget)

        elif role == LLMRole.META_LEARNING:
            return self._build_meta_learning_context(entries, token_budget)
        
        else:
            return self._build_generic_context(entries, token_budget)
    
    def _build_problem_analysis_context(self, entries: List[HistoryEntry], budget: int) -> str:
        context_parts = ["[Problem Analysis History]"]
        current_length = len(context_parts[0])

        for entry in entries[:5]:
            content = entry.content
            analysis_text = content.get('analysis', '')
            problem_type = content.get('problem_type', 'unknown')
            
            part = f"\nIteration {entry.iteration}: {problem_type}\nAnalysis: {analysis_text[:200]}..."
            
            if current_length + len(part) > budget:
                break
            
            context_parts.append(part)
            current_length += len(part)
        
        return '\n'.join(context_parts)
    
    def _build_system_generation_context(self, entries: List[HistoryEntry], budget: int) -> str:
        context_parts = ["[Recent Algorithm Generation History]"]
        current_length = len(context_parts[0])

        successful_entries = [e for e in entries if e.content.get('exec_success', False)][:10]
        failed_entries = [e for e in entries if not e.content.get('exec_success', False)][:5]

        context_parts.append("\n=== Successful Algorithms ===")
        for entry in successful_entries:
            content = entry.content
            obj_value = content.get('obj', 'unknown')
            thought = content.get('thought', 'No thought recorded')

            part = f"\nIter {entry.iteration} ID {entry.individual_id}: obj={obj_value}\n"
            part += f"Strategy: {thought[:150]}..."

            if current_length + len(part) > budget * 0.7:
                break

            context_parts.append(part)
            current_length += len(part)

        if failed_entries and current_length < budget * 0.8:
            context_parts.append("\n=== Common Failure Patterns ===")
            for entry in failed_entries[:3]:
                error = entry.content.get('error', 'Unknown error')
                part = f"\nIter {entry.iteration}: {error[:100]}..."

                if current_length + len(part) > budget:
                    break

                context_parts.append(part)
                current_length += len(part)
        
        return '\n'.join(context_parts)
    
    def _build_error_repair_context(self, entries: List[HistoryEntry], budget: int) -> str:
        context_parts = ["[Error Patterns & Successful Repairs]"]
        current_length = len(context_parts[0])

        error_patterns = {}
        repair_success = []

        for entry in entries:
            content = entry.content
            error_type = content.get('error_type', 'unknown')

            if content.get('repair_success', False):
                repair_success.append(entry)
            else:
                if error_type not in error_patterns:
                    error_patterns[error_type] = []
                error_patterns[error_type].append(entry)
        
        context_parts.append("\n=== Successful Repairs ===")
        for entry in repair_success[:5]:
            content = entry.content
            original_error = content.get('original_error', 'Unknown')
            repair_method = content.get('repair_method', 'Unknown')

            part = f"\nIter {entry.iteration}: Fixed '{original_error[:50]}...'\n"
            part += f"Method: {repair_method[:100]}..."

            if current_length + len(part) > budget * 0.6:
                break

            context_parts.append(part)
            current_length += len(part)

        context_parts.append("\n=== Common Error Patterns ===")
        for error_type, error_entries in list(error_patterns.items())[:3]:
            if current_length > budget * 0.9:
                break

            part = f"\n{error_type}: {len(error_entries)} occurrences"
            latest_error = error_entries[0].content.get('error_message', 'No message')
            part += f"\nLatest: {latest_error[:80]}..."

            if current_length + len(part) <= budget:
                context_parts.append(part)
                current_length += len(part)
        
        return '\n'.join(context_parts)
    
    def _build_e_learning_context(self, entries: List[HistoryEntry], budget: int) -> str:
        context_parts = ["[Successful Experiences & Lessons]"]
        current_length = len(context_parts[0])

        success_entries = [e for e in entries if e.content.get('obj', float('inf')) != float('inf')]
        success_entries.sort(key=lambda x: x.content.get('obj', float('inf')))
        
        context_parts.append("\n=== Best Performing Algorithms ===")
        for entry in success_entries[:8]:
            content = entry.content
            obj_value = content.get('obj', 'unknown')
            hv_value = content.get('hv', 'unknown')
            ops_summary = content.get('ops', 'unknown operators')
            lesson = content.get('lesson', 'No lesson recorded')
            
            part = f"\nIter {entry.iteration} ID {entry.individual_id}: "
            part += f"obj={obj_value} HV={hv_value}\n"
            part += f"Operators: {ops_summary}\n"
            part += f"Lesson: {lesson[:120]}..."
            
            if current_length + len(part) > budget:
                break
                
            context_parts.append(part)
            current_length += len(part)
        
        return '\n'.join(context_parts)
    
    def _build_meta_learning_context(self, entries: List[HistoryEntry], budget: int) -> str:
        context_parts = ["[Meta-Learning Insights]"]
        current_length = len(context_parts[0])

        recent_entries = entries[:20]

        if recent_entries:
            valid_objs = [e.content.get('obj') for e in recent_entries
                         if e.content.get('obj') is not None and
                         e.content.get('obj') != float('inf')]

            if valid_objs:
                avg_performance = sum(valid_objs) / len(valid_objs)
                best_performance = min(valid_objs)

                context_parts.append(f"\n=== Performance Trends ===")
                context_parts.append(f"Recent average obj: {avg_performance:.6f}")
                context_parts.append(f"Recent best obj: {best_performance:.6f}")

            context_parts.append(f"\n=== Successful Patterns (Last 20 generations) ===")
            success_patterns = {}

            for entry in recent_entries:
                content = entry.content
                if content.get('obj', float('inf')) != float('inf'):
                    ops = content.get('ops', 'unknown')
                    if ops not in success_patterns:
                        success_patterns[ops] = 0
                    success_patterns[ops] += 1

            sorted_patterns = sorted(success_patterns.items(), key=lambda x: x[1], reverse=True)
            for pattern, count in sorted_patterns[:5]:
                part = f"\n{pattern}: {count} successes"
                if current_length + len(part) <= budget:
                    context_parts.append(part)
                    current_length += len(part)
        
        return '\n'.join(context_parts)
    
    def _build_generic_context(self, entries: List[HistoryEntry], budget: int) -> str:
        context_parts = ["[Historical Context]"]
        current_length = len(context_parts[0])

        for entry in entries[:10]:
            content = entry.content
            summary = str(content)[:100] + "..." if len(str(content)) > 100 else str(content)

            part = f"\nIter {entry.iteration} ID {entry.individual_id}: {summary}"

            if current_length + len(part) > budget:
                break

            context_parts.append(part)
            current_length += len(part)

        return '\n'.join(context_parts)

    def _get_default_context(self, role: LLMRole) -> str:
        defaults = {
            LLMRole.PROBLEM_ANALYSIS: "No previous problem analysis available.",
            LLMRole.SYSTEM_GENERATION: "No previous algorithm generation history available.",
            LLMRole.ERROR_REPAIR: "No previous error repair records available.",
            LLMRole.E_LEARNING: "No previous learning experiences available.",
            LLMRole.META_LEARNING: "No previous meta-learning insights available."
        }
        return defaults.get(role, "No historical context available.")
    
    def _sanitize_content(self, content: Any) -> Dict[str, Any]:
        if content is None or isinstance(content, (str, int, float, bool)):
            return {'data': content}

        elif isinstance(content, dict):
            return {key: self._sanitize_value(value) for key, value in content.items()}

        elif isinstance(content, (list, tuple)):
            return {'list_data': [self._sanitize_value(item) for item in content]}

        else:
            return {'data': str(content)}

    def _sanitize_value(self, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        
        elif isinstance(value, dict):
            return {k: self._sanitize_value(v) for k, v in value.items()}
        
        elif isinstance(value, (list, tuple)):
            return [self._sanitize_value(item) for item in value]
        
        elif hasattr(value, 'message') and hasattr(value.message, 'content'):
            return str(value.message.content)
        
        elif hasattr(value, 'content'):
            return str(value.content)
        
        else:
            try:
                return str(value)
            except Exception:
                return f"<non-serializable object of type {type(value).__name__}>"
    
    def _update_cache(self, role: LLMRole, entry: HistoryEntry):
        if role not in self._cache:
            self._cache[role] = []

        self._cache[role].append(entry)

        if len(self._cache[role]) > self._cache_size_limit:
            self._cache[role] = self._cache[role][-self._cache_size_limit:]

    def cleanup_old_entries(self, days_to_keep: int = 30):
        cutoff_time = time.time() - (days_to_keep * 24 * 3600)

        for role, role_file in self.role_files.items():
            if not role_file.exists():
                continue

            try:
                entries = []
                entries = []
                with open(role_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            entry_data = json.loads(line)
                            if entry_data['timestamp'] >= cutoff_time:
                                entries.append(entry_data)

                with open(role_file, 'w', encoding='utf-8') as f:
                    for entry_data in entries:
                        f.write(json.dumps(entry_data, ensure_ascii=False) + '\n')
                
                logger.info(f"Cleaned {role.value} history: kept {len(entries)} entries")
                
            except Exception as e:
                logger.error(f"Failed to cleanup {role.value} history: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        stats = {}

        for role, role_file in self.role_files.items():
            role_stats = {
                'total_entries': 0,
                'file_size_kb': 0,
                'latest_timestamp': 0,
                'earliest_timestamp': float('inf')
            }

            if role_file.exists():
                try:
                    role_stats['file_size_kb'] = role_file.stat().st_size / 1024

                    with open(role_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                role_stats['total_entries'] += 1
                                entry_data = json.loads(line)
                                timestamp = entry_data['timestamp']
                                role_stats['latest_timestamp'] = max(role_stats['latest_timestamp'], timestamp)
                                role_stats['earliest_timestamp'] = min(role_stats['earliest_timestamp'], timestamp)

                except Exception as e:
                    logger.error(f"Failed to get stats for {role.value}: {e}")

            if role_stats['earliest_timestamp'] == float('inf'):
                role_stats['earliest_timestamp'] = 0

            stats[role.value] = role_stats

        return stats


def create_role_manager(thoughtbase_dir: str) -> RoleSpecificHistoryManager:
    return RoleSpecificHistoryManager(thoughtbase_dir)


def record_problem_analysis(manager: RoleSpecificHistoryManager, iteration: int,
                           problem_analysis: str, problem_type: str):
    manager.record_entry(
        role=LLMRole.PROBLEM_ANALYSIS,
        iteration=iteration,
        phase="initialization",
        individual_id="problem_analysis",
        content={
            'analysis': problem_analysis,
            'problem_type': problem_type
        }
    )


def record_generation_result(manager: RoleSpecificHistoryManager, iteration: int,
                           individual_id: str, code: str, thought: str,
                           exec_success: bool, obj_value: float = None):
    manager.record_entry(
        role=LLMRole.SYSTEM_GENERATION,
        iteration=iteration,
        phase="generation",
        individual_id=individual_id,
        content={
            'code_snippet': code[:200] + "..." if len(code) > 200 else code,
            'thought': thought,
            'exec_success': exec_success,
            'obj': obj_value
        }
    )


def record_error_repair(manager: RoleSpecificHistoryManager, iteration: int,
                       individual_id: str, original_error: str, repair_method: str,
                       repair_success: bool, error_type: str = "unknown"):
    manager.record_entry(
        role=LLMRole.ERROR_REPAIR,
        iteration=iteration,
        phase="repair",
        individual_id=individual_id,
        content={
            'original_error': original_error,
            'repair_method': repair_method,
            'repair_success': repair_success,
            'error_type': error_type,
            'error_message': original_error
        }
    )


def record_learning_experience(manager: RoleSpecificHistoryManager, iteration: int,
                              individual_id: str, obj_value: float, hv_value: float,
                              ops_summary: str, lesson: str):
    manager.record_entry(
        role=LLMRole.E_LEARNING,
        iteration=iteration,
        phase="learning",
        individual_id=individual_id,
        content={
            'obj': obj_value,
            'hv': hv_value,
            'ops': ops_summary,
            'lesson': lesson
        }
    )


def get_context_for_llm_role(manager: RoleSpecificHistoryManager, role_name: str,
                            current_iteration: int = None) -> str:
    try:
        role_mapping = {
            'problem_role': LLMRole.PROBLEM_ANALYSIS,
            'system_role': LLMRole.SYSTEM_GENERATION,
            'error_role': LLMRole.ERROR_REPAIR,
            'e_learning_role': LLMRole.E_LEARNING,
            'meta_learning_role': LLMRole.META_LEARNING
        }

        role = role_mapping.get(role_name)
        if role is None:
            logger.warning(f"Unknown role name: {role_name}")
            return "No context available for unknown role."

        return manager.get_context_for_role(role, current_iteration)

    except Exception as e:
        logger.error(f"Failed to get context for role {role_name}: {e}")
        return "Failed to load historical context."
