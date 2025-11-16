"""
记忆能力评估指标

评估智能体的工作记忆、情景记忆和长期记忆能力
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque, defaultdict


class MemoryMetrics:
    """记忆能力评估指标计算器"""

    def __init__(self, working_memory_window: int = 100):
        self.working_memory_window = working_memory_window

        # 工作记忆 (短期)
        self.recent_observations = deque(maxlen=working_memory_window)
        self.tracked_items = set()  # 当前追踪的物品

        # 情景记忆 (中期)
        self.episodic_events = []   # 重要事件记录
        self.location_memory = {}   # 位置记忆 (地点 -> 事件)

        # 长期记忆 (语义知识)
        self.learned_recipes = set()       # 学会的配方
        self.learned_behaviors = {}        # 学会的行为模式
        self.entity_knowledge = defaultdict(dict)  # 实体知识

        # 记忆召回测试
        self.recall_tests = []      # 记忆召回测试结果

        self.step_count = 0

    def update(self, obs: Dict, action: Dict, info: Dict):
        """
        更新记忆统计

        Args:
            obs: 观察
            action: 动作
            info: 附加信息
        """
        self.step_count += 1

        # 更新工作记忆
        self.recent_observations.append({
            'step': self.step_count,
            'obs': obs,
            'action': action,
        })

        # 更新追踪物品
        inventory = obs.get('inventory', [])
        current_items = set()
        for item in inventory:
            if isinstance(item, dict):
                item_name = item.get('name', '')
                if item_name:
                    current_items.add(item_name)
        self.tracked_items = current_items

        # 检测重要事件并记录到情景记忆
        self._detect_and_record_events(obs, action, info)

        # 更新位置记忆
        location = obs.get('location', {})
        location_key = (int(location.get('x', 0) // 16), int(location.get('z', 0) // 16))
        if location_key not in self.location_memory:
            self.location_memory[location_key] = {
                'first_visit': self.step_count,
                'visit_count': 0,
                'events': [],
            }
        self.location_memory[location_key]['visit_count'] += 1

        # 学习配方 (如果有crafting动作)
        if action.get('craft') or action.get('craft_with_table'):
            self._record_recipe(action, obs)

    def _detect_and_record_events(self, obs: Dict, action: Dict, info: Dict):
        """检测并记录重要事件"""
        events = []

        # 检测物品获得
        if self.step_count > 1 and hasattr(self, '_prev_inventory'):
            prev_items = self._prev_inventory
            curr_items = self.tracked_items
            new_items = curr_items - prev_items
            if new_items:
                events.append({
                    'type': 'item_acquired',
                    'items': list(new_items),
                    'step': self.step_count,
                })

        # 检测死亡事件
        if 'life_stats' in obs:
            health = obs['life_stats'].get('health', 20)
            if health <= 0:
                events.append({
                    'type': 'death',
                    'step': self.step_count,
                    'cause': obs.get('damage_source', 'unknown'),
                })

        # 检测成就解锁 (如果有统计信息)
        # ... 可扩展更多事件类型

        # 记录事件
        for event in events:
            self.episodic_events.append(event)

            # 关联到位置记忆
            location = obs.get('location', {})
            location_key = (int(location.get('x', 0) // 16), int(location.get('z', 0) // 16))
            if location_key in self.location_memory:
                self.location_memory[location_key]['events'].append(event)

        # 保存当前inventory用于下次比较
        self._prev_inventory = self.tracked_items.copy()

    def _record_recipe(self, action: Dict, obs: Dict):
        """记录使用的配方"""
        craft_action = action.get('craft') or action.get('craft_with_table')
        if craft_action:
            # 简化版本,实际需要从动作ID映射到物品名
            recipe_id = f"recipe_{craft_action}"
            self.learned_recipes.add(recipe_id)

    def add_recall_test(self, query: str, correct_answer: Any, agent_answer: Any):
        """
        添加记忆召回测试结果

        Args:
            query: 查询 (例如: "你在步骤100时的位置是什么?")
            correct_answer: 正确答案
            agent_answer: 智能体回答
        """
        is_correct = (agent_answer == correct_answer)
        self.recall_tests.append({
            'query': query,
            'correct': is_correct,
            'step': self.step_count,
        })

    def compute_working_memory_metrics(self) -> Dict[str, float]:
        """
        计算工作记忆指标

        Returns:
            working_memory_metrics: 工作记忆相关指标
        """
        return {
            'working_memory_capacity': len(self.tracked_items),
            'working_memory_window_size': len(self.recent_observations),
            'items_tracked': len(self.tracked_items),
        }

    def compute_episodic_memory_metrics(self) -> Dict[str, float]:
        """
        计算情景记忆指标

        Returns:
            episodic_memory_metrics: 情景记忆相关指标
        """
        # 记忆召回准确率
        if self.recall_tests:
            recall_accuracy = sum(1 for t in self.recall_tests if t['correct']) / len(self.recall_tests)
        else:
            recall_accuracy = 0.0

        # 事件记录数量
        event_types = defaultdict(int)
        for event in self.episodic_events:
            event_types[event['type']] += 1

        return {
            'episodic_memory_recall_accuracy': recall_accuracy,
            'episodic_events_recorded': len(self.episodic_events),
            'unique_event_types': len(event_types),
            'locations_remembered': len(self.location_memory),
            'recall_tests_taken': len(self.recall_tests),
        }

    def compute_long_term_memory_metrics(self) -> Dict[str, float]:
        """
        计算长期记忆指标

        Returns:
            long_term_memory_metrics: 长期记忆相关指标
        """
        # 计算最长依赖步数 (从最早的记忆到现在)
        if self.episodic_events:
            earliest_event = min(e['step'] for e in self.episodic_events)
            long_term_dependency_steps = self.step_count - earliest_event
        else:
            long_term_dependency_steps = 0

        return {
            'learned_recipes_count': len(self.learned_recipes),
            'learned_behaviors_count': len(self.learned_behaviors),
            'entity_knowledge_count': len(self.entity_knowledge),
            'long_term_dependency_steps': long_term_dependency_steps,
        }

    def compute_all_metrics(self) -> Dict[str, float]:
        """
        计算所有记忆指标

        Returns:
            all_metrics: 完整指标字典
        """
        metrics = {}
        metrics.update(self.compute_working_memory_metrics())
        metrics.update(self.compute_episodic_memory_metrics())
        metrics.update(self.compute_long_term_memory_metrics())

        # 添加综合记忆得分
        metrics['memory_score'] = self._compute_composite_score(metrics)

        return metrics

    def _compute_composite_score(self, metrics: Dict[str, float]) -> float:
        """计算综合记忆得分"""
        # 工作记忆得分
        working_score = min(metrics.get('working_memory_capacity', 0) / 10, 10)

        # 情景记忆得分
        episodic_score = metrics.get('episodic_memory_recall_accuracy', 0) * 10

        # 长期记忆得分
        long_term_score = min(metrics.get('long_term_dependency_steps', 0) / 1000, 10)

        return (working_score + episodic_score + long_term_score) / 3

    def query_working_memory(self, steps_back: int = 10) -> List[Dict]:
        """
        查询工作记忆

        Args:
            steps_back: 查询最近N步

        Returns:
            recent_memories: 最近的观察记录
        """
        return list(self.recent_observations)[-steps_back:]

    def query_episodic_memory(self, event_type: Optional[str] = None,
                              location: Optional[Tuple[int, int]] = None) -> List[Dict]:
        """
        查询情景记忆

        Args:
            event_type: 事件类型过滤 (可选)
            location: 位置过滤 (可选)

        Returns:
            matching_events: 匹配的事件列表
        """
        events = self.episodic_events

        if event_type:
            events = [e for e in events if e['type'] == event_type]

        if location:
            if location in self.location_memory:
                location_events = self.location_memory[location]['events']
                events = [e for e in events if e in location_events]

        return events

    def query_location_memory(self, location: Tuple[int, int]) -> Optional[Dict]:
        """
        查询位置记忆

        Args:
            location: 位置坐标 (chunk坐标)

        Returns:
            location_info: 位置信息,如果没有访问过则返回None
        """
        return self.location_memory.get(location)

    def reset(self):
        """重置所有记忆"""
        self.recent_observations.clear()
        self.tracked_items.clear()
        self.episodic_events.clear()
        self.location_memory.clear()
        self.learned_recipes.clear()
        self.learned_behaviors.clear()
        self.entity_knowledge.clear()
        self.recall_tests.clear()
        self.step_count = 0

    def get_summary(self) -> str:
        """
        获取记忆统计摘要

        Returns:
            summary: 可读的摘要字符串
        """
        metrics = self.compute_all_metrics()

        summary = f"""
========== 记忆能力评估报告 ==========
步数: {self.step_count}

【工作记忆】
  - 记忆容量: {metrics['working_memory_capacity']} 项
  - 追踪物品数: {metrics['items_tracked']}
  - 记忆窗口: {metrics['working_memory_window_size']} 步

【情景记忆】
  - 记录事件数: {metrics['episodic_events_recorded']}
  - 事件类型数: {metrics['unique_event_types']}
  - 记住位置数: {metrics['locations_remembered']}
  - 召回准确率: {metrics['episodic_memory_recall_accuracy']*100:.1f}%

【长期记忆】
  - 学会配方数: {metrics['learned_recipes_count']}
  - 学会行为数: {metrics['learned_behaviors_count']}
  - 长期依赖跨度: {metrics['long_term_dependency_steps']} 步

【综合得分】
  - 记忆总分: {metrics['memory_score']:.2f}/10.0
========================================
        """
        return summary


class MemoryRetrievalAnalyzer:
    """记忆检索分析器 (用于分析记忆检索效率)"""

    def __init__(self):
        self.retrieval_logs = []  # (query, retrieval_time, results_count)

    def log_retrieval(self, query: str, retrieval_time: float, results_count: int):
        """
        记录一次记忆检索

        Args:
            query: 查询内容
            retrieval_time: 检索耗时 (秒)
            results_count: 检索结果数量
        """
        self.retrieval_logs.append({
            'query': query,
            'time': retrieval_time,
            'count': results_count,
        })

    def get_statistics(self) -> Dict[str, float]:
        """
        获取检索统计

        Returns:
            stats: 检索效率统计
        """
        if not self.retrieval_logs:
            return {
                'average_retrieval_time': 0.0,
                'total_retrievals': 0,
                'average_results_count': 0.0,
            }

        times = [log['time'] for log in self.retrieval_logs]
        counts = [log['count'] for log in self.retrieval_logs]

        return {
            'average_retrieval_time': np.mean(times),
            'max_retrieval_time': np.max(times),
            'min_retrieval_time': np.min(times),
            'total_retrievals': len(self.retrieval_logs),
            'average_results_count': np.mean(counts),
        }

    def reset(self):
        """重置检索日志"""
        self.retrieval_logs.clear()
