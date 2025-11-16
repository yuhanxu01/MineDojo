"""
规划能力评估指标

评估智能体在长时间跨度任务中的规划能力
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, deque


class PlanningMetrics:
    """规划能力评估指标计算器"""

    def __init__(self):
        self.task_goals = []                    # 任务目标列表
        self.goal_completion_times = {}         # 目标完成时间
        self.subgoals_attempted = []            # 尝试的子目标
        self.plan_changes = []                  # 规划变更记录
        self.action_sequence = []               # 动作序列
        self.step_count = 0

        # Tech tree相关
        self.tech_tree_progress = defaultdict(list)  # 技术树进度
        self.dependency_violations = 0          # 依赖违反次数

    def set_task_goal(self, goal: str, optimal_steps: Optional[int] = None):
        """
        设置任务目标

        Args:
            goal: 目标描述
            optimal_steps: 理论最优步数 (可选)
        """
        self.task_goals.append({
            'goal': goal,
            'start_step': self.step_count,
            'optimal_steps': optimal_steps,
            'completed': False,
        })

    def update(self, action: Dict, obs: Dict, info: Dict, subgoal: Optional[str] = None):
        """
        更新规划统计

        Args:
            action: 执行的动作
            obs: 观察
            info: 附加信息
            subgoal: 当前子目标 (可选)
        """
        self.step_count += 1
        self.action_sequence.append(action)

        # 记录子目标
        if subgoal:
            if not self.subgoals_attempted or self.subgoals_attempted[-1] != subgoal:
                self.subgoals_attempted.append(subgoal)

        # 检查目标完成
        self._check_goal_completion(obs, info)

        # 更新tech tree进度
        self._update_tech_tree_progress(obs, info)

    def mark_plan_change(self, reason: str):
        """
        标记规划变更 (重规划)

        Args:
            reason: 变更原因
        """
        self.plan_changes.append({
            'step': self.step_count,
            'reason': reason,
        })

    def _check_goal_completion(self, obs: Dict, info: Dict):
        """检查目标是否完成"""
        for goal_info in self.task_goals:
            if goal_info['completed']:
                continue

            # 简单的目标检查 (可根据具体任务扩展)
            goal = goal_info['goal']

            # 检查物品获取目标
            if 'obtain' in goal.lower() or 'get' in goal.lower():
                target_item = self._extract_item_from_goal(goal)
                if self._has_item(obs, target_item):
                    goal_info['completed'] = True
                    goal_info['completion_step'] = self.step_count
                    self.goal_completion_times[goal] = self.step_count - goal_info['start_step']

    def _extract_item_from_goal(self, goal: str) -> str:
        """从目标描述中提取物品名称"""
        # 简化版本,实际可用NLP方法
        words = goal.lower().split()
        # 查找常见物品名
        common_items = ['diamond', 'iron', 'wood', 'stone', 'pickaxe', 'sword', 'axe']
        for item in common_items:
            if item in words:
                return item
        return words[-1] if words else ''

    def _has_item(self, obs: Dict, item_name: str) -> bool:
        """检查是否拥有指定物品"""
        inventory = obs.get('inventory', [])
        for item in inventory:
            if isinstance(item, dict):
                name = item.get('name', '').lower()
                if item_name.lower() in name:
                    return True
        return False

    def _update_tech_tree_progress(self, obs: Dict, info: Dict):
        """更新技术树进度"""
        # 技术树层级: 木 -> 石 -> 铁 -> 钻石
        tech_levels = {
            'wooden': 1,
            'stone': 2,
            'iron': 3,
            'diamond': 4,
        }

        inventory = obs.get('inventory', [])
        for item in inventory:
            if isinstance(item, dict):
                item_name = item.get('name', '').lower()
                for material, level in tech_levels.items():
                    if material in item_name:
                        self.tech_tree_progress[material].append(self.step_count)

                        # 检查依赖违反 (例如:获得钻石工具前没有铁工具)
                        if level > 2 and not self.tech_tree_progress.get('iron'):
                            self.dependency_violations += 1

    def compute_goal_metrics(self) -> Dict[str, float]:
        """
        计算目标完成指标

        Returns:
            goal_metrics: 目标相关指标
        """
        completed_goals = [g for g in self.task_goals if g['completed']]
        completion_times = list(self.goal_completion_times.values())

        return {
            'goal_completion_rate': len(completed_goals) / len(self.task_goals) if self.task_goals else 0.0,
            'goals_attempted': len(self.task_goals),
            'goals_completed': len(completed_goals),
            'average_steps_to_goal': np.mean(completion_times) if completion_times else 0.0,
            'min_steps_to_goal': np.min(completion_times) if completion_times else 0.0,
            'max_steps_to_goal': np.max(completion_times) if completion_times else 0.0,
        }

    def compute_planning_efficiency(self) -> Dict[str, float]:
        """
        计算规划效率指标

        Returns:
            efficiency_metrics: 效率指标
        """
        # 计算规划效率 (实际步数 / 理论最优步数)
        efficiency_ratios = []
        for goal_info in self.task_goals:
            if goal_info['completed'] and goal_info.get('optimal_steps'):
                actual_steps = self.goal_completion_times[goal_info['goal']]
                optimal_steps = goal_info['optimal_steps']
                efficiency_ratios.append(optimal_steps / actual_steps)

        return {
            'plan_efficiency': np.mean(efficiency_ratios) if efficiency_ratios else 0.0,
            'plan_replanning_frequency': len(self.plan_changes) / self.step_count if self.step_count > 0 else 0.0,
            'subgoal_decomposition_depth': len(self.subgoals_attempted),
            'average_actions_per_subgoal': self.step_count / len(self.subgoals_attempted) if self.subgoals_attempted else 0.0,
        }

    def compute_tech_tree_metrics(self) -> Dict[str, float]:
        """
        计算技术树进度指标

        Returns:
            tech_tree_metrics: 技术树相关指标
        """
        # 技术树路径完成度
        tech_levels_completed = len([k for k, v in self.tech_tree_progress.items() if v])

        return {
            'tech_tree_levels_completed': tech_levels_completed,
            'tech_tree_completion_ratio': tech_levels_completed / 4.0,  # 4个主要层级
            'dependency_violations': self.dependency_violations,
            'wooden_tool_time': self.tech_tree_progress.get('wooden', [0])[0] if self.tech_tree_progress.get('wooden') else None,
            'stone_tool_time': self.tech_tree_progress.get('stone', [0])[0] if self.tech_tree_progress.get('stone') else None,
            'iron_tool_time': self.tech_tree_progress.get('iron', [0])[0] if self.tech_tree_progress.get('iron') else None,
            'diamond_tool_time': self.tech_tree_progress.get('diamond', [0])[0] if self.tech_tree_progress.get('diamond') else None,
        }

    def compute_all_metrics(self) -> Dict[str, float]:
        """
        计算所有规划指标

        Returns:
            all_metrics: 完整指标字典
        """
        metrics = {}
        metrics.update(self.compute_goal_metrics())
        metrics.update(self.compute_planning_efficiency())
        metrics.update(self.compute_tech_tree_metrics())

        # 添加综合规划得分
        metrics['planning_score'] = self._compute_composite_score(metrics)

        return metrics

    def _compute_composite_score(self, metrics: Dict[str, float]) -> float:
        """计算综合规划得分"""
        completion_score = metrics.get('goal_completion_rate', 0) * 10
        efficiency_score = metrics.get('plan_efficiency', 0) * 10
        tech_tree_score = metrics.get('tech_tree_completion_ratio', 0) * 10

        return (completion_score + efficiency_score + tech_tree_score) / 3

    def reset(self):
        """重置所有统计"""
        self.task_goals.clear()
        self.goal_completion_times.clear()
        self.subgoals_attempted.clear()
        self.plan_changes.clear()
        self.action_sequence.clear()
        self.tech_tree_progress.clear()
        self.dependency_violations = 0
        self.step_count = 0

    def get_summary(self) -> str:
        """
        获取规划统计摘要

        Returns:
            summary: 可读的摘要字符串
        """
        metrics = self.compute_all_metrics()

        summary = f"""
========== 规划能力评估报告 ==========
步数: {self.step_count}

【目标完成】
  - 尝试目标数: {metrics['goals_attempted']}
  - 完成目标数: {metrics['goals_completed']}
  - 完成率: {metrics['goal_completion_rate']*100:.1f}%
  - 平均完成步数: {metrics['average_steps_to_goal']:.0f}

【规划效率】
  - 规划效率: {metrics['plan_efficiency']*100:.1f}%
  - 重规划频率: {metrics['plan_replanning_frequency']:.4f}
  - 子目标分解深度: {metrics['subgoal_decomposition_depth']}

【技术树进度】
  - 完成层级: {metrics['tech_tree_levels_completed']}/4
  - 完成度: {metrics['tech_tree_completion_ratio']*100:.1f}%
  - 依赖违反: {metrics['dependency_violations']}次

【综合得分】
  - 规划总分: {metrics['planning_score']:.2f}/10.0
========================================
        """
        return summary


class PlanTracer:
    """规划轨迹追踪器 (用于分析规划决策过程)"""

    def __init__(self, max_history: int = 1000):
        self.max_history = max_history
        self.plan_history = deque(maxlen=max_history)  # (step, plan, reason)

    def log_plan(self, step: int, plan: List[str], reason: str = ""):
        """
        记录规划

        Args:
            step: 当前步数
            plan: 规划的动作序列或子目标序列
            reason: 规划原因
        """
        self.plan_history.append({
            'step': step,
            'plan': plan.copy() if isinstance(plan, list) else plan,
            'reason': reason,
        })

    def get_plan_at_step(self, step: int) -> Optional[Dict]:
        """获取指定步数的规划"""
        for plan_entry in reversed(self.plan_history):
            if plan_entry['step'] <= step:
                return plan_entry
        return None

    def analyze_plan_stability(self) -> Dict[str, float]:
        """
        分析规划稳定性

        Returns:
            stability_metrics: 稳定性指标
        """
        if len(self.plan_history) < 2:
            return {'plan_stability': 1.0, 'average_plan_length': 0}

        # 计算连续规划的相似度
        similarities = []
        plan_lengths = []

        for i in range(1, len(self.plan_history)):
            prev_plan = self.plan_history[i-1]['plan']
            curr_plan = self.plan_history[i]['plan']

            if isinstance(prev_plan, list) and isinstance(curr_plan, list):
                plan_lengths.append(len(curr_plan))
                # 计算Jaccard相似度
                prev_set = set(prev_plan)
                curr_set = set(curr_plan)
                if prev_set or curr_set:
                    similarity = len(prev_set & curr_set) / len(prev_set | curr_set)
                    similarities.append(similarity)

        return {
            'plan_stability': np.mean(similarities) if similarities else 1.0,
            'average_plan_length': np.mean(plan_lengths) if plan_lengths else 0,
            'plan_change_frequency': len(self.plan_history) / (self.plan_history[-1]['step'] - self.plan_history[0]['step'] + 1) if len(self.plan_history) > 1 else 0,
        }

    def reset(self):
        """重置规划历史"""
        self.plan_history.clear()
