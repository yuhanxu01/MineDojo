"""
适应能力评估指标

评估智能体快速适应新任务、新物品、新环境的能力
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict


class AdaptationMetrics:
    """适应能力评估指标计算器"""

    def __init__(self):
        # Zero-shot性能
        self.novel_tasks = {}           # {task_id: performance}
        self.novel_items_encountered = set()
        self.novel_item_usage = defaultdict(list)  # {item: [success, fail, ...]}

        # Few-shot学习
        self.adaptation_curves = {}     # {task_id: [performance_at_attempt_k]}

        # 迁移学习
        self.source_task_performance = {}
        self.target_task_performance = {}

        # 泛化能力
        self.cross_biome_performance = defaultdict(list)
        self.cross_task_type_performance = defaultdict(list)

        self.step_count = 0

    def record_novel_task_performance(self, task_id: str, success: bool,
                                      is_novel: bool = True):
        """
        记录新任务性能

        Args:
            task_id: 任务ID
            success: 是否成功
            is_novel: 是否是新任务 (训练时未见过)
        """
        if is_novel:
            if task_id not in self.novel_tasks:
                self.novel_tasks[task_id] = []
            self.novel_tasks[task_id].append(1 if success else 0)

    def record_novel_item_usage(self, item_name: str, usage_correct: bool):
        """
        记录新物品使用

        Args:
            item_name: 物品名称
            usage_correct: 使用是否正确
        """
        self.novel_items_encountered.add(item_name)
        self.novel_item_usage[item_name].append(1 if usage_correct else 0)

    def record_adaptation_attempt(self, task_id: str, attempt_num: int,
                                  performance: float):
        """
        记录适应过程中的尝试

        Args:
            task_id: 任务ID
            attempt_num: 尝试次数 (1, 2, 3, ...)
            performance: 该次尝试的性能 (0-1)
        """
        if task_id not in self.adaptation_curves:
            self.adaptation_curves[task_id] = []

        # 确保列表足够长
        while len(self.adaptation_curves[task_id]) < attempt_num:
            self.adaptation_curves[task_id].append(0.0)

        self.adaptation_curves[task_id][attempt_num - 1] = performance

    def record_transfer_performance(self, source_task: str, target_task: str,
                                    source_perf: float, target_perf: float):
        """
        记录迁移学习性能

        Args:
            source_task: 源任务
            target_task: 目标任务
            source_perf: 源任务性能
            target_perf: 目标任务性能
        """
        self.source_task_performance[source_task] = source_perf
        self.target_task_performance[target_task] = target_perf

    def record_cross_biome_performance(self, biome: str, performance: float):
        """
        记录跨生物群系性能

        Args:
            biome: 生物群系名称
            performance: 该生物群系中的性能
        """
        self.cross_biome_performance[biome].append(performance)

    def record_cross_task_performance(self, task_type: str, performance: float):
        """
        记录跨任务类型性能

        Args:
            task_type: 任务类型 (harvest, combat, tech_tree等)
            performance: 性能
        """
        self.cross_task_type_performance[task_type].append(performance)

    def compute_zero_shot_metrics(self) -> Dict[str, float]:
        """
        计算Zero-shot指标

        Returns:
            zero_shot_metrics: Zero-shot性能指标
        """
        # 新任务成功率
        if self.novel_tasks:
            all_attempts = []
            for task_attempts in self.novel_tasks.values():
                all_attempts.extend(task_attempts)
            new_task_success_rate = np.mean(all_attempts)
        else:
            new_task_success_rate = 0.0

        # 新物品使用正确率
        if self.novel_item_usage:
            all_item_usages = []
            for item_usages in self.novel_item_usage.values():
                all_item_usages.extend(item_usages)
            new_item_usage_correctness = np.mean(all_item_usages)
        else:
            new_item_usage_correctness = 0.0

        return {
            'zero_shot_task_success_rate': new_task_success_rate,
            'zero_shot_item_usage_correctness': new_item_usage_correctness,
            'novel_tasks_attempted': len(self.novel_tasks),
            'novel_items_encountered': len(self.novel_items_encountered),
        }

    def compute_few_shot_metrics(self) -> Dict[str, float]:
        """
        计算Few-shot指标

        Returns:
            few_shot_metrics: Few-shot学习性能指标
        """
        if not self.adaptation_curves:
            return {
                'adaptation_speed': 0.0,
                'few_shot_improvement': 0.0,
            }

        # 计算适应速度 (达到80%性能所需尝试次数)
        adaptation_speeds = []
        improvements = []

        for task_id, curve in self.adaptation_curves.items():
            if len(curve) > 1:
                # 初始性能 vs 最终性能
                initial_perf = curve[0]
                final_perf = curve[-1]
                improvement = final_perf - initial_perf
                improvements.append(improvement)

                # 找到达到0.8的步数
                for i, perf in enumerate(curve):
                    if perf >= 0.8:
                        adaptation_speeds.append(i + 1)
                        break
                else:
                    # 如果未达到0.8,使用最大尝试次数
                    adaptation_speeds.append(len(curve))

        return {
            'adaptation_speed': np.mean(adaptation_speeds) if adaptation_speeds else 0.0,
            'few_shot_improvement': np.mean(improvements) if improvements else 0.0,
            'average_attempts_to_mastery': np.mean(adaptation_speeds) if adaptation_speeds else 0.0,
        }

    def compute_transfer_metrics(self) -> Dict[str, float]:
        """
        计算迁移学习指标

        Returns:
            transfer_metrics: 迁移学习性能指标
        """
        if not self.source_task_performance or not self.target_task_performance:
            return {
                'transfer_efficiency': 0.0,
            }

        # 计算迁移效率 (目标任务性能 / 源任务性能)
        source_perfs = list(self.source_task_performance.values())
        target_perfs = list(self.target_task_performance.values())

        transfer_efficiency = np.mean(target_perfs) / (np.mean(source_perfs) + 1e-6)

        return {
            'transfer_efficiency': transfer_efficiency,
            'average_source_performance': np.mean(source_perfs),
            'average_target_performance': np.mean(target_perfs),
        }

    def compute_generalization_metrics(self) -> Dict[str, float]:
        """
        计算泛化能力指标

        Returns:
            generalization_metrics: 泛化性能指标
        """
        # 跨生物群系性能一致性
        if self.cross_biome_performance:
            biome_perfs = []
            for biome, perfs in self.cross_biome_performance.items():
                biome_perfs.extend(perfs)
            cross_biome_mean = np.mean(biome_perfs)
            cross_biome_std = np.std(biome_perfs)
        else:
            cross_biome_mean = 0.0
            cross_biome_std = 0.0

        # 跨任务类型性能
        if self.cross_task_type_performance:
            task_type_perfs = []
            for task_type, perfs in self.cross_task_type_performance.items():
                task_type_perfs.extend(perfs)
            cross_task_mean = np.mean(task_type_perfs)
            cross_task_std = np.std(task_type_perfs)
        else:
            cross_task_mean = 0.0
            cross_task_std = 0.0

        return {
            'cross_biome_performance_mean': cross_biome_mean,
            'cross_biome_performance_std': cross_biome_std,
            'cross_biome_consistency': 1.0 - min(cross_biome_std, 1.0),  # 低std = 高一致性
            'cross_task_performance_mean': cross_task_mean,
            'cross_task_performance_std': cross_task_std,
            'cross_task_consistency': 1.0 - min(cross_task_std, 1.0),
            'biomes_tested': len(self.cross_biome_performance),
            'task_types_tested': len(self.cross_task_type_performance),
        }

    def compute_all_metrics(self) -> Dict[str, float]:
        """
        计算所有适应性指标

        Returns:
            all_metrics: 完整指标字典
        """
        metrics = {}
        metrics.update(self.compute_zero_shot_metrics())
        metrics.update(self.compute_few_shot_metrics())
        metrics.update(self.compute_transfer_metrics())
        metrics.update(self.compute_generalization_metrics())

        # 添加综合适应得分
        metrics['adaptation_score'] = self._compute_composite_score(metrics)

        return metrics

    def _compute_composite_score(self, metrics: Dict[str, float]) -> float:
        """计算综合适应得分"""
        zero_shot_score = metrics.get('zero_shot_task_success_rate', 0) * 10
        few_shot_score = metrics.get('few_shot_improvement', 0) * 10
        transfer_score = min(metrics.get('transfer_efficiency', 0), 1.0) * 10
        generalization_score = (
            metrics.get('cross_biome_consistency', 0) * 5 +
            metrics.get('cross_task_consistency', 0) * 5
        )

        return (zero_shot_score + few_shot_score + transfer_score + generalization_score) / 4

    def reset(self):
        """重置所有统计"""
        self.novel_tasks.clear()
        self.novel_items_encountered.clear()
        self.novel_item_usage.clear()
        self.adaptation_curves.clear()
        self.source_task_performance.clear()
        self.target_task_performance.clear()
        self.cross_biome_performance.clear()
        self.cross_task_type_performance.clear()
        self.step_count = 0

    def get_summary(self) -> str:
        """
        获取适应性统计摘要

        Returns:
            summary: 可读的摘要字符串
        """
        metrics = self.compute_all_metrics()

        summary = f"""
========== 适应能力评估报告 ==========

【Zero-shot性能】
  - 新任务成功率: {metrics['zero_shot_task_success_rate']*100:.1f}%
  - 新物品使用正确率: {metrics['zero_shot_item_usage_correctness']*100:.1f}%
  - 尝试新任务数: {metrics['novel_tasks_attempted']}
  - 遇到新物品数: {metrics['novel_items_encountered']}

【Few-shot学习】
  - 适应速度: {metrics['adaptation_speed']:.1f} 次尝试
  - 性能提升: {metrics['few_shot_improvement']*100:.1f}%

【迁移学习】
  - 迁移效率: {metrics['transfer_efficiency']*100:.1f}%
  - 源任务性能: {metrics['average_source_performance']*100:.1f}%
  - 目标任务性能: {metrics['average_target_performance']*100:.1f}%

【泛化能力】
  - 跨生物群系一致性: {metrics['cross_biome_consistency']*100:.1f}%
  - 跨任务类型一致性: {metrics['cross_task_consistency']*100:.1f}%
  - 测试生物群系数: {metrics['biomes_tested']}
  - 测试任务类型数: {metrics['task_types_tested']}

【综合得分】
  - 适应总分: {metrics['adaptation_score']:.2f}/10.0
========================================
        """
        return summary


class ModAdaptationSimulator:
    """
    Mod适应性模拟器

    由于MineDojo不支持真实Mod,这个类提供模拟Mod环境的工具
    """

    def __init__(self):
        self.simulated_mods = {}  # {mod_id: mod_config}
        self.mod_performance = defaultdict(list)

    def register_simulated_mod(self, mod_id: str, config: Dict):
        """
        注册模拟Mod

        Args:
            mod_id: Mod标识符
            config: Mod配置,包括:
                - new_recipes: 新配方列表
                - new_items: 新物品列表
                - mechanic_changes: 机制修改列表
        """
        self.simulated_mods[mod_id] = config

    def get_mod_config(self, mod_id: str) -> Optional[Dict]:
        """获取Mod配置"""
        return self.simulated_mods.get(mod_id)

    def record_mod_performance(self, mod_id: str, performance: float):
        """
        记录在某个Mod中的性能

        Args:
            mod_id: Mod标识符
            performance: 性能得分 (0-1)
        """
        self.mod_performance[mod_id].append(performance)

    def get_mod_adaptation_stats(self) -> Dict[str, float]:
        """
        获取Mod适应统计

        Returns:
            stats: 适应统计
        """
        if not self.mod_performance:
            return {
                'average_mod_performance': 0.0,
                'mods_tested': 0,
            }

        all_perfs = []
        for mod_id, perfs in self.mod_performance.items():
            all_perfs.extend(perfs)

        return {
            'average_mod_performance': np.mean(all_perfs),
            'mod_performance_std': np.std(all_perfs),
            'mods_tested': len(self.mod_performance),
            'total_mod_trials': len(all_perfs),
        }

    def reset(self):
        """重置Mod性能统计"""
        self.mod_performance.clear()
