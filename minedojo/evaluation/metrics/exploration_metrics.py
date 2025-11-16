"""
探索能力评估指标

评估智能体在开放世界中的探索效率和覆盖率
"""

import numpy as np
from typing import Dict, List, Tuple, Set
from collections import defaultdict


class ExplorationMetrics:
    """探索能力评估指标计算器"""

    def __init__(self):
        self.visited_positions = set()  # 访问过的坐标 (x, z)
        self.discovered_blocks = set()  # 发现的方块类型
        self.discovered_biomes = set()  # 发现的生物群系
        self.inventory_history = []     # 物品历史
        self.position_history = []      # 位置历史
        self.step_count = 0

        # 状态embedding用于新颖度计算 (需要外部模型)
        self.state_embeddings = []

    def update(self, obs: Dict, info: Dict):
        """
        更新探索统计

        Args:
            obs: 观察字典 (包含POV, inventory, location等)
            info: 信息字典 (包含完整状态)
        """
        self.step_count += 1

        # 更新位置
        location = obs.get('location', {})
        x, z = location.get('x', 0), location.get('z', 0)
        # 使用chunk级别的粒度 (16x16方块)
        chunk_x, chunk_z = int(x) // 16, int(z) // 16
        self.visited_positions.add((chunk_x, chunk_z))
        self.position_history.append((x, location.get('y', 0), z))

        # 更新生物群系
        biome = location.get('biome', 'unknown')
        if biome != 'unknown':
            self.discovered_biomes.add(biome)

        # 更新物品
        inventory = obs.get('inventory', [])
        current_items = set()
        for item in inventory:
            if isinstance(item, dict):
                item_name = item.get('name', item.get('type', ''))
                if item_name:
                    current_items.add(item_name)
                    self.discovered_blocks.add(item_name)
        self.inventory_history.append(current_items)

        # 更新附近方块 (如果有voxel观察)
        if 'voxel' in obs:
            voxel = obs['voxel']
            unique_blocks = np.unique(voxel)
            for block_id in unique_blocks:
                if block_id != 0:  # 0通常是空气
                    self.discovered_blocks.add(f"block_{block_id}")

    def compute_coverage_metrics(self) -> Dict[str, float]:
        """
        计算覆盖率指标

        Returns:
            coverage_metrics: 包含各种覆盖率指标的字典
        """
        return {
            # 空间覆盖
            'unique_chunks_visited': len(self.visited_positions),
            'map_coverage_area_km2': len(self.visited_positions) * (16 * 16) / 1e6,

            # 内容发现
            'unique_blocks_discovered': len(self.discovered_blocks),
            'unique_biomes_visited': len(self.discovered_biomes),
            'item_diversity': len(set.union(*self.inventory_history)) if self.inventory_history else 0,

            # 归一化指标 (相对于理论最大值)
            'biome_coverage_ratio': len(self.discovered_biomes) / 61,  # Minecraft有61种生物群系
            'block_coverage_ratio': len(self.discovered_blocks) / 400,  # 约400种方块
        }

    def compute_efficiency_metrics(self) -> Dict[str, float]:
        """
        计算探索效率指标

        Returns:
            efficiency_metrics: 效率相关指标
        """
        if self.step_count == 0:
            return {}

        # 计算总移动距离
        total_distance = 0.0
        for i in range(1, len(self.position_history)):
            p1 = np.array(self.position_history[i-1])
            p2 = np.array(self.position_history[i])
            total_distance += np.linalg.norm(p2 - p1)

        # 计算重复访问率
        revisit_count = self.step_count - len(self.visited_positions)

        return {
            'distance_traveled': total_distance,
            'distance_per_step': total_distance / self.step_count,
            'unique_states_per_step': len(self.visited_positions) / self.step_count,
            'redundant_revisit_ratio': revisit_count / self.step_count if self.step_count > 0 else 0,

            # 效率得分: 覆盖率 / 移动距离
            'exploration_efficiency': len(self.visited_positions) / (total_distance + 1e-6),
        }

    def compute_novelty_metrics(self, embedding_model=None) -> Dict[str, float]:
        """
        计算新颖度指标 (需要embedding模型)

        Args:
            embedding_model: 可选的状态编码器

        Returns:
            novelty_metrics: 新颖度相关指标
        """
        if not self.state_embeddings:
            return {
                'state_novelty_score': 0.0,
                'average_state_diversity': 0.0,
            }

        # 计算状态间的平均距离
        embeddings = np.array(self.state_embeddings)
        pairwise_distances = []

        # 采样计算 (避免O(n^2)复杂度)
        sample_size = min(1000, len(embeddings))
        indices = np.random.choice(len(embeddings), sample_size, replace=False)

        for i in range(len(indices)):
            for j in range(i+1, len(indices)):
                dist = np.linalg.norm(embeddings[indices[i]] - embeddings[indices[j]])
                pairwise_distances.append(dist)

        return {
            'state_novelty_score': np.mean(pairwise_distances) if pairwise_distances else 0.0,
            'average_state_diversity': np.std(pairwise_distances) if pairwise_distances else 0.0,
        }

    def compute_all_metrics(self, embedding_model=None) -> Dict[str, float]:
        """
        计算所有探索指标

        Args:
            embedding_model: 可选的状态编码器

        Returns:
            all_metrics: 完整指标字典
        """
        metrics = {}
        metrics.update(self.compute_coverage_metrics())
        metrics.update(self.compute_efficiency_metrics())
        metrics.update(self.compute_novelty_metrics(embedding_model))

        # 添加综合得分
        metrics['exploration_score'] = self._compute_composite_score(metrics)

        return metrics

    def _compute_composite_score(self, metrics: Dict[str, float]) -> float:
        """
        计算综合探索得分

        综合覆盖率、效率和新颖度的加权平均
        """
        coverage_score = (
            metrics.get('unique_chunks_visited', 0) / 100 +  # 归一化
            metrics.get('biome_coverage_ratio', 0) * 10 +
            metrics.get('block_coverage_ratio', 0) * 10
        ) / 3

        efficiency_score = (
            metrics.get('unique_states_per_step', 0) * 100 +
            (1 - metrics.get('redundant_revisit_ratio', 1))
        ) / 2

        novelty_score = metrics.get('state_novelty_score', 0)

        # 加权平均
        return 0.4 * coverage_score + 0.4 * efficiency_score + 0.2 * novelty_score

    def reset(self):
        """重置所有统计"""
        self.visited_positions.clear()
        self.discovered_blocks.clear()
        self.discovered_biomes.clear()
        self.inventory_history.clear()
        self.position_history.clear()
        self.state_embeddings.clear()
        self.step_count = 0

    def get_summary(self) -> str:
        """
        获取探索统计摘要

        Returns:
            summary: 可读的摘要字符串
        """
        metrics = self.compute_all_metrics()

        summary = f"""
========== 探索能力评估报告 ==========
步数: {self.step_count}

【覆盖率】
  - 访问区块数: {metrics['unique_chunks_visited']}
  - 地图覆盖面积: {metrics['map_coverage_area_km2']:.2f} km²
  - 发现方块种类: {metrics['unique_blocks_discovered']}
  - 访问生物群系: {metrics['unique_biomes_visited']} ({metrics['biome_coverage_ratio']*100:.1f}%)
  - 物品多样性: {metrics['item_diversity']}

【效率】
  - 总移动距离: {metrics['distance_traveled']:.1f}m
  - 每步距离: {metrics['distance_per_step']:.2f}m
  - 探索效率: {metrics['exploration_efficiency']:.4f}
  - 重复访问率: {metrics['redundant_revisit_ratio']*100:.1f}%

【综合得分】
  - 探索总分: {metrics['exploration_score']:.2f}/10.0
========================================
        """
        return summary


class IntrinsicMotivationTracker:
    """内在动机奖励跟踪器 (用于评估探索驱动方法)"""

    def __init__(self):
        self.icm_rewards = []       # ICM (Intrinsic Curiosity Module) 奖励
        self.rnd_rewards = []       # RND (Random Network Distillation) 奖励
        self.ngu_rewards = []       # NGU (Never Give Up) 奖励
        self.custom_rewards = []    # 自定义内在奖励

    def add_icm_reward(self, reward: float):
        """添加ICM奖励"""
        self.icm_rewards.append(reward)

    def add_rnd_reward(self, reward: float):
        """添加RND奖励"""
        self.rnd_rewards.append(reward)

    def add_ngu_reward(self, reward: float):
        """添加NGU奖励"""
        self.ngu_rewards.append(reward)

    def add_custom_reward(self, reward: float):
        """添加自定义奖励"""
        self.custom_rewards.append(reward)

    def get_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        获取内在奖励统计

        Returns:
            stats: 各类内在奖励的统计信息
        """
        def compute_stats(rewards):
            if not rewards:
                return {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0, 'sum': 0.0}
            return {
                'mean': np.mean(rewards),
                'std': np.std(rewards),
                'min': np.min(rewards),
                'max': np.max(rewards),
                'sum': np.sum(rewards),
            }

        return {
            'icm': compute_stats(self.icm_rewards),
            'rnd': compute_stats(self.rnd_rewards),
            'ngu': compute_stats(self.ngu_rewards),
            'custom': compute_stats(self.custom_rewards),
        }

    def reset(self):
        """重置所有奖励"""
        self.icm_rewards.clear()
        self.rnd_rewards.clear()
        self.ngu_rewards.clear()
        self.custom_rewards.clear()
