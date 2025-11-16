"""
启发式智能体 (Heuristic Agent)

使用手写规则的简单智能体
"""

import numpy as np
from typing import Dict, Any, Optional


class HeuristicAgent:
    """基于规则的启发式智能体"""

    def __init__(self, strategy: str = "exploration", seed: int = None):
        """
        Args:
            strategy: 策略类型
                - "exploration": 探索优先 (随机移动 + 跳跃)
                - "harvesting": 采集优先 (攻击方块)
                - "survival": 生存优先 (避免伤害)
            seed: 随机种子
        """
        self.name = f"HeuristicAgent({strategy})"
        self.strategy = strategy

        self.step_count = 0
        self.current_direction = 0  # 当前移动方向

        if seed is not None:
            np.random.seed(seed)

    def act(self, obs: Dict) -> Dict:
        """
        根据观察和策略选择动作

        Args:
            obs: 观察字典

        Returns:
            action: 动作字典
        """
        self.step_count += 1

        if self.strategy == "exploration":
            return self._exploration_strategy(obs)
        elif self.strategy == "harvesting":
            return self._harvesting_strategy(obs)
        elif self.strategy == "survival":
            return self._survival_strategy(obs)
        else:
            return self._default_action()

    def _exploration_strategy(self, obs: Dict) -> Dict:
        """
        探索策略: 随机移动 + 偶尔跳跃

        优先探索新区域,避免原地打转
        """
        action = self._default_action()

        # 持续朝一个方向移动一段时间,然后随机转向
        if self.step_count % 100 == 0:
            self.current_direction = np.random.choice([0, 1, 2])

        action['forward_back'] = 1  # 持续前进

        # 随机转向
        if np.random.random() < 0.1:
            action['left_right'] = np.random.choice([1, 2])

        # 偶尔跳跃 (跨越障碍)
        if np.random.random() < 0.15:
            action['jump'] = 1

        # 偶尔疾跑 (加快探索)
        if np.random.random() < 0.3:
            action['sprint'] = 1

        # 随机相机转动
        if np.random.random() < 0.2:
            action['camera'] = np.random.randint(0, 25)

        return action

    def _harvesting_strategy(self, obs: Dict) -> Dict:
        """
        采集策略: 持续攻击 + 收集物品

        优先攻击前方方块进行采集
        """
        action = self._default_action()

        # 大部分时间攻击 (挖掘方块)
        action['attack'] = 1

        # 缓慢移动寻找资源
        if self.step_count % 50 < 30:
            action['forward_back'] = 1
        else:
            # 偶尔转向
            action['left_right'] = np.random.choice([1, 2])

        # 偶尔跳跃
        if np.random.random() < 0.1:
            action['jump'] = 1

        # 相机向下 (挖掘地面)
        if np.random.random() < 0.3:
            action['camera'] = np.random.randint(12, 25)  # 向下的角度

        return action

    def _survival_strategy(self, obs: Dict) -> Dict:
        """
        生存策略: 避免伤害 + 寻找食物

        检测生命值,低血量时规避
        """
        action = self._default_action()

        life_stats = obs.get('life_stats', {})
        health = life_stats.get('health', 20)
        hunger = life_stats.get('hunger', 20)

        # 低血量: 疾跑逃跑
        if health < 10:
            action['sprint'] = 1
            action['forward_back'] = 1
            action['jump'] = 1
        # 低饥饿度: 寻找食物 (简化为随机移动)
        elif hunger < 10:
            action['forward_back'] = 1
            action['use'] = 1  # 尝试使用物品 (吃东西)
        else:
            # 正常探索
            action['forward_back'] = 1
            if np.random.random() < 0.1:
                action['left_right'] = np.random.choice([1, 2])

        return action

    def _default_action(self) -> Dict:
        """生成默认动作 (所有值为0)"""
        return {
            'forward_back': 0,
            'left_right': 0,
            'jump': 0,
            'sneak': 0,
            'sprint': 0,
            'attack': 0,
            'use': 0,
            'drop': 0,
            'camera': 0,
            'craft': 0,
            'craft_with_table': 0,
            'smelt': 0,
            'equip': 0,
            'place': 0,
        }

    def reset(self):
        """重置智能体状态"""
        self.step_count = 0
        self.current_direction = 0

    def __repr__(self):
        return f"HeuristicAgent(strategy={self.strategy})"
