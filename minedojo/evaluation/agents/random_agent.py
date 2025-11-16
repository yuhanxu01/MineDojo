"""
随机智能体 (Random Agent)

作为最基础的基线,执行完全随机的动作
"""

import numpy as np
from typing import Dict, Any


class RandomAgent:
    """随机动作智能体"""

    def __init__(self, action_space=None, seed: int = None):
        """
        Args:
            action_space: 动作空间 (gym.spaces.Dict)
            seed: 随机种子
        """
        self.name = "RandomAgent"
        self.action_space = action_space

        if seed is not None:
            np.random.seed(seed)

    def act(self, obs: Dict) -> Dict:
        """
        根据观察选择动作 (随机)

        Args:
            obs: 观察字典

        Returns:
            action: 动作字典
        """
        if self.action_space is None:
            # 如果没有提供action_space,使用默认动作
            return self._default_random_action()

        # 从action_space采样
        return self.action_space.sample()

    def _default_random_action(self) -> Dict:
        """生成默认的随机动作"""
        # MineDojo的典型动作空间
        action = {
            'forward_back': np.random.choice([0, 1, 2]),      # 0=不动, 1=前进, 2=后退
            'left_right': np.random.choice([0, 1, 2]),        # 0=不动, 1=左, 2=右
            'jump': np.random.choice([0, 1]),                 # 0=不跳, 1=跳
            'sneak': np.random.choice([0, 1]),                # 0=不潜行, 1=潜行
            'sprint': np.random.choice([0, 1]),               # 0=不疾跑, 1=疾跑
            'attack': np.random.choice([0, 1]),               # 0=不攻击, 1=攻击
            'use': np.random.choice([0, 1]),                  # 0=不使用, 1=使用
            'drop': np.random.choice([0, 1]),                 # 0=不丢弃, 1=丢弃
            'camera': np.random.randint(0, 25),               # 相机控制 (离散化)
            'craft': 0,                                        # 手工合成
            'craft_with_table': 0,                            # 工作台合成
            'smelt': 0,                                        # 熔炉
            'equip': 0,                                        # 装备
            'place': 0,                                        # 放置
        }

        return action

    def reset(self):
        """重置智能体状态 (随机智能体无状态)"""
        pass

    def __repr__(self):
        return f"RandomAgent(name={self.name})"
