"""
MineDojo Evaluation Framework

评估框架用于系统化评估智能体在以下维度的能力:
1. 探索与发现 (Exploration & Discovery)
2. 长期规划与记忆 (Long-term Planning & Memory)
3. 快速适应 (Rapid Adaptation)

使用示例:
    from minedojo.evaluation import EvaluationSuite

    suite = EvaluationSuite()
    results = suite.evaluate_agent(agent, tasks=["exploration", "planning"])
    print(results.summary())
"""

from .metrics.exploration_metrics import ExplorationMetrics
from .metrics.planning_metrics import PlanningMetrics
from .metrics.memory_metrics import MemoryMetrics
from .metrics.adaptation_metrics import AdaptationMetrics
from .benchmarks.benchmark_suite import EvaluationSuite

__all__ = [
    'ExplorationMetrics',
    'PlanningMetrics',
    'MemoryMetrics',
    'AdaptationMetrics',
    'EvaluationSuite',
]

__version__ = '0.1.0'
