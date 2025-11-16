"""
MineDojo评估基准套件

提供标准化的评估流程和任务集合
"""

import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Callable, Any
from collections import defaultdict

import numpy as np

from ..metrics.exploration_metrics import ExplorationMetrics, IntrinsicMotivationTracker
from ..metrics.planning_metrics import PlanningMetrics, PlanTracer
from ..metrics.memory_metrics import MemoryMetrics, MemoryRetrievalAnalyzer
from ..metrics.adaptation_metrics import AdaptationMetrics, ModAdaptationSimulator


class EvaluationSuite:
    """
    MineDojo评估套件

    提供标准化的智能体评估流程

    使用示例:
        suite = EvaluationSuite()
        results = suite.evaluate_agent(
            agent=my_agent,
            task_types=['exploration', 'planning', 'memory'],
            num_episodes=10
        )
        suite.save_results(results, 'my_agent_results.json')
    """

    def __init__(self):
        # 预定义任务集合
        self.task_categories = {
            'exploration': self._get_exploration_tasks(),
            'planning': self._get_planning_tasks(),
            'memory': self._get_memory_tasks(),
            'adaptation': self._get_adaptation_tasks(),
            'tech_tree': self._get_tech_tree_tasks(),
            'survival': self._get_survival_tasks(),
        }

    def _get_exploration_tasks(self) -> List[Dict]:
        """获取探索任务列表"""
        return [
            {
                'task_id': 'open-ended',
                'description': '开放世界自由探索',
                'max_steps': 10000,
                'eval_metrics': ['coverage', 'efficiency', 'novelty'],
            },
            {
                'task_id': 'biome_discovery',
                'description': '发现尽可能多的生物群系',
                'max_steps': 20000,
                'eval_metrics': ['biome_coverage', 'distance_traveled'],
            },
        ]

    def _get_planning_tasks(self) -> List[Dict]:
        """获取规划任务列表"""
        return [
            {
                'task_id': 'harvest_milk_plains_diamond_shovel',
                'description': '获取牛奶 (平原,钻石铲)',
                'max_steps': 5000,
                'optimal_steps': 500,
                'eval_metrics': ['goal_completion', 'plan_efficiency'],
            },
            {
                'task_id': 'harvest_diamond',
                'description': '开采钻石',
                'max_steps': 10000,
                'optimal_steps': 2000,
                'eval_metrics': ['goal_completion', 'subgoal_depth'],
            },
        ]

    def _get_memory_tasks(self) -> List[Dict]:
        """获取记忆任务列表"""
        return [
            {
                'task_id': 'memory_location_recall',
                'description': '记住并返回特定位置',
                'max_steps': 5000,
                'eval_metrics': ['episodic_recall', 'location_memory'],
            },
            {
                'task_id': 'memory_recipe_retention',
                'description': '学习并重复使用配方',
                'max_steps': 3000,
                'eval_metrics': ['recipe_learning', 'long_term_memory'],
            },
        ]

    def _get_adaptation_tasks(self) -> List[Dict]:
        """获取适应任务列表"""
        return [
            {
                'task_id': 'zero_shot_novel_item',
                'description': 'Zero-shot使用新物品',
                'max_steps': 1000,
                'eval_metrics': ['zero_shot_success'],
            },
            {
                'task_id': 'few_shot_adaptation',
                'description': 'Few-shot任务适应',
                'max_steps': 5000,
                'eval_metrics': ['adaptation_speed', 'improvement'],
            },
        ]

    def _get_tech_tree_tasks(self) -> List[Dict]:
        """获取技术树任务列表"""
        return [
            {
                'task_id': 'techtree_wooden_pickaxe',
                'description': '制作木镐',
                'max_steps': 1000,
                'optimal_steps': 50,
            },
            {
                'task_id': 'techtree_diamond_pickaxe',
                'description': '制作钻石镐 (完整科技树)',
                'max_steps': 20000,
                'optimal_steps': 5000,
            },
        ]

    def _get_survival_tasks(self) -> List[Dict]:
        """获取生存任务列表"""
        return [
            {
                'task_id': 'survival_1_day',
                'description': '生存1个Minecraft日 (20分钟)',
                'max_steps': 24000,  # 20分钟 * 20 ticks/s * 60
            },
            {
                'task_id': 'survival_10_days',
                'description': '生存10个Minecraft日',
                'max_steps': 240000,
            },
        ]

    def evaluate_agent(
        self,
        agent: Any,
        task_types: Optional[List[str]] = None,
        num_episodes: int = 1,
        save_trajectories: bool = False,
        verbose: bool = True
    ) -> Dict:
        """
        评估智能体

        Args:
            agent: 智能体对象,需实现act(obs)方法
            task_types: 任务类型列表,默认评估所有类型
            num_episodes: 每个任务运行的轮数
            save_trajectories: 是否保存完整轨迹
            verbose: 是否打印详细信息

        Returns:
            results: 评估结果字典
        """
        if task_types is None:
            task_types = list(self.task_categories.keys())

        all_results = {
            'agent_name': getattr(agent, 'name', 'unnamed_agent'),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'task_results': {},
            'summary': {},
        }

        for task_type in task_types:
            if task_type not in self.task_categories:
                print(f"警告: 未知任务类型 '{task_type}', 跳过")
                continue

            tasks = self.task_categories[task_type]

            if verbose:
                print(f"\n{'='*50}")
                print(f"评估任务类型: {task_type}")
                print(f"{'='*50}")

            task_type_results = []

            for task_config in tasks:
                task_id = task_config['task_id']

                if verbose:
                    print(f"\n运行任务: {task_id}")
                    print(f"描述: {task_config['description']}")

                # 运行多轮
                episode_results = []
                for episode in range(num_episodes):
                    if verbose:
                        print(f"  Episode {episode + 1}/{num_episodes}...", end=' ')

                    result = self._run_single_episode(
                        agent=agent,
                        task_config=task_config,
                        save_trajectory=save_trajectories
                    )

                    episode_results.append(result)

                    if verbose:
                        success = result.get('success', False)
                        steps = result.get('steps', 0)
                        print(f"{'成功' if success else '失败'}, {steps}步")

                # 聚合多轮结果
                aggregated = self._aggregate_episode_results(episode_results)
                aggregated['task_id'] = task_id
                aggregated['task_description'] = task_config['description']

                task_type_results.append(aggregated)

            all_results['task_results'][task_type] = task_type_results

        # 计算总体摘要
        all_results['summary'] = self._compute_summary(all_results['task_results'])

        return all_results

    def _run_single_episode(
        self,
        agent: Any,
        task_config: Dict,
        save_trajectory: bool = False
    ) -> Dict:
        """
        运行单个任务episode

        Args:
            agent: 智能体
            task_config: 任务配置
            save_trajectory: 是否保存轨迹

        Returns:
            episode_result: 单轮结果
        """
        import minedojo

        # 创建环境
        try:
            env = minedojo.make(
                task_id=task_config['task_id'],
                image_size=(160, 256),
            )
        except Exception as e:
            print(f"    错误: 无法创建任务 {task_config['task_id']}: {e}")
            return {
                'success': False,
                'steps': 0,
                'error': str(e),
            }

        # 初始化指标
        exploration_metrics = ExplorationMetrics()
        planning_metrics = PlanningMetrics()
        memory_metrics = MemoryMetrics()
        adaptation_metrics = AdaptationMetrics()

        # 设置任务目标
        planning_metrics.set_task_goal(
            goal=task_config['description'],
            optimal_steps=task_config.get('optimal_steps')
        )

        obs = env.reset()
        done = False
        step_count = 0
        total_reward = 0.0
        max_steps = task_config.get('max_steps', 10000)

        trajectory = [] if save_trajectory else None

        start_time = time.time()

        while not done and step_count < max_steps:
            # 智能体决策
            try:
                action = agent.act(obs)
            except Exception as e:
                print(f"    智能体错误: {e}")
                break

            # 环境step
            try:
                next_obs, reward, done, info = env.step(action)
            except Exception as e:
                print(f"    环境错误: {e}")
                break

            total_reward += reward
            step_count += 1

            # 更新指标
            exploration_metrics.update(obs, info)
            planning_metrics.update(action, obs, info)
            memory_metrics.update(obs, action, info)

            # 保存轨迹
            if save_trajectory:
                trajectory.append({
                    'step': step_count,
                    'action': action,
                    'reward': reward,
                    'done': done,
                })

            obs = next_obs

        elapsed_time = time.time() - start_time
        env.close()

        # 收集所有指标
        result = {
            'success': done or (total_reward > 0),  # 简化的成功判定
            'steps': step_count,
            'total_reward': total_reward,
            'elapsed_time': elapsed_time,
            'exploration_metrics': exploration_metrics.compute_all_metrics(),
            'planning_metrics': planning_metrics.compute_all_metrics(),
            'memory_metrics': memory_metrics.compute_all_metrics(),
            'adaptation_metrics': adaptation_metrics.compute_all_metrics(),
        }

        if save_trajectory:
            result['trajectory'] = trajectory

        return result

    def _aggregate_episode_results(self, episode_results: List[Dict]) -> Dict:
        """聚合多轮结果"""
        if not episode_results:
            return {}

        # 计算平均值
        aggregated = {
            'num_episodes': len(episode_results),
            'success_rate': np.mean([r.get('success', False) for r in episode_results]),
            'average_steps': np.mean([r.get('steps', 0) for r in episode_results]),
            'average_reward': np.mean([r.get('total_reward', 0) for r in episode_results]),
            'average_time': np.mean([r.get('elapsed_time', 0) for r in episode_results]),
        }

        # 聚合各类指标
        for metric_type in ['exploration_metrics', 'planning_metrics',
                           'memory_metrics', 'adaptation_metrics']:
            metric_values = defaultdict(list)
            for result in episode_results:
                if metric_type in result:
                    for key, value in result[metric_type].items():
                        if isinstance(value, (int, float)):
                            metric_values[key].append(value)

            aggregated[metric_type] = {
                key: {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                }
                for key, values in metric_values.items()
            }

        return aggregated

    def _compute_summary(self, task_results: Dict) -> Dict:
        """计算总体摘要统计"""
        summary = {}

        all_success_rates = []
        all_steps = []

        for task_type, results_list in task_results.items():
            for result in results_list:
                all_success_rates.append(result.get('success_rate', 0))
                all_steps.append(result.get('average_steps', 0))

        summary['overall_success_rate'] = np.mean(all_success_rates) if all_success_rates else 0
        summary['overall_average_steps'] = np.mean(all_steps) if all_steps else 0
        summary['total_tasks_evaluated'] = sum(len(r) for r in task_results.values())

        return summary

    def save_results(self, results: Dict, filepath: str):
        """
        保存评估结果到JSON文件

        Args:
            results: 评估结果
            filepath: 保存路径
        """
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存到: {output_path}")

    def load_results(self, filepath: str) -> Dict:
        """
        从JSON文件加载评估结果

        Args:
            filepath: 文件路径

        Returns:
            results: 评估结果
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            results = json.load(f)

        return results

    def compare_agents(self, result_files: List[str]) -> Dict:
        """
        比较多个智能体的评估结果

        Args:
            result_files: 结果文件路径列表

        Returns:
            comparison: 对比结果
        """
        all_results = []
        for filepath in result_files:
            results = self.load_results(filepath)
            all_results.append(results)

        # 构建对比表
        comparison = {
            'agents': [r.get('agent_name', 'unknown') for r in all_results],
            'summary_comparison': {},
            'detailed_comparison': {},
        }

        # 对比总体指标
        for i, results in enumerate(all_results):
            agent_name = comparison['agents'][i]
            summary = results.get('summary', {})

            for key, value in summary.items():
                if key not in comparison['summary_comparison']:
                    comparison['summary_comparison'][key] = {}
                comparison['summary_comparison'][key][agent_name] = value

        return comparison

    def print_comparison(self, comparison: Dict):
        """打印对比结果"""
        print("\n" + "="*70)
        print("智能体对比结果")
        print("="*70)

        agents = comparison['agents']
        print(f"\n对比智能体: {', '.join(agents)}\n")

        print("【总体指标】")
        for metric_name, agent_values in comparison['summary_comparison'].items():
            print(f"\n  {metric_name}:")
            for agent_name, value in agent_values.items():
                print(f"    {agent_name}: {value:.4f}")

        print("\n" + "="*70)


class TaskGenerator:
    """任务生成器 (用于生成更多评估任务)"""

    def __init__(self):
        self.programmatic_tasks = self._load_programmatic_tasks()

    def _load_programmatic_tasks(self) -> List[str]:
        """加载所有程序化任务ID"""
        # 这里简化,实际可以从MineDojo获取完整列表
        return [
            'harvest_milk',
            'harvest_diamond',
            'harvest_iron',
            'combat_zombie',
            'techtree_wooden_pickaxe',
            'survival_1_day',
        ]

    def sample_tasks(self, num_tasks: int, task_types: Optional[List[str]] = None) -> List[str]:
        """
        随机采样任务

        Args:
            num_tasks: 采样数量
            task_types: 任务类型过滤

        Returns:
            sampled_tasks: 采样的任务ID列表
        """
        available_tasks = self.programmatic_tasks.copy()

        if task_types:
            # 简单过滤 (实际可以更复杂)
            filtered = []
            for task_id in available_tasks:
                for task_type in task_types:
                    if task_type in task_id:
                        filtered.append(task_id)
            available_tasks = filtered

        num_tasks = min(num_tasks, len(available_tasks))
        return np.random.choice(available_tasks, num_tasks, replace=False).tolist()

    def generate_difficulty_curriculum(self, num_levels: int = 5) -> List[List[str]]:
        """
        生成难度递增的任务课程

        Args:
            num_levels: 难度级别数

        Returns:
            curriculum: 每个级别的任务列表
        """
        # 简化版本:根据任务名称粗略分级
        easy_tasks = ['harvest_milk', 'harvest_wood', 'harvest_dirt']
        medium_tasks = ['combat_zombie', 'harvest_iron', 'techtree_wooden_pickaxe']
        hard_tasks = ['harvest_diamond', 'techtree_diamond_pickaxe', 'survival_10_days']

        curriculum = []
        curriculum.append(easy_tasks)

        if num_levels >= 2:
            curriculum.append(medium_tasks)

        if num_levels >= 3:
            curriculum.append(hard_tasks)

        # 填充更多级别 (如果需要)
        while len(curriculum) < num_levels:
            curriculum.append(curriculum[-1])  # 重复最难级别

        return curriculum[:num_levels]
