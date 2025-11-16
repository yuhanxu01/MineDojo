#!/usr/bin/env python3
"""
MineDojo评估框架演示

展示如何使用评估框架评估智能体性能

使用方法:
    python examples/evaluation_demo.py --agent random --tasks exploration planning
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from minedojo.evaluation import EvaluationSuite
from minedojo.evaluation.agents import RandomAgent, HeuristicAgent


def parse_args():
    parser = argparse.ArgumentParser(description='MineDojo智能体评估演示')

    parser.add_argument(
        '--agent',
        type=str,
        default='random',
        choices=['random', 'heuristic_exploration', 'heuristic_harvesting', 'heuristic_survival'],
        help='智能体类型'
    )

    parser.add_argument(
        '--tasks',
        nargs='+',
        default=['exploration'],
        choices=['exploration', 'planning', 'memory', 'adaptation', 'tech_tree', 'survival'],
        help='要评估的任务类型'
    )

    parser.add_argument(
        '--num_episodes',
        type=int,
        default=1,
        help='每个任务运行的轮数'
    )

    parser.add_argument(
        '--save_results',
        type=str,
        default=None,
        help='结果保存路径 (JSON文件)'
    )

    parser.add_argument(
        '--save_trajectories',
        action='store_true',
        help='是否保存完整轨迹'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子'
    )

    return parser.parse_args()


def create_agent(agent_type: str, seed: int):
    """创建智能体"""
    if agent_type == 'random':
        return RandomAgent(seed=seed)
    elif agent_type.startswith('heuristic_'):
        strategy = agent_type.replace('heuristic_', '')
        return HeuristicAgent(strategy=strategy, seed=seed)
    else:
        raise ValueError(f"未知智能体类型: {agent_type}")


def print_results_summary(results: dict):
    """打印结果摘要"""
    print("\n" + "="*70)
    print("评估结果摘要")
    print("="*70)

    print(f"\n智能体: {results['agent_name']}")
    print(f"评估时间: {results['timestamp']}")

    summary = results.get('summary', {})
    print(f"\n总体成功率: {summary.get('overall_success_rate', 0)*100:.1f}%")
    print(f"平均步数: {summary.get('overall_average_steps', 0):.0f}")
    print(f"评估任务数: {summary.get('total_tasks_evaluated', 0)}")

    # 详细结果
    print("\n【任务详情】")
    for task_type, task_results in results['task_results'].items():
        print(f"\n{task_type.upper()}:")
        for task_result in task_results:
            task_id = task_result.get('task_id', 'unknown')
            success_rate = task_result.get('success_rate', 0)
            avg_steps = task_result.get('average_steps', 0)
            avg_reward = task_result.get('average_reward', 0)

            print(f"  - {task_id}")
            print(f"      成功率: {success_rate*100:.1f}%")
            print(f"      平均步数: {avg_steps:.0f}")
            print(f"      平均奖励: {avg_reward:.2f}")

            # 打印关键指标
            if 'exploration_metrics' in task_result:
                exp_metrics = task_result['exploration_metrics']
                if 'exploration_score' in exp_metrics:
                    score = exp_metrics['exploration_score']['mean']
                    print(f"      探索得分: {score:.2f}/10.0")

            if 'planning_metrics' in task_result:
                plan_metrics = task_result['planning_metrics']
                if 'planning_score' in plan_metrics:
                    score = plan_metrics['planning_score']['mean']
                    print(f"      规划得分: {score:.2f}/10.0")

    print("\n" + "="*70)


def main():
    args = parse_args()

    print("="*70)
    print("MineDojo 智能体评估框架")
    print("="*70)

    # 创建智能体
    print(f"\n正在创建智能体: {args.agent}")
    agent = create_agent(args.agent, args.seed)
    print(f"智能体: {agent}")

    # 创建评估套件
    print(f"\n正在初始化评估套件...")
    suite = EvaluationSuite()

    # 运行评估
    print(f"\n开始评估...")
    print(f"任务类型: {', '.join(args.tasks)}")
    print(f"每任务轮数: {args.num_episodes}")

    results = suite.evaluate_agent(
        agent=agent,
        task_types=args.tasks,
        num_episodes=args.num_episodes,
        save_trajectories=args.save_trajectories,
        verbose=True
    )

    # 打印结果
    print_results_summary(results)

    # 保存结果
    if args.save_results:
        suite.save_results(results, args.save_results)
        print(f"\n✓ 结果已保存到: {args.save_results}")
    else:
        # 默认保存位置
        output_dir = Path("evaluation_results")
        output_dir.mkdir(exist_ok=True)
        output_file = output_dir / f"{agent.name}_{results['timestamp'].replace(':', '-')}.json"
        suite.save_results(results, str(output_file))
        print(f"\n✓ 结果已保存到: {output_file}")

    print("\n评估完成!")


if __name__ == '__main__':
    main()
