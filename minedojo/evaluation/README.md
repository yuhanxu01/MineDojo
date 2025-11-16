# MineDojo 评估框架

用于系统化评估Minecraft智能体在探索、规划、记忆和适应等维度的能力。

## 🎯 设计目标

本评估框架旨在为Minecraft智能体研究提供标准化的评估体系,专注于以下核心能力:

1. **探索与发现** (Exploration & Discovery)
   - 开放世界覆盖率
   - 探索效率
   - 新颖度驱动

2. **长期规划与记忆** (Long-term Planning & Memory)
   - 目标分解能力
   - 工作记忆/情景记忆/长期记忆
   - 技术树进度追踪

3. **快速适应** (Rapid Adaptation)
   - Zero-shot泛化
   - Few-shot学习速度
   - 跨环境迁移

4. **Mod适应性** (Mod Adaptation - 模拟)
   - 新物品使用
   - 新机制学习
   - 动态内容发现

## 📁 结构

```
minedojo/evaluation/
├── __init__.py                     # 主入口
├── README.md                       # 本文档
├── metrics/                        # 评估指标
│   ├── exploration_metrics.py     # 探索指标
│   ├── planning_metrics.py        # 规划指标
│   ├── memory_metrics.py          # 记忆指标
│   └── adaptation_metrics.py      # 适应性指标
├── benchmarks/                     # 基准测试
│   └── benchmark_suite.py         # 评估套件
└── agents/                         # 基线智能体
    ├── random_agent.py            # 随机智能体
    └── heuristic_agent.py         # 启发式智能体
```

## 🚀 快速开始

### 1. 基本使用

```python
from minedojo.evaluation import EvaluationSuite
from minedojo.evaluation.agents import RandomAgent

# 创建评估套件
suite = EvaluationSuite()

# 创建智能体
agent = RandomAgent(seed=42)

# 评估
results = suite.evaluate_agent(
    agent=agent,
    task_types=['exploration', 'planning'],
    num_episodes=3
)

# 查看结果
print(results['summary'])

# 保存结果
suite.save_results(results, 'my_results.json')
```

### 2. 命令行使用

```bash
# 评估随机智能体
python examples/evaluation_demo.py \
    --agent random \
    --tasks exploration planning \
    --num_episodes 5

# 评估启发式智能体 (探索策略)
python examples/evaluation_demo.py \
    --agent heuristic_exploration \
    --tasks exploration \
    --num_episodes 10 \
    --save_results results/heuristic_exploration.json

# 评估多种任务类型
python examples/evaluation_demo.py \
    --agent heuristic_harvesting \
    --tasks exploration planning tech_tree survival \
    --num_episodes 3 \
    --save_trajectories
```

### 3. 实现自定义智能体

```python
class MyAgent:
    """自定义智能体"""

    def __init__(self):
        self.name = "MyCustomAgent"

    def act(self, obs: dict) -> dict:
        """
        根据观察选择动作

        Args:
            obs: 观察字典,包含:
                - pov: RGB图像
                - inventory: 物品列表
                - life_stats: 生命统计
                - location: 位置信息
                等

        Returns:
            action: 动作字典
        """
        # 你的策略实现
        action = {
            'forward_back': 1,  # 前进
            'camera': 5,        # 相机控制
            'attack': 0,
            # ... 其他动作
        }
        return action

    def reset(self):
        """重置智能体状态 (可选)"""
        pass

# 使用
agent = MyAgent()
suite = EvaluationSuite()
results = suite.evaluate_agent(agent, task_types=['exploration'])
```

## 📊 评估指标详解

### 探索指标 (ExplorationMetrics)

```python
from minedojo.evaluation.metrics import ExplorationMetrics

metrics = ExplorationMetrics()

# 在环境循环中更新
for step in range(max_steps):
    obs, reward, done, info = env.step(action)
    metrics.update(obs, info)

# 计算指标
results = metrics.compute_all_metrics()

# 关键指标:
# - unique_chunks_visited: 访问的独特区块数
# - biome_coverage_ratio: 生物群系覆盖率
# - exploration_efficiency: 探索效率
# - redundant_revisit_ratio: 重复访问率
# - exploration_score: 综合得分 (0-10)
```

### 规划指标 (PlanningMetrics)

```python
from minedojo.evaluation.metrics import PlanningMetrics

metrics = PlanningMetrics()

# 设置任务目标
metrics.set_task_goal(
    goal="获得钻石镐",
    optimal_steps=5000  # 理论最优步数
)

# 更新
for step in range(max_steps):
    obs, reward, done, info = env.step(action)
    metrics.update(action, obs, info, subgoal="当前子目标")

results = metrics.compute_all_metrics()

# 关键指标:
# - goal_completion_rate: 目标完成率
# - plan_efficiency: 规划效率 (实际/最优)
# - tech_tree_completion_ratio: 技术树完成度
# - planning_score: 综合得分 (0-10)
```

### 记忆指标 (MemoryMetrics)

```python
from minedojo.evaluation.metrics import MemoryMetrics

metrics = MemoryMetrics(working_memory_window=100)

# 更新
for step in range(max_steps):
    obs, reward, done, info = env.step(action)
    metrics.update(obs, action, info)

# 记忆召回测试
metrics.add_recall_test(
    query="步骤100时的位置",
    correct_answer=(100, 64, 200),
    agent_answer=agent.recall("position_at_step_100")
)

results = metrics.compute_all_metrics()

# 关键指标:
# - working_memory_capacity: 工作记忆容量
# - episodic_memory_recall_accuracy: 情景记忆召回准确率
# - long_term_dependency_steps: 长期依赖跨度
# - memory_score: 综合得分 (0-10)
```

### 适应性指标 (AdaptationMetrics)

```python
from minedojo.evaluation.metrics import AdaptationMetrics

metrics = AdaptationMetrics()

# 记录新任务性能
metrics.record_novel_task_performance(
    task_id="harvest_emerald",
    success=True,
    is_novel=True  # 训练时未见过
)

# 记录适应曲线 (Few-shot)
for attempt in range(1, 6):
    performance = evaluate_on_task(agent, task, attempt)
    metrics.record_adaptation_attempt(
        task_id="new_recipe_task",
        attempt_num=attempt,
        performance=performance
    )

results = metrics.compute_all_metrics()

# 关键指标:
# - zero_shot_task_success_rate: Zero-shot成功率
# - adaptation_speed: 适应速度 (达到80%性能的尝试次数)
# - transfer_efficiency: 迁移效率
# - cross_biome_consistency: 跨环境一致性
# - adaptation_score: 综合得分 (0-10)
```

## 🎮 预定义任务集

评估框架提供以下任务类别:

| 任务类别 | 任务数 | 主要指标 | 示例任务 |
|---------|-------|---------|---------|
| `exploration` | 2 | 覆盖率、效率 | 开放世界探索、生物群系发现 |
| `planning` | 2+ | 完成率、效率 | 获取钻石、制作工具 |
| `memory` | 2 | 召回率、容量 | 位置记忆、配方记忆 |
| `adaptation` | 2 | Zero/Few-shot | 新物品使用、任务适应 |
| `tech_tree` | 2+ | 技术树进度 | 木镐→钻石镐 |
| `survival` | 2 | 生存时间 | 生存1天、10天 |

### 自定义任务

```python
suite = EvaluationSuite()

# 添加自定义任务
custom_task = {
    'task_id': 'my_custom_task',
    'description': '自定义任务描述',
    'max_steps': 5000,
    'optimal_steps': 1000,
    'eval_metrics': ['custom_metric_1', 'custom_metric_2'],
}

suite.task_categories['custom'] = [custom_task]

# 评估
results = suite.evaluate_agent(agent, task_types=['custom'])
```

## 📈 结果分析

### 结果结构

```python
results = {
    'agent_name': 'MyAgent',
    'timestamp': '2025-01-15 10:30:00',
    'task_results': {
        'exploration': [
            {
                'task_id': 'open-ended',
                'success_rate': 0.8,
                'average_steps': 9500,
                'exploration_metrics': {
                    'exploration_score': {'mean': 7.5, 'std': 0.5},
                    'unique_chunks_visited': {'mean': 150, 'std': 10},
                    # ...
                },
                # ...
            }
        ],
        # ...
    },
    'summary': {
        'overall_success_rate': 0.75,
        'overall_average_steps': 8500,
        'total_tasks_evaluated': 6,
    }
}
```

### 对比多个智能体

```python
suite = EvaluationSuite()

# 加载结果
comparison = suite.compare_agents([
    'results/random_agent.json',
    'results/heuristic_agent.json',
    'results/my_agent.json',
])

# 打印对比
suite.print_comparison(comparison)

# 输出示例:
# ======================================================================
# 智能体对比结果
# ======================================================================
#
# 对比智能体: RandomAgent, HeuristicAgent, MyAgent
#
# 【总体指标】
#
#   overall_success_rate:
#     RandomAgent: 0.1500
#     HeuristicAgent: 0.4500
#     MyAgent: 0.8500
#
#   overall_average_steps:
#     RandomAgent: 9800.0000
#     HeuristicAgent: 7500.0000
#     MyAgent: 5200.0000
```

## 🧪 基线智能体

### RandomAgent

完全随机动作,用作性能下界。

```python
from minedojo.evaluation.agents import RandomAgent

agent = RandomAgent(seed=42)
```

### HeuristicAgent

基于手写规则的智能体,支持多种策略:

```python
from minedojo.evaluation.agents import HeuristicAgent

# 探索优先策略
agent_explore = HeuristicAgent(strategy="exploration")

# 采集优先策略
agent_harvest = HeuristicAgent(strategy="harvesting")

# 生存优先策略
agent_survive = HeuristicAgent(strategy="survival")
```

## 💡 最佳实践

### 1. 评估流程建议

```python
# 完整评估流程
def comprehensive_evaluation(agent):
    suite = EvaluationSuite()

    # 1. 快速测试 (单轮,少任务)
    quick_results = suite.evaluate_agent(
        agent,
        task_types=['exploration'],
        num_episodes=1
    )

    # 2. 完整评估 (多轮,全任务)
    full_results = suite.evaluate_agent(
        agent,
        task_types=['exploration', 'planning', 'memory', 'adaptation'],
        num_episodes=10,
        save_trajectories=True
    )

    # 3. 保存和对比
    suite.save_results(full_results, f'{agent.name}_full_eval.json')

    return full_results
```

### 2. 多GPU并行评估

```python
# 使用多进程并行评估多个智能体
from multiprocessing import Pool

def evaluate_single_agent(agent_config):
    agent = create_agent(agent_config)
    suite = EvaluationSuite()
    return suite.evaluate_agent(agent, task_types=['exploration'])

agent_configs = [...]  # 多个智能体配置

with Pool(processes=4) as pool:
    all_results = pool.map(evaluate_single_agent, agent_configs)
```

### 3. 持续集成 (CI)

```bash
# .github/workflows/benchmark.yml
- name: Run Benchmark
  run: |
    python examples/evaluation_demo.py \
      --agent my_agent \
      --tasks exploration planning \
      --num_episodes 3 \
      --save_results ci_results.json

    python scripts/check_regression.py ci_results.json baseline_results.json
```

## 📚 引用

如果您在研究中使用本评估框架,请引用:

```bibtex
@software{minedojo_evaluation,
  title={MineDojo Evaluation Framework},
  author={Your Name},
  year={2025},
  url={https://github.com/MineDojo/MineDojo}
}
```

## 🤝 贡献

欢迎贡献新的评估指标、任务和基线智能体!

1. Fork本仓库
2. 创建功能分支 (`git checkout -b feature/new-metric`)
3. 提交更改 (`git commit -am 'Add new metric'`)
4. 推送到分支 (`git push origin feature/new-metric`)
5. 创建Pull Request

## 📧 联系

如有问题或建议,请提交Issue或联系维护者。

## 📄 许可

本项目采用MIT许可证。详见LICENSE文件。
