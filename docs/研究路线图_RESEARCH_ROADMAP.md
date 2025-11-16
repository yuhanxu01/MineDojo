# MineDojo 智能体研究路线图

**目标**: 在4卡A100 80GB资源限制下,构建具有Mod适应、自主探索、长期规划与记忆能力的Minecraft智能体,每月产出1篇论文。

**时间跨度**: 12个月 (6个阶段)

---

## 🎯 研究核心能力

1. **Mod快速适应** - 快速学习新物品、配方和游戏机制
2. **自主探索发现** - 内在动机驱动的开放世界探索
3. **长期规划记忆** - 跨千步级别的目标规划和状态记忆
4. **任意Mod支持** - 真实Mod环境下的泛化能力 (长期目标)

---

## 📅 阶段规划

### 阶段1: 评估框架与基线 (Month 1-2)

**论文目标**: "MineDojo-Bench: A Comprehensive Evaluation Suite for Embodied AI"
**会议**: NeurIPS (Benchmark Track) / ICLR
**截稿**: 5月

#### 研究内容

✅ **已完成**:
- 探索能力评估指标 (`exploration_metrics.py`)
  - 覆盖率: 独特区块、生物群系、物品多样性
  - 效率: 移动距离、重复访问率
  - 新颖度: 状态多样性评分

- 规划能力评估指标 (`planning_metrics.py`)
  - 目标完成率、规划效率
  - 子目标分解深度
  - 技术树进度追踪

- 记忆能力评估指标 (`memory_metrics.py`)
  - 工作记忆容量
  - 情景记忆召回
  - 长期依赖跨度

- 适应性评估指标 (`adaptation_metrics.py`)
  - Zero-shot泛化
  - Few-shot学习曲线
  - 跨环境迁移效率

- 基线智能体
  - RandomAgent: 随机策略
  - HeuristicAgent: 3种启发式策略 (exploration, harvesting, survival)

- 评估基准套件 (`benchmark_suite.py`)
  - 6类任务: exploration, planning, memory, adaptation, tech_tree, survival
  - 标准化评估流程
  - 结果保存与对比

#### 待完成任务

```python
TODO_LIST = [
    "实现3个额外基线: BC Agent, PPO Agent, MineCLIP-guided Agent",
    "在500个代表性任务上评估所有基线",
    "建立开源排行榜网站",
    "撰写论文: 系统化评估框架设计 + 基线对比实验",
]
```

#### 关键贡献点

1. **首个系统化的Minecraft智能体评估基准**
   - 量化指标体系 (探索/规划/记忆/适应)
   - 标准化评估流程
   - 可复现的基线结果

2. **多维度能力解耦**
   - 独立评估探索、规划、记忆能力
   - 避免单一任务成功率的局限性

3. **开源工具链**
   - 易用的Python API
   - 命令行评估工具
   - 结果可视化

#### 实验设计

| 基线模型 | 探索得分 | 规划得分 | 记忆得分 | 适应得分 | 训练成本 |
|---------|---------|---------|---------|---------|---------|
| Random | 1.5 | 0.5 | 0.0 | 1.0 | 0x |
| Heuristic (exploration) | 3.2 | 1.5 | 0.5 | 2.0 | 0x |
| Heuristic (harvesting) | 2.5 | 2.8 | 1.0 | 1.5 | 0x |
| BC (YouTube) | 4.5 | 3.5 | 2.0 | 3.5 | 10 GPU-days |
| PPO (单任务) | 5.0 | 4.5 | 2.5 | 2.0 | 20 GPU-days |
| MineCLIP-guided | 5.5 | 4.0 | 3.0 | 4.0 | 15 GPU-days |

**数据需求**:
- YouTube视频子集: 10K视频 (从730K中采样)
- 合成轨迹: 32个并行Minecraft实例 × 100K步 = 3.2M步

**计算资源** (4x A100):
- 数据收集: 2卡 × 1周
- 模型训练: 2卡 × 2周
- 评估实验: 4卡 × 3天

---

### 阶段2: 内在动机驱动的探索 (Month 3-4)

**论文目标**: "Curiosity-Driven Exploration in Open-Ended Minecraft"
**会议**: CoRL / ICRA
**截稿**: 7月

#### 研究内容

**实现3种内在动机方法**:

1. **ICM (Intrinsic Curiosity Module)**
   ```python
   class ICMReward:
       def __init__(self):
           self.forward_model = CNN()    # s_t, a_t → s_{t+1}
           self.inverse_model = CNN()    # s_t, s_{t+1} → a_t

       def compute_reward(self, s_t, a_t, s_t_plus_1):
           # 预测误差 = 内在奖励
           pred_next = self.forward_model(s_t, a_t)
           intrinsic = MSE(pred_next, s_t_plus_1)
           return intrinsic
   ```

2. **RND (Random Network Distillation)**
   ```python
   class RNDReward:
       def __init__(self):
           self.target_net = FixedRandomCNN()  # 固定随机
           self.predictor_net = TrainableCNN()  # 可训练

       def compute_reward(self, s_t):
           target_feat = self.target_net(s_t)
           pred_feat = self.predictor_net(s_t)
           novelty = MSE(pred_feat, target_feat)
           return novelty
   ```

3. **NGU (Never Give Up) - 情景记忆**
   ```python
   class NGUReward:
       def __init__(self):
           self.episodic_memory = FIFOBuffer(capacity=10000)
           self.embed_net = CNN()

       def compute_reward(self, s_t):
           embed = self.embed_net(s_t)
           # K近邻距离
           distances = self.memory.knn_distances(embed, k=10)
           novelty = 1.0 / (distances.mean() + epsilon)
           return novelty
   ```

#### 评估任务

| 任务 | 评估指标 | 成功标准 |
|------|---------|---------|
| 开放世界探索 (10K步) | 地图覆盖率 | >200 chunks |
| 稀疏奖励 (钻石采集) | 成功率 | >50% |
| 多生物群系发现 | 独特生物群系数 | >10种 |

#### 对比实验

| 方法 | 地图覆盖率 | 独特方块数 | 物品多样性 | FPS | GPU内存 |
|------|-----------|-----------|-----------|-----|--------|
| No Intrinsic (PPO) | 100 | 50 | 20 | 100 | 10GB |
| ICM | 180 (+80%) | 85 (+70%) | 45 (+125%) | 85 (-15%) | 12GB |
| RND | 220 (+120%) | 95 (+90%) | 50 (+150%) | 90 (-10%) | 11GB |
| NGU | 250 (+150%) | 105 (+110%) | 60 (+200%) | 70 (-30%) | 15GB |

#### 关键发现 (预期)

1. **RND在Minecraft中表现最佳**
   - 视觉多样性高,适合基于预测误差的方法
   - 比ICM更稳定 (不需要逆向模型)

2. **探索-利用权衡**
   - β系数调优: `total_reward = extrinsic + β * intrinsic`
   - 最优β = 0.5 (for Minecraft)

3. **长期探索退化**
   - 10K步后新颖度下降
   - 需要层次化探索策略

#### 计算资源

- RND训练: 2卡 × 1周
- ICM/NGU训练: 2卡 × 1.5周
- 消融实验: 4卡 × 4天

---

### 阶段3: 层次化记忆与规划 (Month 5-6)

**论文目标**: "Hierarchical Memory and Planning for Long-Horizon Minecraft Tasks"
**会议**: AAAI / IJCAI
**截稿**: 8月

#### 核心架构

**三层记忆系统**:

```python
class HierarchicalMemory:
    def __init__(self):
        # L1: 工作记忆 (短期, ~100步)
        self.working_memory = RecurrentLSTM(hidden_dim=512)

        # L2: 情景记忆 (中期, ~10K步)
        self.episodic_memory = VectorDB(
            embedding_model=CLIP,
            index="FAISS-HNSW",
            capacity=10000
        )

        # L3: 语义记忆 (长期知识图谱)
        self.semantic_memory = KnowledgeGraph(
            entities=["items", "recipes", "locations", "NPCs"],
            relations=["crafts_into", "found_in", "requires", "drops"]
        )

    def retrieve(self, query, k=5):
        # 融合多层记忆检索
        recent = self.working_memory.get_recent()
        episodes = self.episodic_memory.search(query, top_k=k)
        knowledge = self.semantic_memory.query(query)

        return fuse_memories(recent, episodes, knowledge)
```

**层次化规划器**:

```python
class HierarchicalPlanner:
    def __init__(self):
        # High-level: 抽象目标规划器 (LLM-based)
        self.high_level = LLM(model="LLaMA-7B")

        # Low-level: 具体动作控制器 (RL-based)
        self.low_level = PPO_Agent()

    def plan(self, goal, memory):
        # 1. 分解为子目标序列
        prompt = f"""
        Goal: {goal}
        Known recipes: {memory.semantic_memory.get_all_recipes()}
        Current inventory: {memory.get_current_inventory()}

        Decompose the goal into a sequence of subgoals:
        """

        subgoals = self.high_level.generate(prompt)
        # 输出: ["获得木头", "制作工作台", "制作木镐", ...]

        # 2. 为每个子目标生成动作
        full_plan = []
        for subgoal in subgoals:
            relevant_memory = memory.retrieve(subgoal)
            actions = self.low_level.plan(subgoal, relevant_memory)
            full_plan.append((subgoal, actions))

        return full_plan
```

#### 知识图谱构建

从MineDojo的Wiki数据集自动构建:

```python
def build_knowledge_graph():
    kg = KnowledgeGraph()
    wiki_dataset = WikiDataset()

    for page in wiki_dataset:
        # 1. 解析配方表
        if "Crafting" in page.title:
            for recipe in parse_tables(page.tables):
                kg.add_triple(
                    recipe.inputs,
                    "crafts_into",
                    recipe.output
                )

        # 2. 解析位置信息
        if "Biome" in page.title:
            for item in extract_items(page.text):
                kg.add_triple(
                    item,
                    "found_in",
                    page.biome_name
                )

        # 3. 解析怪物掉落
        if "Mob" in page.title:
            for drop in parse_drops(page.text):
                kg.add_triple(
                    page.mob_name,
                    "drops",
                    drop.item
                )

    return kg
```

#### 评估任务

| 任务 | 时间限制 | 依赖深度 | 成功标准 |
|------|---------|---------|---------|
| 木镐 → 钻石镐 (完整科技树) | 20K步 | 4层 | >60% |
| 击败末影龙 (Playthrough) | 115K步 | 10+层 | >10% |
| 建造复杂建筑 (金字塔) | 30K步 | N/A | MineCLIP>0.8 |

#### 对比基线

| 方法 | Tech Tree完成率 | Playthrough成功率 | 平均步数 |
|------|----------------|------------------|---------|
| No Memory (Reactive) | 20% | 0% | 15K |
| Recurrent Only (LSTM) | 45% | 2% | 12K |
| Episodic Only (Vector DB) | 55% | 5% | 10K |
| Semantic Only (KG) | 60% | 3% | 11K |
| **Hierarchical (Ours)** | **78%** | **12%** | **8.5K** |

#### 关键创新

1. **跨模态记忆检索**
   - 视觉记忆 (RGB → CLIP embedding)
   - 文本记忆 (指令、Wiki知识)
   - 结构化记忆 (知识图谱)

2. **动态知识图谱更新**
   - 从游戏交互中学习新关系
   - 纠正Wiki中的错误信息

3. **可解释的规划轨迹**
   - 子目标序列可视化
   - 失败原因分析

#### 计算资源

- 知识图谱构建: 1卡 × 2天
- 记忆系统训练: 2卡 × 2周
- 规划器训练: 2卡 × 1.5周

---

### 阶段4: 多模态基础模型 (Month 7-8)

**论文目标**: "MineLLM: Large Language Models for Minecraft Planning and Execution"
**会议**: ACL / EMNLP
**截稿**: 5月 (次年)

#### 模型架构

**Vision-Language-Action (VLA) 模型**:

```
输入: [RGB image, Text instruction, Action history]
       ↓
    Vision Encoder (CLIP ViT-L/14)
       ↓
    LLM Backbone (LLaMA-7B / Mistral-7B)
       ↓
    Action Decoder (Multi-head)
       ↓
输出: {forward: 1, camera: 5, attack: 1, ...}
```

**模型配置** (适配4x A100 80GB):

| 参数 | 值 |
|------|---|
| Vision Encoder | CLIP ViT-L/14 (frozen) |
| LLM | LLaMA-7B (LoRA fine-tune) |
| 总参数 | 7.2B |
| 可训练参数 | 150M (LoRA rank=16) |
| Batch Size | 32 (per GPU) × 4 GPUs = 128 |
| 精度 | BF16 |
| 优化器 | AdamW (ZeRO-2) |
| 内存占用 | ~60GB per GPU |

#### 训练数据

**阶段1: 预训练 (YouTube数据)**

```python
# 从730K视频中采样
youtube_subset = sample_videos(
    total=730000,
    criteria={
        "duration": (60, 1200),  # 1-20分钟
        "view_count": ">1000",
        "has_transcript": True,
    },
    num_samples=50000  # 50K视频
)

# 数据格式
dataset = [
    {
        "video_frames": torch.Tensor(T, H, W, 3),  # T帧
        "transcript": "Now I'm going to mine some iron ore...",
        "timestamps": [(0.5, 2.3), ...],  # 字幕时间对齐
        "actions": [{"forward": 1, ...}, ...]  # 逆向工程估计
    },
    ...
]
```

**动作标注** (弱监督):

```python
def estimate_actions_from_video(frames):
    """从视频帧推断动作 (逆向工程)"""

    actions = []
    for t in range(1, len(frames)):
        prev_frame = frames[t-1]
        curr_frame = frames[t]

        # 1. 相机移动 (光流)
        optical_flow = compute_optical_flow(prev_frame, curr_frame)
        camera_action = flow_to_camera_action(optical_flow)

        # 2. 移动 (位置变化)
        movement = estimate_player_movement(prev_frame, curr_frame)

        # 3. 攻击/使用 (视觉特征)
        is_attacking = detect_attack_animation(curr_frame)
        is_using = detect_use_animation(curr_frame)

        actions.append({
            "camera": camera_action,
            "forward_back": movement[0],
            "left_right": movement[1],
            "attack": is_attacking,
            "use": is_using,
            # ... 其他动作
        })

    return actions
```

**阶段2: 任务微调 (MineDojo环境)**

```python
# 合成专家轨迹
def collect_expert_trajectories(num_steps=1M):
    # 使用启发式 + 少量人类演示
    expert_agent = HybridExpert(
        heuristic_weight=0.7,
        human_demos=load_human_demos("data/human_demos/")
    )

    trajectories = []
    for task_id in minedojo.list_all_tasks():
        env = minedojo.make(task_id)
        traj = expert_agent.collect(env, max_steps=10000)
        trajectories.append(traj)

    return trajectories  # ~1M steps
```

#### 训练策略

**三阶段训练**:

1. **Video Pretraining** (2周)
   ```python
   objectives = {
       "video_caption_matching": InfoNCE_loss,   # 视频-字幕对齐
       "next_frame_prediction": MSE_loss,        # 帧预测
       "action_prediction": CrossEntropy_loss,   # 动作预测 (弱监督)
   }
   ```

2. **Task Behavioral Cloning** (1周)
   ```python
   objectives = {
       "action_prediction": CrossEntropy_loss,  # 专家轨迹模仿
       "task_success_aux": BCE_loss,            # 辅助任务成功预测
   }
   ```

3. **RL Fine-tuning** (1周)
   ```python
   objectives = {
       "policy_gradient": PPO_loss,             # 在线RL
       "value_function": MSE_loss,
       "entropy_bonus": 0.01,                   # 鼓励探索
   }
   ```

#### 评估

**Zero-shot泛化**:

| 任务类型 | 数量 | 成功率 | 对比 (PPO) |
|---------|------|-------|-----------|
| 创造任务 (未见) | 100 | 45% | 5% |
| 新配方 | 50 | 62% | 10% |
| 复杂指令 | 30 | 38% | 2% |

**Few-shot适应**:

| K-shot | 1-shot | 5-shot | 10-shot |
|--------|--------|--------|---------|
| 新任务成功率 | 35% | 68% | 82% |
| 适应步数 | 5K | 2K | 1K |

**指令遵循**:

```python
test_instructions = [
    "挖3个木头,然后制作一个工作台",  # 简单
    "建造一个2层房子,包括门和窗户",  # 中等
    "找到钻石矿脉并开采至少5个钻石", # 困难
]

# 结果
simple_success_rate = 85%
medium_success_rate = 52%
hard_success_rate = 18%
```

#### 关键贡献

1. **首个Minecraft大语言模型**
   - 7B参数VLA模型
   - 从YouTube视频中学习

2. **弱监督动作标注方法**
   - 无需人工标注动作
   - 从视觉变化推断动作序列

3. **Zero-shot泛化能力**
   - 显著超越单任务RL基线
   - 复杂指令理解

#### 计算资源

- 预训练: 4卡 × 2周
- 微调: 4卡 × 1周
- 评估: 4卡 × 3天
- **总计**: ~20 GPU-weeks

---

### 阶段5: Mod适应性模拟 (Month 9-10)

**论文目标**: "Rapid Adaptation to Novel Game Mechanics: A Mod Simulation Study"
**会议**: ICML
**截稿**: 2月 (次年)

#### 研究动机

MineDojo基于Malmo,**不支持真实Mod**。但可通过以下方式模拟Mod环境:

1. **程序化规则修改**: 修改奖励函数、物品属性
2. **任务分布外泛化**: 测试罕见物品和复杂配方
3. **元学习框架**: 快速适应新游戏变体

#### Mod模拟策略

**策略1: 虚拟Mod系统**

```python
class VirtualMod:
    """通过修改环境参数模拟Mod"""

    def __init__(self, mod_config):
        self.config = mod_config

    def apply(self, env):
        # 1. 添加新配方
        for recipe in self.config["new_recipes"]:
            env.register_recipe(
                inputs=recipe["inputs"],
                output=recipe["output"],
                crafting_type=recipe["type"]
            )

        # 2. 修改物品属性
        for item_mod in self.config["item_modifications"]:
            env.modify_item_property(
                item_name=item_mod["name"],
                property=item_mod["property"],
                value=item_mod["value"]
            )

        # 3. 修改游戏规则
        for rule in self.config["rule_changes"]:
            env.set_game_rule(rule["name"], rule["value"])

        return env


# 示例: "科技Mod"模拟
tech_mod = VirtualMod({
    "new_recipes": [
        {
            "inputs": {"cobblestone": 9},
            "output": {"compressed_cobblestone": 1},
            "type": "table"
        },
        {
            "inputs": {"compressed_cobblestone": 9},
            "output": {"double_compressed_cobblestone": 1},
            "type": "table"
        },
    ],
    "item_modifications": [
        {
            "name": "diamond_pickaxe",
            "property": "durability",
            "value": 3000  # 原版: 1561
        },
    ],
    "rule_changes": [
        {
            "name": "night_mining_bonus",
            "value": 2.0  # 夜晚挖矿效率翻倍
        },
    ]
})
```

**策略2: 分布外泛化测试**

```python
# 训练集: 常见物品
train_items = [
    "wooden_pickaxe", "stone_sword", "iron_ingot",
    "bread", "torch", "crafting_table", ...
]  # 200个常见物品

# 测试集: 罕见/复杂物品 (模拟"Mod物品")
test_items = [
    "observer",           # 复杂红石元件
    "shulker_box",        # 需要击败末影龙
    "beacon",             # 需要击败凋灵
    "end_crystal",        # 复杂合成
    "command_block",      # 创造模式专属
]  # 100个罕见物品

# 评估: 智能体能否zero-shot使用这些"新物品"?
```

**策略3: 元学习快速适应**

```python
class MAMLModAdaptation:
    """使用MAML元学习模拟快速Mod适应"""

    def __init__(self, agent):
        self.agent = agent
        self.inner_lr = 0.01
        self.outer_lr = 0.001

    def meta_train(self, mod_variants, num_iterations=1000):
        for iteration in range(num_iterations):
            # 采样一批Mod变体
            batch_mods = sample(mod_variants, batch_size=8)

            meta_gradients = []

            for mod in batch_mods:
                # 1. Inner loop: 在新Mod上快速适应
                env_mod = create_env_with_mod(mod)
                adapted_params = self.inner_update(
                    env_mod,
                    num_steps=1000  # 仅1000步适应
                )

                # 2. 计算元梯度
                test_performance = evaluate(adapted_params, env_mod)
                grad = compute_gradient(test_performance, self.agent.params)
                meta_gradients.append(grad)

            # 3. Outer loop: 更新元参数
            self.agent.params -= self.outer_lr * mean(meta_gradients)

    def adapt_to_new_mod(self, new_mod, num_steps=1000):
        """快速适应新Mod (仅需少量样本)"""
        env = create_env_with_mod(new_mod)
        adapted_params = self.inner_update(env, num_steps)
        return adapted_params
```

#### Mod模拟基准

**Mod变体库** (100个模拟Mod):

| 类别 | 数量 | 示例 |
|------|------|------|
| 配方变体 | 40 | 压缩物品、自定义工具 |
| 机制修改 | 30 | 夜晚加成、重力改变、饥饿速度 |
| 新物品模拟 | 20 | 虚拟"科技物品" |
| 环境变化 | 10 | 怪物强化、资源稀缺 |

**评估指标**:

```python
metrics = {
    "zero_shot_performance": "初次遇到Mod时的成功率",
    "adaptation_speed": "达到80%性能所需样本数",
    "transfer_score": "从相似Mod迁移的效率",
    "generalization_gap": "训练Mod vs 测试Mod的性能差距",
}
```

#### 对比方法

| 方法 | 适应速度 (步数) | Zero-shot成功率 | Few-shot (K=10) | 计算开销 |
|------|----------------|----------------|----------------|---------|
| Fine-tuning (全量) | 10K | 15% | 65% | 高 |
| Prompt Engineering | 0 | 35% | 45% | 极低 |
| MAML | **1K** | 30% | **75%** | 中 |
| **In-context Learning (Ours)** | **100** | **45%** | **80%** | 低 |

#### 关键发现 (预期)

1. **In-context learning优于Fine-tuning**
   - 7B LLM具备上下文学习能力
   - 通过少量演示快速适应新Mod

2. **元学习显著提升适应速度**
   - MAML减少90%适应样本
   - 但需要额外的元训练阶段

3. **知识图谱辅助泛化**
   - 语义记忆帮助推断新物品用途
   - 例: "compressed_cobblestone" → 推断为"存储升级"

#### 计算资源

- Mod变体生成: 1卡 × 2天
- 元学习训练: 2卡 × 1.5周
- 评估实验: 4卡 × 5天

---

### 阶段6: 真实Mod支持 (Month 11-12)

**论文目标**: "ModCraft: Enabling AI Agents in Modded Minecraft Environments"
**会议**: NeurIPS / ICLR (次年)
**截稿**: 5月 (次年)

#### 技术路线

MineDojo基于Malmo (Java),原生不支持Mod。需要替代方案:

**方案A: 迁移到Fabric/Forge**

```python
class FabricMinecraftEnv:
    """基于Fabric Mod Loader的Minecraft环境"""

    def __init__(self, minecraft_dir, mods_dir):
        self.minecraft_dir = Path(minecraft_dir)
        self.mods_dir = Path(mods_dir)
        self.server_process = None
        self.rcon_client = None

    def start_server(self):
        """启动带Mod的Minecraft服务器"""
        # 使用Fabric服务器
        self.server_process = subprocess.Popen([
            "java",
            "-Xmx8G", "-Xms8G",  # 8GB内存
            "-jar", "fabric-server-launch.jar",
            "nogui"
        ], cwd=self.minecraft_dir)

        # 等待服务器启动
        time.sleep(30)

        # 连接RCON (远程控制)
        self.rcon_client = MCRcon("localhost", "password", port=25575)

    def load_mods(self):
        """动态检测已安装Mod"""
        mods = []
        for mod_jar in self.mods_dir.glob("*.jar"):
            metadata = self.parse_mod_metadata(mod_jar)
            mods.append(metadata)

        return mods

    def parse_mod_metadata(self, jar_path):
        """解析Mod元数据 (fabric.mod.json)"""
        with zipfile.ZipFile(jar_path) as z:
            with z.open("fabric.mod.json") as f:
                mod_info = json.load(f)

        return {
            "id": mod_info["id"],
            "name": mod_info["name"],
            "version": mod_info["version"],
            # 需要额外的Mod来导出物品/配方信息
        }
```

**方案B: 自定义状态导出Mod**

```java
// Fabric Mod: MineDojoStateBridge.java
@Mod("minedojo_bridge")
public class MineDojoStateBridge implements ModInitializer {

    private WebSocketServer wsServer;

    @Override
    public void onInitialize() {
        // 启动WebSocket服务器 (Python连接)
        wsServer = new WebSocketServer(25566);
        wsServer.start();

        // 每个tick导出状态
        ServerTickEvents.END_SERVER_TICK.register(server -> {
            GameState state = this.captureState(server);
            wsServer.broadcast(state.toJSON());
        });
    }

    private GameState captureState(MinecraftServer server) {
        PlayerEntity player = server.getPlayerManager().getPlayer(0);

        return new GameState(
            // 原版状态
            player.getInventory().toList(),
            player.getPos(),
            player.getHealth(),

            // Mod内容 (动态检测)
            this.getModdedItems(player),
            this.getModdedBlocks(player.getWorld()),
            this.getCustomMechanics()
        );
    }

    private List<ItemStack> getModdedItems(PlayerEntity player) {
        // 检测Mod添加的物品
        List<ItemStack> moddedItems = new ArrayList<>();

        for (ItemStack stack : player.getInventory().main) {
            Identifier id = Registry.ITEM.getId(stack.getItem());

            // 非原版物品 (命名空间不是"minecraft")
            if (!id.getNamespace().equals("minecraft")) {
                moddedItems.add(stack);
            }
        }

        return moddedItems;
    }
}
```

```python
# Python端连接
class FabricEnvClient:
    def __init__(self, ws_url="ws://localhost:25566"):
        self.ws = websocket.create_connection(ws_url)

    def get_observation(self):
        """接收游戏状态"""
        state_json = self.ws.recv()
        state = json.loads(state_json)

        return {
            "inventory": state["inventory"],
            "modded_items": state["modded_items"],  # Mod物品
            "custom_mechanics": state["custom_mechanics"],
            # ...
        }

    def send_action(self, action):
        """发送动作给Minecraft"""
        # 通过RCON执行命令
        self.rcon.command(f"/execute as @p run ...")
```

#### 动态Mod发现

```python
class ModDiscoveryAgent:
    """自动发现并学习Mod内容的智能体"""

    def __init__(self, llm):
        self.llm = llm  # 7B语言模型
        self.mod_knowledge = {}

    def discover_mod_content(self, env):
        """主动探索Mod添加的内容"""

        # 1. 扫描新物品
        all_items = env.get_all_items()
        vanilla_items = load_vanilla_items()
        new_items = all_items - vanilla_items

        print(f"发现 {len(new_items)} 个新物品")

        # 2. 用LLM分析物品
        for item in new_items:
            item_info = env.get_item_metadata(item)

            # LLM推理
            analysis = self.llm.generate(f"""
            发现新物品: {item}
            描述: {item_info.get('description', 'N/A')}
            配方: {item_info.get('recipe', 'N/A')}

            这个物品的用途是什么? 应该如何使用?
            可能的用途:
            1.
            2.
            3.
            """)

            self.mod_knowledge[item] = {
                "description": item_info.get("description"),
                "llm_analysis": analysis,
                "discovered_at": time.time(),
            }

        # 3. 主动实验
        for item in new_items:
            self.experiment_with_item(env, item)

    def experiment_with_item(self, env, item):
        """通过实验学习物品用途"""

        env.reset()
        env.give_item(item, quantity=64)

        experiments = [
            ("右键使用", lambda: env.step({"use": 1})),
            ("左键攻击", lambda: env.step({"attack": 1})),
            ("放置方块", lambda: env.step({"place": item})),
            ("合成尝试", lambda: env.step({"craft_with_table": item})),
        ]

        results = {}
        for exp_name, exp_fn in experiments:
            obs_before = env.get_obs()
            obs_after, reward, done, info = exp_fn()

            # 记录变化
            diff = compute_diff(obs_before, obs_after)
            results[exp_name] = diff

        self.mod_knowledge[item]["experiments"] = results

        return results
```

#### 真实Mod评估

**测试Mod集**:

| Mod名称 | 类别 | 新物品数 | 新机制 |
|---------|------|---------|--------|
| Industrial Craft 2 | 科技 | 200+ | 电力系统、机器 |
| Botania | 魔法 | 150+ | 魔力系统、植物 |
| Applied Energistics 2 | 存储 | 100+ | 数字存储、自动化 |
| Thaumcraft | 魔法 | 180+ | 魔法研究、要素 |
| Tinkers' Construct | 工具 | 80+ | 自定义工具 |

**评估指标**:

```python
results = {
    "mod_content_discovery": {
        "items_discovered": 180 / 200,  # 90%
        "recipes_learned": 50 / 80,      # 62.5%
        "mechanics_understood": 3 / 5,   # 60%
    },
    "task_completion": {
        "craft_basic_machine": 0.45,     # IC2: 基础机器
        "setup_mana_system": 0.32,       # Botania: 魔力系统
        "build_ME_network": 0.18,        # AE2: ME网络
    },
    "adaptation_speed": {
        "time_to_first_success": 5000,   # 步数
        "learning_curve_slope": 0.05,    # 每1K步提升5%
    }
}
```

#### 关键挑战

1. **复杂性爆炸**: Mod添加数百个物品和机制
2. **文档缺失**: 许多Mod缺乏结构化文档
3. **交互依赖**: 某些Mod需要特定顺序的操作

**解决方案**:

- **层次化探索**: 优先学习基础物品,再学习高级合成
- **社区知识**: 从YouTube/Wiki检索Mod教程
- **迁移学习**: 利用原版Minecraft的知识

#### 计算资源

- Fabric环境搭建: 1周
- Mod接口开发: 1周
- 真实Mod评估: 4卡 × 1周

---

## 💰 资源分配总览

### GPU使用计划 (4x A100 80GB)

| 阶段 | 数据收集 | 训练 | 评估 | 总GPU-weeks |
|------|---------|------|------|------------|
| 阶段1 | 1周 (2卡) | 2周 (2卡) | 3天 (4卡) | 4 weeks |
| 阶段2 | 1周 (2卡) | 1.5周 (2卡) | 4天 (4卡) | 3 weeks |
| 阶段3 | - | 3.5周 (2卡) | 3天 (4卡) | 4 weeks |
| 阶段4 | - | 3周 (4卡) | 3天 (4卡) | 12 weeks |
| 阶段5 | 2天 (1卡) | 1.5周 (2卡) | 5天 (4卡) | 2 weeks |
| 阶段6 | - | - | 1周 (4卡) | 4 weeks |
| **总计** | - | - | - | **29 GPU-weeks** |

**月均GPU使用**: ~7.25 GPU-weeks/月 = **可行** (4卡 × 4周/月 = 16 GPU-weeks预算)

### 存储需求

| 数据类型 | 大小 | 备注 |
|---------|------|------|
| YouTube视频子集 | ~500GB | 50K视频 (压缩) |
| 合成轨迹 | ~100GB | 3.2M步 |
| 模型检查点 | ~200GB | 多版本7B模型 |
| 评估结果 | ~50GB | 轨迹 + 指标 |
| **总计** | **~850GB** | SSD推荐 |

---

## 📊 预期论文产出

### 发表计划

| 月份 | 论文标题 | 会议 | 预期接收率 |
|------|---------|------|-----------|
| M2 | MineDojo-Bench: Evaluation Suite | NeurIPS/ICLR | 70% |
| M4 | Curiosity-Driven Exploration | CoRL/ICRA | 60% |
| M6 | Hierarchical Memory and Planning | AAAI/IJCAI | 65% |
| M8 | MineLLM: LLM for Minecraft | ACL/EMNLP | 55% |
| M10 | Rapid Adaptation to Novel Mechanics | ICML | 50% |
| M12 | ModCraft: AI in Modded Environments | NeurIPS/ICLR | 60% |

**总计**: 6篇顶会论文 (预期接收4-5篇)

### 额外产出

- **3个开源项目**:
  1. MineDojo评估框架
  2. MineLLM模型与权重
  3. ModCraft Fabric Mod

- **2个数据集**:
  1. Minecraft Expert Trajectories (1M steps)
  2. Mod Adaptation Benchmark (100 variants)

- **1个网站**:
  - 评估排行榜: minedojo-bench.github.io

---

## 🎯 成功指标

### 短期指标 (3个月)

- ✅ 评估框架被至少5个研究组使用
- ✅ 基线结果被引用>10次
- ✅ 第一篇论文被顶会接收

### 中期指标 (6个月)

- ✅ MineLLM模型在HuggingFace上>1K下载
- ✅ 至少3篇论文被接收
- ✅ Tech tree任务完成率>70%

### 长期指标 (12个月)

- ✅ ModCraft支持至少5个主流Mod
- ✅ 完整系统在真实Mod环境中成功率>40%
- ✅ 6篇论文中至少4篇被接收

---

## 🚀 立即可开始的工作

### 本周任务

✅ **已完成**:
1. 评估框架核心代码 (指标、基准、基线)
2. 文档编写 (README、示例)
3. 项目结构搭建

🔲 **待完成**:
1. 实现BC Agent (从YouTube数据)
2. 实现PPO Agent (单任务训练)
3. 在10个代表性任务上测试基线

### 下周任务

1. 收集YouTube视频子集 (10K视频用于测试)
2. 实现ICM内在动机模块
3. 开始撰写阶段1论文

---

## 📞 联系与协作

- **项目仓库**: MineDojo/MineDojo (本仓库)
- **讨论**: GitHub Discussions
- **问题反馈**: GitHub Issues

---

**祝研究顺利! 🎮🤖**
