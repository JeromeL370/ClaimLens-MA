# ClaimLens-MA 详细开发计划

## 1. 选题名称

**ClaimLens-MA：面向复杂陈述的信息核验与证据协商多智能体系统**

本项目不再做普通的“研究报告撰写助手”，而是构建一个面向事实陈述、技术观点和公共信息的多智能体核验系统。用户输入一个待核验陈述，系统自动将其拆解为若干原子命题，检索和整理证据，评估来源可信度，让支持方与质疑方智能体进行证据辩论，最后由裁决智能体给出可追踪的核验结论。

示例输入：

```text
LangGraph 更适合构建长流程、带状态和条件分支的多智能体应用。
```

示例输出：

```text
结论：基本支持
置信度：0.78
证据摘要：...
反方证据：...
不确定点：...
最终说明：...
```

## 2. 选题动机与价值

原有“研究报告撰写助手”主要是线性写作流程，虽然包含多个角色，但本质上仍是“规划、检索、写作、审稿”的流水线，创新性不足。本项目改为“证据驱动的信息核验”，更能体现多智能体系统的核心价值：

1. **任务天然需要多角色协作**  
   信息核验需要命题拆解、证据检索、来源评估、正反辩论和最终裁决，单个 Agent 很容易把这些步骤混在一起，导致幻觉和过度自信。

2. **适合展示 LangGraph 的图式编排能力**  
   核验流程不是简单顺序执行，而是存在条件分支、循环补证、正反协商和最终裁决，适合用 `StateGraph` 表达状态、节点和条件边。

3. **有明确的可解释输出**  
   系统不仅给答案，还保留证据账本、正反论点、冲突点、置信度和每轮路由记录，便于展示多智能体协同过程。

4. **适合课程实验实现**  
   可以先使用 mock evidence 跑通，再接入 Tavily、DuckDuckGo、Wikipedia 等 LangChain 工具，难度可控，展示效果明显。

## 3. 与课程教程的对应关系

本项目沿用教程中的核心技术路线，但在应用场景和协作机制上做升级：

- 使用 `LangChain` 统一封装 LLM、Prompt、Tool 和搜索工具。
- 使用 `LangGraph` 的 `StateGraph` 管理多智能体共享状态。
- 使用 `START`、`END`、普通边和条件边构建可循环的执行图。
- 保留教程中的三类协作思想：
  - 流水线：命题拆解 → 检索 → 来源评估 → 报告生成。
  - 层级调度：Controller 根据状态决定调用检索、辩论或裁决。
  - 协商辩论：Prover 与 Challenger 从不同立场分析证据。
- 进一步增加“环境闭环”：构建 `ClaimVerificationEnv`，把检索预算、证据覆盖率、冲突程度和置信度作为环境状态。

## 4. 系统目标与交付范围

### 4.1 MVP 目标

第一阶段实现一个可运行的最小闭环版本：

1. 用户输入待核验陈述。
2. Claim Decomposer 将陈述拆解为原子命题。
3. Query Planner 为每个命题生成检索查询。
4. Evidence Scout 调用搜索或 mock 工具收集证据。
5. Source Critic 评估证据来源可信度和相关性。
6. Prover 与 Challenger 分别生成支持和反驳论点。
7. Verdict Judge 综合证据给出结论。
8. Report Composer 输出 Markdown 核验报告。
9. 若证据不足或冲突过高，LangGraph 自动回到检索节点补充证据。

### 4.2 最终交付

- `README.md`：项目说明、安装、运行和架构介绍。
- `PLAN.md`：详细开发计划。
- `requirements.txt`：依赖列表。
- `.env.example`：API Key 和模型配置模板。
- `src/`：核心代码。
- `outputs/`：保存核验报告、证据账本和运行轨迹。
- `examples/`：示例输入。
- `docs/demo_notes.md`：演示记录与实验分析。

## 5. 技术选型

核心框架：

- `LangChain`：封装 LLM、消息、Prompt、Tool 和检索工具。
- `LangGraph`：构建多智能体状态图、条件路由和循环补证流程。
- `langchain-openai`：统一接入 OpenAI-compatible 模型，如 OpenAI、DeepSeek、Qwen API 等。
- `langchain-community`：接入 Wikipedia、DuckDuckGo 等工具。
- `langchain-tavily`：可选搜索工具。
- `python-dotenv`：读取 `.env` 配置。
- `pydantic` 或 `TypedDict`：定义结构化状态。
- `rich`：美化命令行输出，可选。

建议依赖：

```txt
langchain
langchain-openai
langchain-community
langgraph
langchain-tavily
tavily-python
duckduckgo-search
wikipedia
python-dotenv
pydantic
rich
```

## 6. 总体架构

系统分为四层：

```text
用户输入层
  └── 输入待核验陈述、运行参数和证据预算

LangGraph 编排层
  └── StateGraph、共享状态、条件路由、循环补证、终止判断

Agent 协作层
  ├── Claim Decomposer
  ├── Query Planner
  ├── Evidence Scout
  ├── Source Critic
  ├── Prover
  ├── Challenger
  ├── Verdict Judge
  └── Report Composer

工具与环境层
  ├── Web Search Tool
  ├── Wikipedia Tool
  ├── Calculator Tool
  ├── Mock Evidence Tool
  ├── File Save Tool
  └── ClaimVerificationEnv
```

## 7. 多智能体角色设计

### 7.1 Claim Decomposer Agent

职责：

- 理解用户输入的复杂陈述。
- 拆解出可核验的原子命题。
- 判断每个命题的类型，如事实型、比较型、因果型、时间敏感型。
- 标注命题优先级和证据需求。

输出示例：

```json
{
  "atomic_claims": [
    {
      "id": "C1",
      "claim": "LangGraph supports stateful workflows.",
      "type": "technical_fact",
      "priority": "high",
      "evidence_need": "official documentation"
    }
  ]
}
```

### 7.2 Query Planner Agent

职责：

- 为每个原子命题生成检索查询。
- 区分官方文档、百科资料、新闻资料和技术博客。
- 规划多轮检索策略。

输出内容：

- query list
- preferred source type
- search intent
- expected evidence

### 7.3 Evidence Scout Agent

职责：

- 调用 LangChain 搜索工具。
- 收集候选证据。
- 对每条证据保存标题、URL、摘要、来源和时间信息。
- 支持 mock 模式，保证无搜索 API 时仍可演示。

工具：

- `TavilySearch`
- `DuckDuckGoSearchRun`
- `WikipediaAPIWrapper`
- `mock_evidence_search`

### 7.4 Source Critic Agent

职责：

- 评估证据来源可信度。
- 判断证据与原子命题的相关性。
- 给证据打分，形成 evidence ledger。
- 过滤低相关、重复或明显不可靠的信息。

评分维度：

```text
source_authority: 来源权威性
claim_relevance: 与命题相关性
support_direction: 支持、反驳或中立
recency: 时间新鲜度
specificity: 信息具体程度
```

### 7.5 Prover Agent

职责：

- 从证据中提炼支持该命题的论据。
- 明确指出哪些证据支持哪些子命题。
- 避免无证据扩展。

输出：

- supporting arguments
- evidence mapping
- remaining uncertainty

### 7.6 Challenger Agent

职责：

- 从证据中寻找反例、边界条件和不确定点。
- 识别过度概括、因果混淆和证据不足。
- 提出是否需要补充检索。

输出：

- counter arguments
- weak evidence points
- missing evidence requests

### 7.7 Verdict Judge Agent

职责：

- 综合 Source Critic、Prover 和 Challenger 的结果。
- 为每个原子命题给出标签：
  - `SUPPORTED`
  - `REFUTED`
  - `MIXED`
  - `INSUFFICIENT_EVIDENCE`
- 计算整体置信度。
- 判断是否需要回到检索节点补充证据。

### 7.8 Report Composer Agent

职责：

- 将最终核验结果组织成 Markdown 报告。
- 输出结论、证据表、正反观点、不确定点和执行轨迹。
- 保证结论谨慎，不把低置信度判断写成确定事实。

## 8. 共享状态设计

在 `src/state.py` 中定义 `VerificationState`：

```python
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import BaseMessage

class VerificationState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    raw_claim: str
    atomic_claims: list[dict]
    search_queries: list[dict]
    evidence_pool: list[dict]
    evidence_scores: list[dict]
    support_arguments: list[dict]
    challenge_arguments: list[dict]
    verdicts: list[dict]
    final_report: str
    need_more_evidence: bool
    conflict_score: float
    confidence: float
    iteration: int
    max_iterations: int
    trace: Annotated[list[str], operator.add]
```

关键字段说明：

- `raw_claim`：用户原始输入。
- `atomic_claims`：拆解后的原子命题。
- `evidence_pool`：检索得到的候选证据。
- `evidence_scores`：证据评分结果。
- `support_arguments`：支持方论点。
- `challenge_arguments`：质疑方论点。
- `need_more_evidence`：是否需要补证。
- `conflict_score`：证据冲突程度。
- `confidence`：最终置信度。
- `trace`：记录每个节点的执行轨迹。

## 9. LangGraph 工作流设计

### 9.1 基础流程

```text
START
  ↓
decompose_claim
  ↓
plan_queries
  ↓
collect_evidence
  ↓
score_sources
  ↓
debate_support
  ↓
debate_challenge
  ↓
judge_verdict
  ↓
[条件判断]
  ├── need_more_evidence=True 且 iteration < max_iterations → plan_queries
  ├── conflict_score 高 → debate_support
  └── confidence 足够或达到迭代上限 → compose_report
  ↓
END
```

### 9.2 条件路由逻辑

在 `src/graph.py` 中实现：

```python
def route_after_judge(state: VerificationState) -> str:
    if state["need_more_evidence"] and state["iteration"] < state["max_iterations"]:
        return "plan_queries"
    if state["conflict_score"] > 0.6 and state["iteration"] < state["max_iterations"]:
        return "debate_support"
    return "compose_report"
```

### 9.3 图构建示例

```python
from langgraph.graph import StateGraph, START, END
from .state import VerificationState

def build_graph():
    builder = StateGraph(VerificationState)

    builder.add_node("decompose_claim", decompose_claim_node)
    builder.add_node("plan_queries", plan_queries_node)
    builder.add_node("collect_evidence", collect_evidence_node)
    builder.add_node("score_sources", score_sources_node)
    builder.add_node("debate_support", prover_node)
    builder.add_node("debate_challenge", challenger_node)
    builder.add_node("judge_verdict", judge_node)
    builder.add_node("compose_report", report_node)

    builder.add_edge(START, "decompose_claim")
    builder.add_edge("decompose_claim", "plan_queries")
    builder.add_edge("plan_queries", "collect_evidence")
    builder.add_edge("collect_evidence", "score_sources")
    builder.add_edge("score_sources", "debate_support")
    builder.add_edge("debate_support", "debate_challenge")
    builder.add_edge("debate_challenge", "judge_verdict")

    builder.add_conditional_edges(
        "judge_verdict",
        route_after_judge,
        {
            "plan_queries": "plan_queries",
            "debate_support": "debate_support",
            "compose_report": "compose_report",
        },
    )

    builder.add_edge("compose_report", END)
    return builder.compile()
```

## 10. 环境闭环设计

为了体现“智能体与环境交互”，本项目设计一个轻量的 `ClaimVerificationEnv`。

### 10.1 环境状态

```python
class ClaimVerificationEnv:
    def __init__(self, evidence_budget=6, max_iterations=2):
        self.evidence_budget = evidence_budget
        self.max_iterations = max_iterations
        self.used_budget = 0
        self.claims = []
        self.evidence = []
        self.done = False
```

### 10.2 可用动作

```text
DECOMPOSE_CLAIM
SEARCH_EVIDENCE
SCORE_EVIDENCE
DEBATE
REQUEST_MORE_EVIDENCE
FINALIZE_VERDICT
```

### 10.3 奖励或评价信号

课程实验中不需要训练模型，但可以用规则信号评价执行质量：

```text
+1.0 证据覆盖了关键原子命题
+0.5 来源权威性较高
+0.5 正反论证都引用了证据
-1.0 最终结论缺少证据
-0.5 检索预算超限
-0.5 置信度过高但证据不足
```

该环境不用于强化学习训练，而用于展示多智能体系统的闭环决策过程。

## 11. 仓库结构规划

```text
ClaimLens-MA/
├── README.md
├── PLAN.md
├── requirements.txt
├── .env.example
├── src/
│   ├── main.py
│   ├── config.py
│   ├── llm.py
│   ├── state.py
│   ├── graph.py
│   ├── agents.py
│   ├── prompts.py
│   ├── evaluation.py
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── search_tools.py
│   │   ├── evidence_tools.py
│   │   └── file_tools.py
│   └── env/
│       ├── __init__.py
│       └── claim_env.py
├── outputs/
│   ├── reports/
│   ├── evidence_ledgers/
│   └── traces/
├── examples/
│   ├── sample_claims.txt
│   └── mock_evidence.json
└── docs/
    └── demo_notes.md
```

## 12. 文件职责

- `src/main.py`：命令行入口，读取 claim 并运行图。
- `src/config.py`：读取环境变量和运行参数。
- `src/llm.py`：封装 `get_llm()`，兼容 DeepSeek、OpenAI、Qwen 等 OpenAI-compatible 接口。
- `src/state.py`：定义 `VerificationState`。
- `src/graph.py`：定义 LangGraph 节点和边。
- `src/agents.py`：创建各类 Agent 或节点函数。
- `src/prompts.py`：集中管理系统提示词。
- `src/tools/search_tools.py`：搜索、Wikipedia 和 mock evidence 工具。
- `src/tools/evidence_tools.py`：证据去重、评分和格式化工具。
- `src/tools/file_tools.py`：保存报告、证据账本和轨迹。
- `src/env/claim_env.py`：定义核验环境。
- `src/evaluation.py`：评估输出质量。
- `outputs/reports/`：保存最终报告。
- `outputs/evidence_ledgers/`：保存证据表。
- `outputs/traces/`：保存节点执行轨迹。

## 13. 开发阶段安排

### Milestone 1：项目骨架与环境配置

目标：项目可以安装依赖并初始化运行。

任务：

1. 创建目录结构。
2. 编写 `requirements.txt`。
3. 编写 `.env.example`。
4. 实现 `src/config.py`。
5. 实现 `src/llm.py` 的 `get_llm()`。
6. 准备 mock evidence 数据。

完成标准：

- 可以执行 `python src/main.py --help`。
- 可以成功加载 `.env`。
- 可以调用一次 LLM。

### Milestone 2：状态与工具实现

目标：完成共享状态和基础工具。

任务：

1. 定义 `VerificationState`。
2. 实现 Tavily 或 DuckDuckGo 搜索工具。
3. 实现 Wikipedia 查询工具。
4. 实现 mock evidence search。
5. 实现 evidence ledger 保存工具。
6. 实现简单证据评分函数。

完成标准：

- 输入 query 可以返回证据列表。
- 无 API Key 时可以使用 mock 模式跑通。

### Milestone 3：核心 Agent 节点实现

目标：完成各 Agent 的节点函数。

任务：

1. `decompose_claim_node`
2. `plan_queries_node`
3. `collect_evidence_node`
4. `score_sources_node`
5. `prover_node`
6. `challenger_node`
7. `judge_node`
8. `report_node`

完成标准：

- 每个节点读取 state 并返回 state patch。
- 每个节点都有明确输入输出格式。
- 节点输出能够被下一节点消费。

### Milestone 4：LangGraph 编排实现

目标：完成完整工作流。

任务：

1. 构建 `StateGraph`。
2. 添加所有节点。
3. 添加固定边。
4. 添加条件边。
5. 设置最大迭代次数。
6. 支持流式打印执行轨迹。

完成标准：

- 单条 claim 可以完整执行到 final report。
- 证据不足时可以自动回到检索节点。
- 达到最大迭代次数后能终止。

### Milestone 5：环境闭环与演示增强

目标：体现智能体与环境交互。

任务：

1. 实现 `ClaimVerificationEnv`。
2. 将环境动作封装为 LangChain Tool。
3. 记录检索预算、迭代次数和奖励信号。
4. 在输出中展示环境状态变化。

完成标准：

- 可以看到每轮执行动作。
- 可以看到 evidence budget 的消耗。
- 可以看到最终 quality score。

### Milestone 6：评估与文档完善

目标：形成可展示实验结果。

任务：

1. 准备 5 条示例 claim。
2. 运行 mock 模式和 web 模式。
3. 比较是否触发补证循环。
4. 保存报告、证据账本和 trace。
5. 编写 demo notes。

完成标准：

- 至少完成 3 个端到端 demo。
- README 中有清晰运行命令。
- PLAN 中有完整设计说明。

## 14. 输出格式设计

### 14.1 最终报告格式

```markdown
# Claim Verification Report

## 1. Input Claim

## 2. Final Verdict
- Verdict:
- Confidence:
- Need More Evidence:

## 3. Atomic Claim Results
| ID | Atomic Claim | Verdict | Confidence | Key Evidence |

## 4. Evidence Ledger
| Evidence ID | Source | Direction | Credibility | Relevance | Summary |

## 5. Supporting Arguments

## 6. Challenging Arguments

## 7. Remaining Uncertainty

## 8. Execution Trace
```

### 14.2 证据账本格式

```json
{
  "evidence_id": "E1",
  "claim_id": "C1",
  "source_title": "...",
  "url": "...",
  "summary": "...",
  "direction": "support",
  "source_authority": 0.9,
  "relevance": 0.8,
  "recency": 0.7
}
```

## 15. 示例测试题目

建议使用低风险、可公开核验的技术或科普陈述：

```text
1. LangGraph is designed for stateful, long-running agent workflows.
2. Wikipedia is always more reliable than official documentation for technical tools.
3. Solar panels can generate electricity without sunlight at night.
4. Python is commonly used in data science, web development, and automation.
5. Multi-agent systems are useful when tasks require specialized roles and conditional coordination.
```

## 16. 评估指标

### 16.1 功能指标

- 是否成功拆解原子命题。
- 是否生成合理检索 query。
- 是否收集到证据。
- 是否区分支持证据和反驳证据。
- 是否输出最终结论。
- 是否保存报告和 trace。

### 16.2 多智能体协作指标

- 各 Agent 职责是否清晰。
- 是否存在条件路由。
- 是否存在补证循环。
- 是否存在正反协商。
- 是否通过共享状态完成信息传递。
- 是否避免每个 Agent 重复完成全部任务。

### 16.3 输出质量指标

- 结论是否有证据支撑。
- 不确定点是否被明确说明。
- 是否存在无来源断言。
- 置信度是否与证据充分性一致。
- 报告是否结构清晰。

## 17. 风险与应对策略

### 风险 1：搜索 API 不可用

应对：

- 提供 mock evidence 模式。
- `.env` 中设置 `SEARCH_BACKEND=mock`。
- 示例数据放在 `examples/mock_evidence.json`。

### 风险 2：LLM 生成格式不稳定

应对：

- 所有关键节点要求 JSON 或固定 Markdown 格式。
- 对 Agent 输出做简单解析和 fallback。
- 在 trace 中记录解析失败原因。

### 风险 3：证据不足时仍给出过度确定结论

应对：

- `Verdict Judge` 必须输出 `INSUFFICIENT_EVIDENCE` 标签。
- 置信度低于阈值时，报告中必须写明“不足以判断”。
- `Source Critic` 单独评估证据充分性。

### 风险 4：正反辩论变成空泛争论

应对：

- Prover 和 Challenger 必须引用 evidence id。
- 没有证据不能提出强判断。
- Challenger 的职责是找漏洞和边界，而不是强行反对。

### 风险 5：循环无法终止

应对：

- 设置 `max_iterations`。
- 设置 `evidence_budget`。
- 达到上限后输出当前最佳结论，并标注不确定性。

## 18. 最小可行版本定义

MVP 需要满足：

- 用户可以通过命令行输入 claim。
- 系统可以自动完成命题拆解、检索、证据评分、正反辩论、裁决和报告生成。
- 至少包含 6 个角色节点。
- 使用 LangGraph 管理共享状态和条件分支。
- 支持 mock 检索模式。
- 支持至少一次补证循环。
- 输出 Markdown 报告、证据账本和执行 trace。
- README 能让他人复现实验。

## 19. 进一步增强方向

1. 并行检索  
   对每个 atomic claim 并行调用 Evidence Scout。

2. 人类介入  
   在低置信度或高冲突时暂停，允许用户补充来源。

3. 长期记忆  
   缓存已核验 claim 和证据，避免重复检索。

4. 可视化图执行过程  
   用 Mermaid 或 LangSmith 展示每个节点的执行路径。

5. 细粒度引用检查  
   对每个最终结论绑定 evidence id，形成更严格的可追踪输出。

6. 小型数据集评测  
   构造 20 条 claims，人工标注 gold verdict，计算准确率和证据覆盖率。
