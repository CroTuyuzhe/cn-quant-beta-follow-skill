<div align="center">

# quant-beta-follow-skill

> *Beta 跟随策略分析 — 三层信号联动，状态机驱动决策*

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Claude Code](https://img.shields.io/badge/Claude%20Code-Skill-blueviolet)](https://claude.ai/code)
[![OpenClaw](https://img.shields.io/badge/OpenClaw-Skill-green)](https://openclaw.ai)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-orange)](https://github.com/langchain-ai/langgraph)

<br>

大盘估值 + 汇金动向 + ETF 动量，三重信号自动研判<br>
基于 LangGraph StateGraph 状态机，条件路由，模块化工作流

[快速开始](#快速开始) · [工作流](#工作流) · [输出示例](#输出示例) · [安装](#安装) · [方法论](#方法论)

</div>

---

## 一句话说清楚

> 一条命令，看清大盘方向：估值在哪、汇金在干嘛、ETF 往哪走。

```
用户  >  看大盘

quant-beta-follow >
  📏 沪深300 PE(TTM): 13.67  |  5年分位: 94.9%  |  【高位】
  🏛️ 汇金14日: +44.32亿  |  信号: 【无操作】
  🎯 策略: 【观望偏空】持仓不动，适当降低仓位
```

---

## 工作流

基于 **LangGraph StateGraph** 的严格状态机：

```
START
  |
  v
[fetch_valuation]         获取沪深300 PE 5年分位 -> 高位/低位/中性
  |
  v
[fetch_huijin]            汇金代理ETF 14日主力资金流 -> 增持/减持/无操作
  |
  v
[decision_gate]           条件路由
  |                  \
  | (低位+增持        \  (无操作 / 信号不一致)
  |  高位+减持)        \
  v                     v
[fetch_etf_momentum]    [generate_report]
  |                       |
  v                       v
[generate_report]        END
  |
  v
 END
```

**条件路由逻辑：**
- 低位 + 汇金增持 → 继续分析 ETF 动量（潜在入场信号）
- 高位 + 汇金减持 → 继续分析 ETF 动量（潜在离场信号）
- 汇金无操作 / 信号不一致 → 跳过 ETF 分析，直接出结论

---

## 分析模块

| 节点 | 数据源 | 输出 |
|:----:|--------|------|
| 估值分析 | akshare `stock_index_pe_lg` (5100+ 条历史 PE) | PE 分位、估值区间 |
| 汇金动向 | 东方财富资金流 API (510050 / 510300 / 510500) | 14 日净流入、增减持信号 |
| ETF 动量 | 腾讯 K 线 API (沪深 300ETF 120 日日线) | 涨跌幅、MA 交叉、RSI、MACD、趋势 |

---

## 快速开始

```bash
# 一行命令，完整分析
cd skills/quant-beta-follow-skill/scripts && python3 beta_follow.py

# 显示每个节点执行详情
python3 beta_follow.py --verbose

# JSON 输出（方便下游处理）
python3 beta_follow.py --format json

# 自定义估值阈值
python3 beta_follow.py --high-pct 75 --low-pct 25
```

---

## 输出示例

```
==================================================
  Beta跟随策略分析报告
  2026-04-15 01:15:44
==================================================

一、大盘估值分析
  沪深300当前PE(TTM): 13.67
  5年历史分位: 94.9%
  估值区间: 【高位】
  → 估值处于历史高位，警惕回调风险

二、中央汇金动向（14日）
  信号: 【无操作】
  14日累计净流入: +44.32 亿元
    上证50ETF(510050):  +9.96亿, 正10天/负4天
    沪深300ETF(510300): +30.49亿, 正9天/负5天
    中证500ETF(510500):  +3.87亿, 正8天/负6天

三、策略决策
  市场高位+汇金无操作 → 跳过ETF分析

四、综合策略建议
  【观望偏空】大盘高估但汇金未减持，建议持仓不动、降低仓位

⚠ 仅供研究参考，非投资建议
```

当信号满足条件时（如低位 + 增持），报告会额外包含：

```
四、沪深300ETF动量分析
  最新价: 3.892
  5日涨跌幅: +1.23%  |  20日涨跌幅: +3.45%
  MA5/MA20: 金叉(多头)  (偏离 +0.82%)
  RSI(14): 58.3
  MACD: 多头 (DIF=0.0123, DEA=0.0098)
  趋势判断: 【上升趋势】

五、综合策略建议
  【积极做多】低估值+汇金增持+ETF上升趋势，三重利好共振
```

---

## 安装

### Claude Code

```bash
git clone https://github.com/CroTuyuzhe/quant-beta-follow-skill.git ~/.claude/skills/quant-beta-follow-skill
```

### OpenClaw

```bash
git clone https://github.com/CroTuyuzhe/quant-beta-follow-skill.git ~/.openclaw/workspace/skills/quant-beta-follow-skill
```

### 依赖安装

```bash
pip install akshare pandas numpy langgraph
```

---

## 项目结构

```
quant-beta-follow-skill/
├── SKILL.md                    # Skill 入口 & 触发条件
├── README.md                   # 项目文档
├── requirements.txt            # Python 依赖
└── scripts/
    ├── beta_follow.py          # LangGraph StateGraph 主流程
    └── data_sources.py         # 数据获取层（多源 fallback）
```

---

## 方法论

### 估值分位

- 数据：沪深300 历史滚动 PE（约 5100 个交易日）
- 计算：当前 PE 在近 5 年所有交易日中的百分位
- 阈值：>= 80% 为高位，<= 30% 为低位

### 汇金信号

- 代理：上证 50 ETF / 沪深 300 ETF / 中证 500 ETF 主力资金流
- 窗口：14 个交易日
- 判定：累计净流入 > 50 亿 且 >= 10 天为正 → 增持；反之 → 减持

### ETF 动量

- 涨跌幅：5 / 10 / 20 日收益率
- 均线交叉：MA5 vs MA20 偏离度
- RSI(14)：相对强弱指标
- MACD：DIF / DEA / 柱状线
- 趋势：MA5 > MA20 > MA60 且 RSI > 50 → 上升趋势

---

## 注意事项

- 汇金信号使用 ETF 主力资金流代理，包含其他大机构行为，存在噪声
- 估值分位基于 5 年历史 PE 计算，极端行情下分位可能失真
- akshare 偶有限流，内置自动重试（最多 3 次）
- 结论仅供研究参考，非投资建议

---

<div align="center">

MIT License &copy; [Eric](https://github.com/CroTuyuzhe)

</div>
