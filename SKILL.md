---
name: quant-beta-follow
description: |
  Beta跟随策略分析。当用户说"beta策略"、"基本面分析"、"了解大盘行情"、"分析市场"、"看大盘"、"大盘估值"、"汇金动向"时触发。
  基于LangGraph状态机工作流：获取大盘估值分位 → 检测汇金14日动向 → 条件性分析沪深300ETF动量 → 生成完整策略报告。
  三层信号联动决策：估值高低 × 汇金增减 × ETF趋势。
---

# Beta跟随策略分析

## 快速使用

```bash
cd {baseDir}/scripts && python3 beta_follow.py
```

带参数运行：

```bash
# 显示每个节点执行详情
python3 beta_follow.py --verbose

# 输出JSON格式
python3 beta_follow.py --format json

# 自定义估值阈值
python3 beta_follow.py --high-pct 75 --low-pct 25
```

## 工作流

```
[获取大盘估值] → [获取汇金14日动向] → [决策门]
  ├─ 低位+增持 / 高位+减持 → [分析沪深300ETF动量] → [生成报告]
  └─ 无操作 / 信号不一致 → [生成报告]
```

## 输出格式

报告按以下结构输出：

```
一、大盘估值分析（PE分位数、估值区间）
二、中央汇金动向（14日资金流、各ETF明细）
三、策略决策（是否继续分析ETF）
四、沪深300ETF动量分析（满足条件时展示：涨跌幅、均线、RSI、MACD、趋势）
五、综合策略建议（做多/观望/减仓）
```

## 数据源

- **估值数据:** akshare `stock_index_pe_lg`（沪深300历史PE，约5100条）
- **汇金代理:** 东方财富资金流API（510050/510300/510500 主力净流入）
- **ETF日线:** 腾讯K线API `web.ifzq.gtimg.cn`（沪深300ETF 120日日线）

依赖：`pip install akshare pandas numpy langgraph`

## 注意事项

- 汇金信号使用ETF主力资金流代理，包含其他大机构行为，存在噪声
- 估值分位基于5年历史PE计算，极端行情下分位可能失真
- 结论仅供研究参考，非投资建议
