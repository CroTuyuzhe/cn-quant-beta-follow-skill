#!/usr/bin/env python3
"""
Beta跟随策略分析 - LangGraph StateGraph 实现

工作流:
  START → fetch_valuation → fetch_huijin → decision_gate
    ├─ (低位+增持 | 高位+减持) → fetch_etf_momentum → generate_report → END
    └─ (无操作 | 信号不一致) → generate_report → END
"""

from __future__ import annotations

import argparse
import json
import operator
import sys
from datetime import datetime
from typing import Annotated, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph

from data_sources import (
    classify_huijin_signal,
    compute_etf_momentum,
    compute_pe_percentile,
    fetch_etf_kline,
    fetch_huijin_fund_flow,
    fetch_market_pe_history,
)


# ============================================================
# 状态定义
# ============================================================

class BetaFollowState(TypedDict):
    # 节点1: 大盘估值
    market_pe: Optional[float]
    market_pe_percentile: Optional[float]
    market_zone: Optional[str]            # "高位" | "低位" | "中性"
    valuation_detail: Optional[Dict]

    # 节点2: 汇金动向
    huijin_signal: Optional[str]          # "增持" | "减持" | "无操作"
    huijin_detail: Optional[Dict]

    # 决策门
    should_analyze_etf: bool
    gate_reason: Optional[str]

    # 节点4: ETF动量
    etf_momentum: Optional[Dict]
    etf_trend: Optional[str]              # "上升趋势" | "下降趋势" | "震荡"

    # 最终报告
    report: Optional[str]

    # 元数据
    errors: Annotated[List[str], operator.add]
    timestamp: Optional[str]
    verbose: bool


# ============================================================
# 节点函数
# ============================================================

def node_fetch_valuation(state: BetaFollowState) -> Dict:
    """节点1: 获取大盘估值，判断高位/低位"""
    verbose = state.get("verbose", False)
    if verbose:
        print("\n[节点1] 获取大盘估值...")

    errors = []
    pe_history, source = fetch_market_pe_history()

    if pe_history is None or len(pe_history) == 0:
        errors.append("估值数据获取失败")
        return {
            "market_pe": None,
            "market_pe_percentile": None,
            "market_zone": "中性",
            "valuation_detail": {"source": "无数据", "error": True},
            "errors": errors,
        }

    current_pe = pe_history["pe"].iloc[-1]
    pct_5y = compute_pe_percentile(pe_history, current_pe, years=5)

    # 分类: >=80 高位, <=30 低位, 其他 中性
    if pct_5y >= 80:
        zone = "高位"
    elif pct_5y <= 30:
        zone = "低位"
    else:
        zone = "中性"

    detail = {
        "source": source,
        "current_pe": round(current_pe, 2),
        "percentile_5y": pct_5y,
        "total_records": len(pe_history),
    }

    if verbose:
        print(f"  数据源: {source}")
        print(f"  当前PE: {current_pe:.2f}, 5年分位: {pct_5y:.1f}%")
        print(f"  估值区间: 【{zone}】")

    return {
        "market_pe": round(current_pe, 2),
        "market_pe_percentile": pct_5y,
        "market_zone": zone,
        "valuation_detail": detail,
        "errors": errors,
    }


def node_fetch_huijin(state: BetaFollowState) -> Dict:
    """节点2: 获取汇金14日动向"""
    verbose = state.get("verbose", False)
    if verbose:
        print("\n[节点2] 获取汇金14日资金流向...")

    errors = []
    flows, source = fetch_huijin_fund_flow(days=14)

    if flows is None:
        errors.append("汇金资金流数据获取失败")
        return {
            "huijin_signal": "无操作",
            "huijin_detail": {"source": "无数据", "error": True},
            "errors": errors,
        }

    signal, detail = classify_huijin_signal(flows)
    detail["source"] = source

    if verbose:
        print(f"  数据源: {source}")
        print(f"  累计净流入: {detail.get('total_net_flow_yi', 0):.2f} 亿元")
        for code, info in detail.get("per_etf", {}).items():
            print(f"    {info['name']}: 净流入 {info['cumulative_net_flow']:.2f}亿, "
                  f"正{info['positive_days']}天/负{info['negative_days']}天")
        print(f"  汇金信号: 【{signal}】")

    return {
        "huijin_signal": signal,
        "huijin_detail": detail,
        "errors": errors,
    }


def node_decision_gate(state: BetaFollowState) -> Dict:
    """决策门: 判断是否需要继续分析ETF动量"""
    verbose = state.get("verbose", False)
    zone = state.get("market_zone", "中性")
    signal = state.get("huijin_signal", "无操作")

    proceed = False
    if zone == "低位" and signal == "增持":
        proceed = True
        reason = "低位+汇金增持 → 潜在入场信号，继续分析ETF动量"
    elif zone == "高位" and signal == "减持":
        proceed = True
        reason = "高位+汇金减持 → 潜在离场信号，继续分析ETF动量"
    elif signal == "无操作":
        reason = f"市场{zone}+汇金无操作 → 跳过ETF分析，直接出结论"
    else:
        reason = f"市场{zone}+汇金{signal} → 信号不一致，跳过ETF分析"

    if verbose:
        print(f"\n[决策门] {reason}")
        print(f"  继续分析ETF: {'是' if proceed else '否'}")

    return {
        "should_analyze_etf": proceed,
        "gate_reason": reason,
        "errors": [],
    }


def node_fetch_etf_momentum(state: BetaFollowState) -> Dict:
    """节点4: 获取沪深300ETF动量"""
    verbose = state.get("verbose", False)
    if verbose:
        print("\n[节点4] 获取沪深300ETF动量...")

    errors = []
    df, source = fetch_etf_kline("510300", days=120)

    if df is None or len(df) < 20:
        errors.append("ETF日线数据获取失败")
        return {
            "etf_momentum": None,
            "etf_trend": "震荡",
            "errors": errors,
        }

    momentum = compute_etf_momentum(df)
    trend = momentum.get("trend", "震荡")

    if verbose:
        print(f"  数据源: {source}, 共{len(df)}根K线")
        print(f"  最新价: {momentum.get('latest_price')}")
        for w in [5, 10, 20]:
            key = f"ret_{w}d"
            if key in momentum:
                print(f"  {w}日涨跌: {momentum[key]:+.2f}%")
        print(f"  RSI(14): {momentum.get('rsi_14')}")
        print(f"  MACD: {momentum.get('macd_signal')} (DIF={momentum.get('macd_dif')}, DEA={momentum.get('macd_dea')})")
        print(f"  均线: {momentum.get('ma_cross_signal', 'N/A')}")
        print(f"  趋势判断: 【{trend}】")

    return {
        "etf_momentum": momentum,
        "etf_trend": trend,
        "errors": errors,
    }


def node_generate_report(state: BetaFollowState) -> Dict:
    """最终节点: 生成策略报告"""
    verbose = state.get("verbose", False)
    if verbose:
        print("\n[报告] 生成策略报告...")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []

    lines.append("=" * 50)
    lines.append("  Beta跟随策略分析报告")
    lines.append(f"  {ts}")
    lines.append("=" * 50)

    # 一、大盘估值
    lines.append("")
    lines.append("一、大盘估值分析")
    lines.append("-" * 40)
    detail = state.get("valuation_detail") or {}
    pe = state.get("market_pe")
    pct = state.get("market_pe_percentile")
    zone = state.get("market_zone", "中性")

    if pe:
        lines.append(f"  沪深300当前PE(TTM): {pe}")
        lines.append(f"  5年历史分位: {pct:.1f}%")
        lines.append(f"  估值区间: 【{zone}】")
        if pct >= 80:
            lines.append("  → 估值处于历史高位，警惕回调风险")
        elif pct <= 30:
            lines.append("  → 估值处于历史低位，具备安全边际")
        else:
            lines.append("  → 估值处于合理区间")
    else:
        lines.append("  估值数据获取失败，默认中性")

    lines.append(f"  数据源: {detail.get('source', 'N/A')}")

    # 二、汇金动向
    lines.append("")
    lines.append("二、中央汇金动向（14日）")
    lines.append("-" * 40)
    h_signal = state.get("huijin_signal", "无操作")
    h_detail = state.get("huijin_detail") or {}
    lines.append(f"  信号: 【{h_signal}】")

    total_flow = h_detail.get("total_net_flow_yi", 0)
    lines.append(f"  14日累计净流入: {total_flow:+.2f} 亿元")

    per_etf = h_detail.get("per_etf", {})
    if per_etf:
        lines.append("  各ETF明细:")
        for code, info in per_etf.items():
            lines.append(
                f"    {info['name']}({code}): "
                f"净流入 {info['cumulative_net_flow']:+.2f}亿, "
                f"正{info['positive_days']}天/负{info['negative_days']}天"
            )
    lines.append(f"  数据源: {h_detail.get('source', 'N/A')}")

    # 三、策略决策
    lines.append("")
    lines.append("三、策略决策")
    lines.append("-" * 40)
    lines.append(f"  {state.get('gate_reason', '无决策信息')}")

    # 四、ETF动量（仅满足条件时展示）
    momentum = state.get("etf_momentum")
    etf_trend = state.get("etf_trend")
    if momentum:
        lines.append("")
        lines.append("四、沪深300ETF动量分析")
        lines.append("-" * 40)
        lines.append(f"  最新价: {momentum.get('latest_price')}")
        for w in [5, 10, 20]:
            key = f"ret_{w}d"
            if key in momentum:
                lines.append(f"  {w}日涨跌幅: {momentum[key]:+.2f}%")
        lines.append(f"  MA5/MA20: {momentum.get('ma_cross_signal', 'N/A')} "
                      f"(偏离 {momentum.get('ma_cross_pct', 0):+.2f}%)")
        lines.append(f"  RSI(14): {momentum.get('rsi_14', 'N/A')}")
        lines.append(f"  MACD: {momentum.get('macd_signal', 'N/A')} "
                      f"(DIF={momentum.get('macd_dif', 0):.4f}, "
                      f"DEA={momentum.get('macd_dea', 0):.4f}, "
                      f"柱={momentum.get('macd_hist', 0):.4f})")
        lines.append(f"  趋势判断: 【{etf_trend}】")

    # 五、综合策略建议
    lines.append("")
    section = "五" if momentum else "四"
    lines.append(f"{section}、综合策略建议")
    lines.append("-" * 40)
    recommendation = _generate_recommendation(state)
    lines.append(f"  {recommendation}")

    # 警告
    errors = state.get("errors", [])
    if errors:
        lines.append("")
        lines.append("⚠ 数据警告:")
        for err in errors:
            lines.append(f"  - {err}")

    lines.append("")
    lines.append("⚠ 仅供研究参考，非投资建议")
    lines.append("=" * 50)

    report = "\n".join(lines)
    return {
        "report": report,
        "timestamp": ts,
        "errors": [],
    }


def _generate_recommendation(state: BetaFollowState) -> str:
    """基于所有信号生成最终策略建议"""
    zone = state.get("market_zone", "中性")
    signal = state.get("huijin_signal", "无操作")
    momentum = state.get("etf_momentum")
    trend = state.get("etf_trend")

    # 信号不一致或无操作
    if signal == "无操作":
        if zone == "低位":
            return "【观望偏多】大盘低估但汇金未行动，可小仓位左侧布局，等待汇金确认信号"
        elif zone == "高位":
            return "【观望偏空】大盘高估但汇金未减持，暂无明确方向，建议持仓不动、降低仓位"
        else:
            return "【中性观望】大盘估值合理+汇金无操作，维持现有仓位，等待方向明确"

    # 低位+增持
    if zone == "低位" and signal == "增持":
        if trend == "上升趋势":
            return "【积极做多】低估值+汇金增持+ETF上升趋势，三重利好共振，建议加仓"
        elif trend == "下降趋势":
            return "【谨慎做多】低估值+汇金增持，但ETF仍在下跌，建议分批建仓、设止损"
        else:
            return "【适度做多】低估值+汇金增持+ETF震荡，信号偏多，可适当加仓"

    # 高位+减持
    if zone == "高位" and signal == "减持":
        if trend == "下降趋势":
            return "【积极减仓】高估值+汇金减持+ETF下降趋势，三重利空共振，建议大幅减仓"
        elif trend == "上升趋势":
            return "【逐步减仓】高估值+汇金减持，ETF仍在上涨但动能存疑，建议逢高减仓"
        else:
            return "【适度减仓】高估值+汇金减持+ETF震荡，信号偏空，建议减持部分仓位"

    # 其他信号组合
    if zone == "低位" and signal == "减持":
        return "【谨慎观望】大盘低估但汇金减持，信号矛盾，不宜重仓，等待信号一致"
    if zone == "高位" and signal == "增持":
        return "【谨慎观望】大盘高估但汇金增持，可能政策托底，不宜追高也不急减仓"
    if zone == "中性":
        return f"【中性观望】大盘估值中性+汇金{signal}，方向不明确，维持现有策略"

    return "【中性观望】信号不足以形成明确方向判断"


# ============================================================
# 路由函数
# ============================================================

def route_after_gate(state: BetaFollowState) -> str:
    """条件路由: 决策门之后走哪条路"""
    if state.get("should_analyze_etf", False):
        return "fetch_etf_momentum"
    return "generate_report"


# ============================================================
# 图构建
# ============================================================

def build_graph() -> StateGraph:
    """构建 LangGraph StateGraph"""
    graph = StateGraph(BetaFollowState)

    # 添加节点
    graph.add_node("fetch_valuation", node_fetch_valuation)
    graph.add_node("fetch_huijin", node_fetch_huijin)
    graph.add_node("decision_gate", node_decision_gate)
    graph.add_node("fetch_etf_momentum", node_fetch_etf_momentum)
    graph.add_node("generate_report", node_generate_report)

    # 添加边
    graph.set_entry_point("fetch_valuation")
    graph.add_edge("fetch_valuation", "fetch_huijin")
    graph.add_edge("fetch_huijin", "decision_gate")

    # 条件路由
    graph.add_conditional_edges(
        "decision_gate",
        route_after_gate,
        {
            "fetch_etf_momentum": "fetch_etf_momentum",
            "generate_report": "generate_report",
        },
    )

    graph.add_edge("fetch_etf_momentum", "generate_report")
    graph.add_edge("generate_report", END)

    return graph


# ============================================================
# CLI 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Beta跟随策略分析 (LangGraph)")
    parser.add_argument("--format", choices=["text", "json"], default="text",
                        help="输出格式 (default: text)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="显示每个节点的执行详情")
    parser.add_argument("--high-pct", type=float, default=80,
                        help="高估分位阈值 (default: 80)")
    parser.add_argument("--low-pct", type=float, default=30,
                        help="低估分位阈值 (default: 30)")
    args = parser.parse_args()

    if args.verbose:
        print("=" * 50)
        print("  Beta跟随策略 - LangGraph StateGraph")
        print("=" * 50)

    # 构建并编译图
    graph = build_graph()
    app = graph.compile()

    # 初始状态
    initial_state = {
        "market_pe": None,
        "market_pe_percentile": None,
        "market_zone": None,
        "valuation_detail": None,
        "huijin_signal": None,
        "huijin_detail": None,
        "should_analyze_etf": False,
        "gate_reason": None,
        "etf_momentum": None,
        "etf_trend": None,
        "report": None,
        "errors": [],
        "timestamp": None,
        "verbose": args.verbose,
    }

    # 执行图
    result = app.invoke(initial_state)

    # 输出
    if args.format == "json":
        output = {
            "market_pe": result.get("market_pe"),
            "market_pe_percentile": result.get("market_pe_percentile"),
            "market_zone": result.get("market_zone"),
            "huijin_signal": result.get("huijin_signal"),
            "huijin_detail": result.get("huijin_detail"),
            "should_analyze_etf": result.get("should_analyze_etf"),
            "gate_reason": result.get("gate_reason"),
            "etf_momentum": result.get("etf_momentum"),
            "etf_trend": result.get("etf_trend"),
            "timestamp": result.get("timestamp"),
            "errors": result.get("errors", []),
            "report": result.get("report"),
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print(result.get("report", "报告生成失败"))


if __name__ == "__main__":
    main()
