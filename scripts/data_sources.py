"""
Beta跟随策略 - 数据获取层
多源 fallback 设计：市场估值 / 汇金资金流 / ETF日线
"""

from __future__ import annotations

import json
import ssl
import time
import urllib.request
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
# 通用工具
# ============================================================

def _get_ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _fetch_url(url: str, timeout: int = 15, encoding: str = "utf-8",
               retries: int = 3) -> Optional[str]:
    """带重试的 URL 抓取"""
    ctx = _get_ssl_ctx()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                              "AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/120.0.0.0 Safari/537.36",
                "Referer": "https://finance.eastmoney.com/",
            })
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read().decode(encoding, errors="replace")
        except Exception:
            if attempt < retries - 1:
                time.sleep(1 * (attempt + 1))
    return None


def _safe_float(val, default: float = 0.0) -> float:
    if val is None or val == "" or val == "--" or val == "null":
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


# ============================================================
# 第一组：大盘估值数据
# ============================================================

def fetch_market_pe_history() -> Tuple[Optional[pd.DataFrame], str]:
    """
    获取沪深300历史PE数据，用于计算分位。
    主源: akshare stock_index_pe_lg
    备选: 腾讯实时PE（无历史）
    返回: (DataFrame[日期, PE], 数据来源名)
    """
    # 主源: akshare
    df, source = _fetch_pe_akshare()
    if df is not None and len(df) > 100:
        return df, source

    # 备选: 腾讯实时（只有当前值，用默认历史范围估算分位）
    pe = _fetch_pe_tencent()
    if pe is not None and pe > 0:
        return _build_fallback_pe_df(pe), "腾讯实时(估算分位)"

    return None, "无数据"


def _fetch_pe_akshare() -> Tuple[Optional[pd.DataFrame], str]:
    """akshare 获取沪深300历史PE"""
    try:
        import akshare as ak
        # 尝试 stock_index_pe_lg
        try:
            df = ak.stock_index_pe_lg(symbol="沪深300")
            if df is not None and len(df) > 0:
                # 列名: 日期, 指数, 静态市盈率, 滚动市盈率 等
                pe_col = None
                for col in ["滚动市盈率", "静态市盈率", "市盈率"]:
                    if col in df.columns:
                        pe_col = col
                        break
                if pe_col:
                    result = df[["日期", pe_col]].copy()
                    result.columns = ["date", "pe"]
                    result["pe"] = pd.to_numeric(result["pe"], errors="coerce")
                    result = result.dropna(subset=["pe"])
                    return result, f"akshare.stock_index_pe_lg({pe_col})"
        except Exception:
            pass

        # 备选 akshare 接口
        try:
            df = ak.stock_a_pe(market="沪深300")
            if df is not None and len(df) > 0:
                result = df.iloc[:, :2].copy()
                result.columns = ["date", "pe"]
                result["pe"] = pd.to_numeric(result["pe"], errors="coerce")
                result = result.dropna(subset=["pe"])
                return result, "akshare.stock_a_pe"
        except Exception:
            pass

    except ImportError:
        pass
    return None, ""


def _fetch_pe_tencent() -> Optional[float]:
    """腾讯API获取沪深300当前PE"""
    url = "https://qt.gtimg.cn/q=sh000300"
    text = _fetch_url(url, encoding="gbk")
    if not text:
        return None
    try:
        parts = text.split("~")
        if len(parts) > 39:
            pe = _safe_float(parts[39])
            if pe > 0:
                return pe
    except Exception:
        pass
    return None


def _build_fallback_pe_df(current_pe: float) -> pd.DataFrame:
    """
    无历史数据时，基于沪深300 PE经验范围 [8, 18] 构建估算分位。
    这是一个 fallback，精度有限。
    """
    # 沪深300近10年PE大致范围: 8-18，中位数约12
    dates = pd.date_range(end=datetime.now(), periods=1250, freq="D")
    # 用正态分布模拟历史PE
    np.random.seed(42)
    pe_sim = np.random.normal(loc=12.5, scale=2.5, size=len(dates))
    pe_sim = np.clip(pe_sim, 7, 20)
    # 替换最后一个为实际值
    pe_sim[-1] = current_pe
    return pd.DataFrame({"date": dates, "pe": pe_sim})


def compute_pe_percentile(pe_history: pd.DataFrame,
                          current_pe: float,
                          years: int = 5) -> float:
    """计算当前PE在近N年的分位数 (0-100)"""
    pe_history = pe_history.copy()
    pe_history["date"] = pd.to_datetime(pe_history["date"], errors="coerce")
    pe_history = pe_history.dropna(subset=["date"])

    cutoff = datetime.now() - timedelta(days=years * 365)
    recent = pe_history[pe_history["date"] >= cutoff]["pe"].dropna()

    if len(recent) < 30:
        recent = pe_history["pe"].dropna()

    if len(recent) == 0:
        return 50.0

    percentile = (recent < current_pe).mean() * 100
    return round(percentile, 1)


# ============================================================
# 第二组：汇金资金流向数据（ETF代理）
# ============================================================

HUIJIN_ETFS = {
    "510050": "上证50ETF",
    "510300": "沪深300ETF",
    "510500": "中证500ETF",
}


def fetch_huijin_fund_flow(days: int = 14) -> Tuple[Optional[Dict[str, pd.DataFrame]], str]:
    """
    获取汇金代理ETF近N日资金流向。
    主源: 东方财富资金流API
    备选: 腾讯K线量价分析
    返回: ({ETF代码: DataFrame}, 数据来源)
    """
    # 主源: 东方财富
    result, source = _fetch_flow_eastmoney(days)
    if result and any(len(df) > 0 for df in result.values()):
        return result, source

    # 备选: 腾讯K线量价异常检测
    result, source = _fetch_flow_tencent_proxy(days)
    if result:
        return result, source

    return None, "无数据"


def _fetch_flow_eastmoney(days: int = 14) -> Tuple[Optional[Dict[str, pd.DataFrame]], str]:
    """东方财富资金流向API"""
    result = {}
    for code, name in HUIJIN_ETFS.items():
        # 上海ETF: secid=1.{code}
        url = (
            f"https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get?"
            f"secid=1.{code}&fields1=f1,f2,f3,f7"
            f"&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64,f65"
            f"&lmt={days}&_={int(time.time() * 1000)}"
        )
        text = _fetch_url(url, timeout=10)
        if not text:
            continue
        try:
            data = json.loads(text)
            klines = data.get("data", {}).get("klines", [])
            if not klines:
                continue
            records = []
            for line in klines:
                parts = line.split(",")
                if len(parts) >= 4:
                    records.append({
                        "date": parts[0],
                        "main_net_flow": _safe_float(parts[1]),       # 主力净流入(元)
                        "mid_net_flow": _safe_float(parts[2]),        # 中单净流入
                        "small_net_flow": _safe_float(parts[3]),      # 小单净流入
                    })
            if records:
                result[code] = pd.DataFrame(records)
        except Exception:
            continue
        time.sleep(0.3)

    if result:
        return result, "东方财富资金流"
    return None, ""


def _fetch_flow_tencent_proxy(days: int = 14) -> Tuple[Optional[Dict[str, pd.DataFrame]], str]:
    """腾讯K线量价分析作为资金流的代理"""
    result = {}
    for code, name in HUIJIN_ETFS.items():
        url = (
            f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?"
            f"param=sh{code},day,,,{days + 30},qfq"
        )
        text = _fetch_url(url, encoding="utf-8")
        if not text:
            continue
        try:
            data = json.loads(text)
            stock_data = data.get("data", {}).get(f"sh{code}", {})
            klines = stock_data.get("qfqday", []) or stock_data.get("day", [])
            if not klines:
                continue
            records = []
            for k in klines:
                if len(k) >= 6:
                    records.append({
                        "date": k[0],
                        "open": _safe_float(k[1]),
                        "close": _safe_float(k[2]),
                        "high": _safe_float(k[3]),
                        "low": _safe_float(k[4]),
                        "volume": _safe_float(k[5]),
                    })
            if records:
                df = pd.DataFrame(records)
                # 量价异常: 用近14日成交量 vs 前30日均量估算资金流向
                if len(df) >= days + 10:
                    df["vol_ma30"] = df["volume"].rolling(30).mean()
                    df["price_chg"] = df["close"].pct_change()
                    recent = df.tail(days).copy()
                    # 量价: 放量上涨视为净流入
                    recent["main_net_flow"] = (
                        (recent["volume"] - recent["vol_ma30"]) *
                        np.sign(recent["price_chg"]) *
                        recent["close"] * 100  # 粗估金额
                    )
                    result[code] = recent[["date", "main_net_flow"]].copy()
        except Exception:
            continue
        time.sleep(0.3)

    if result:
        return result, "腾讯量价代理"
    return None, ""


def classify_huijin_signal(
    flows: Dict[str, pd.DataFrame],
    inflow_threshold: float = 5e9,
    day_threshold: int = 10,
) -> Tuple[str, Dict]:
    """
    判断汇金动向。
    inflow_threshold: 累计净流入阈值(元)，默认50亿
    day_threshold: 一致方向天数阈值，默认10天(共14天)
    返回: (信号, 详情dict)
    """
    total_flow = 0.0
    positive_days = 0
    negative_days = 0
    total_days = 0
    per_etf = {}

    for code, df in flows.items():
        if "main_net_flow" not in df.columns:
            continue
        net = df["main_net_flow"].sum()
        pos = (df["main_net_flow"] > 0).sum()
        neg = (df["main_net_flow"] < 0).sum()
        total_flow += net
        positive_days += pos
        negative_days += neg
        total_days += len(df)
        per_etf[code] = {
            "name": HUIJIN_ETFS.get(code, code),
            "cumulative_net_flow": round(net / 1e8, 2),  # 亿元
            "positive_days": int(pos),
            "negative_days": int(neg),
        }

    avg_positive = positive_days / max(len(flows), 1)
    avg_negative = negative_days / max(len(flows), 1)

    detail = {
        "total_net_flow_yi": round(total_flow / 1e8, 2),
        "per_etf": per_etf,
    }

    if total_flow > inflow_threshold and avg_positive >= day_threshold:
        return "增持", detail
    elif total_flow < -inflow_threshold and avg_negative >= day_threshold:
        return "减持", detail
    else:
        return "无操作", detail


# ============================================================
# 第三组：沪深300ETF 日线与动量
# ============================================================

def fetch_etf_kline(code: str = "510300", days: int = 120) -> Tuple[Optional[pd.DataFrame], str]:
    """
    获取ETF日线数据。
    主源: 腾讯K线API
    备选: akshare
    返回: (DataFrame[date,open,close,high,low,volume], 来源)
    """
    # 主源: 腾讯
    df = _fetch_kline_tencent(code, days)
    if df is not None and len(df) >= 20:
        return df, "腾讯K线"

    # 备选: akshare
    df = _fetch_kline_akshare(code, days)
    if df is not None and len(df) >= 20:
        return df, "akshare"

    return None, "无数据"


def _fetch_kline_tencent(code: str, days: int) -> Optional[pd.DataFrame]:
    url = (
        f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?"
        f"param=sh{code},day,,,{days},qfq"
    )
    text = _fetch_url(url, encoding="utf-8")
    if not text:
        return None
    try:
        data = json.loads(text)
        stock_data = data.get("data", {}).get(f"sh{code}", {})
        klines = stock_data.get("qfqday", []) or stock_data.get("day", [])
        if not klines:
            return None
        records = []
        for k in klines:
            if len(k) >= 6:
                records.append({
                    "date": k[0],
                    "open": _safe_float(k[1]),
                    "close": _safe_float(k[2]),
                    "high": _safe_float(k[3]),
                    "low": _safe_float(k[4]),
                    "volume": _safe_float(k[5]),
                })
        return pd.DataFrame(records) if records else None
    except Exception:
        return None


def _fetch_kline_akshare(code: str, days: int) -> Optional[pd.DataFrame]:
    try:
        import akshare as ak
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=days * 2)).strftime("%Y%m%d")
        df = ak.fund_etf_hist_em(
            symbol=code, period="daily",
            start_date=start_date, end_date=end_date, adjust="qfq"
        )
        if df is not None and len(df) > 0:
            result = df[["日期", "开盘", "收盘", "最高", "最低", "成交量"]].copy()
            result.columns = ["date", "open", "close", "high", "low", "volume"]
            for col in ["open", "close", "high", "low", "volume"]:
                result[col] = pd.to_numeric(result[col], errors="coerce")
            return result.dropna()
    except Exception:
        pass
    return None


def compute_etf_momentum(df: pd.DataFrame) -> Dict:
    """
    计算ETF动量指标：涨跌幅、均线交叉、RSI、MACD、趋势判断
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    latest = close.iloc[-1]
    result = {}

    # --- 涨跌幅 ---
    for window in [5, 10, 20]:
        if len(close) > window:
            chg = (close.iloc[-1] / close.iloc[-1 - window] - 1) * 100
            result[f"ret_{window}d"] = round(chg, 2)

    # --- 均线 ---
    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()

    result["ma5"] = round(ma5.iloc[-1], 3) if not np.isnan(ma5.iloc[-1]) else None
    result["ma20"] = round(ma20.iloc[-1], 3) if not np.isnan(ma20.iloc[-1]) else None
    result["ma60"] = round(ma60.iloc[-1], 3) if len(close) >= 60 and not np.isnan(ma60.iloc[-1]) else None

    # MA交叉信号
    if result["ma5"] and result["ma20"]:
        cross = (result["ma5"] - result["ma20"]) / result["ma20"] * 100
        result["ma_cross_pct"] = round(cross, 2)
        result["ma_cross_signal"] = "金叉(多头)" if cross > 0 else "死叉(空头)"

    # --- RSI(14) ---
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    rsi = 100 - 100 / (1 + rs)
    rsi_val = rsi.iloc[-1]
    result["rsi_14"] = round(rsi_val, 1) if not np.isnan(rsi_val) else None

    # --- MACD ---
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9).mean()
    macd_hist = (dif - dea) * 2

    result["macd_dif"] = round(dif.iloc[-1], 4)
    result["macd_dea"] = round(dea.iloc[-1], 4)
    result["macd_hist"] = round(macd_hist.iloc[-1], 4)
    result["macd_signal"] = "多头" if macd_hist.iloc[-1] > 0 else "空头"

    # --- 趋势判断 ---
    trend = "震荡"
    if result["ma60"] is not None:
        if (result["ma5"] and result["ma20"] and
            result["ma5"] > result["ma20"] > result["ma60"] and
            result.get("rsi_14", 50) > 50):
            trend = "上升趋势"
        elif (result["ma5"] and result["ma20"] and
              result["ma5"] < result["ma20"] < result["ma60"] and
              result.get("rsi_14", 50) < 50):
            trend = "下降趋势"
    elif result["ma5"] and result["ma20"]:
        if result["ma5"] > result["ma20"] and result.get("rsi_14", 50) > 55:
            trend = "上升趋势"
        elif result["ma5"] < result["ma20"] and result.get("rsi_14", 50) < 45:
            trend = "下降趋势"

    result["trend"] = trend
    result["latest_price"] = round(latest, 3)

    return result
