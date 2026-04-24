# -*- coding: utf-8 -*-
"""
===================================
K线形态识别 - 趋势线 / 三角形 / 突破
===================================

目标形态：
    1. 上升三角形（Ascending Triangle）
       - 上轨：水平压力线（多次触及同一高点）
       - 下轨：上升支撑线（低点逐个抬高）
       - 末端向上突破水平颈线，通常伴随放量
    2. 下降趋势线 + 水平底（Descending Trendline Break）
       - 上轨：下降压力线（高点逐个降低）
       - 下轨：水平支撑线（低点在同一水平带）
       - 末端向上刺穿下降压力线，通常伴随放量

算法思路：
    步骤 1：寻找摆动高低点 Pivots（左右 k 根比较）
    步骤 2：对最近 N 根窗口内的 pivot 做最小二乘拟合，得两条趋势线
    步骤 3：按模板匹配斜率 / 收敛 / 触点数
    步骤 4：结合收盘价 + 成交量判断是否突破
    步骤 5：综合打分
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ----------------------------- 数据结构 ----------------------------- #

class PatternType(Enum):
    """形态枚举"""
    ASCENDING_TRIANGLE = "上升三角形"
    DESCENDING_TRENDLINE_BREAK = "下降趋势线突破"
    NONE = "无形态"


@dataclass
class TrendLine:
    """拟合出的趋势线"""
    slope: float                    # 每根K线的斜率（价格单位/bar）
    intercept: float                # 截距（以窗口起点为 x=0）
    slope_pct: float                # 换算成百分比斜率：slope / 均价
    r_squared: float                # 拟合优度
    touch_count: int                # 触线点数量
    points: List[Tuple[int, float]] = field(default_factory=list)  # (x_idx, price)

    def value_at(self, x: int) -> float:
        """返回直线在 x 位置的值"""
        return self.slope * x + self.intercept


@dataclass
class PatternMatch:
    """单个形态识别结果"""
    pattern_type: PatternType
    start_idx: int                  # 形态起点（窗口内索引）
    end_idx: int                    # 形态终点
    upper_line: Optional[TrendLine] = None
    lower_line: Optional[TrendLine] = None

    breakout: bool = False          # 是否出现突破
    breakout_volume_ratio: float = 0.0  # 突破当日量比
    breakout_pct: float = 0.0       # 突破幅度（相对颈线）

    score: float = 0.0              # 综合评分 0~100
    reasons: List[str] = field(default_factory=list)


@dataclass
class DetectResult:
    """一次检测的结果集合"""
    matches: List[PatternMatch] = field(default_factory=list)

    @property
    def best(self) -> Optional[PatternMatch]:
        if not self.matches:
            return None
        return max(self.matches, key=lambda m: m.score)


# ----------------------------- 检测器主体 ----------------------------- #

class PatternDetector:
    """
    形态识别器

    关键参数（按品种/周期可调）：
        pivot_k:            pivot 左右比较窗口（越大形态越"干净"）
        window:             最近多少根K线内做形态识别
        min_pattern_bars:   形态最短跨度（低于此值忽略，防噪声）
        flat_slope_pct:     认定"水平"的斜率阈值（按百分比/根）
        min_touches:        每条趋势线最少触线点
        touch_tolerance:    触线点到直线的最大相对距离
        volume_ratio:       突破放量判定（当日量/窗口均量）
        breakout_pct:       突破幅度最小比例
    """

    def __init__(
        self,
        pivot_k: int = 3,
        window: int = 80,
        min_pattern_bars: int = 20,
        flat_slope_pct: float = 0.0015,   # 0.15% / 根
        min_touches: int = 2,
        touch_tolerance: float = 0.015,   # 1.5%
        volume_ratio: float = 1.5,
        breakout_pct: float = 0.005,      # 0.5%
    ) -> None:
        self.pivot_k = pivot_k
        self.window = window
        self.min_pattern_bars = min_pattern_bars
        self.flat_slope_pct = flat_slope_pct
        self.min_touches = min_touches
        self.touch_tolerance = touch_tolerance
        self.volume_ratio = volume_ratio
        self.breakout_pct = breakout_pct

    # ------------- 对外入口 ------------- #

    def detect(self, df: pd.DataFrame) -> DetectResult:
        """在给定 DataFrame 上检测形态

        Args:
            df: 至少包含 high, low, close, volume 列，按时间升序
        """
        result = DetectResult()
        if df is None or df.empty or len(df) < self.min_pattern_bars + self.pivot_k * 2:
            return result

        # 只在最近 window 根里找形态
        sub = df.tail(self.window).reset_index(drop=True).copy()

        highs = sub["high"].to_numpy(dtype=float)
        lows = sub["low"].to_numpy(dtype=float)
        closes = sub["close"].to_numpy(dtype=float)
        volumes = sub["volume"].to_numpy(dtype=float)

        pivot_highs = self._find_pivots(highs, mode="high")
        pivot_lows = self._find_pivots(lows, mode="low")

        # 只保留"足够极端"的 pivot：上轨用前 top_ratio 的高 pivot，
        # 下轨用后 top_ratio 的低 pivot，避免中间小摆动把趋势线拉平
        pivot_highs = self._filter_extreme(pivot_highs, keep_high=True)
        pivot_lows = self._filter_extreme(pivot_lows, keep_high=False)

        if len(pivot_highs) < self.min_touches or len(pivot_lows) < self.min_touches:
            return result

        # 共同的起止区间：用最早 pivot 到当前 bar
        start_idx = min(pivot_highs[0][0], pivot_lows[0][0])
        end_idx = len(sub) - 1
        if end_idx - start_idx + 1 < self.min_pattern_bars:
            return result

        upper = self._fit_line_robust(pivot_highs, start_idx, side="upper")
        lower = self._fit_line_robust(pivot_lows, start_idx, side="lower")

        if upper is None or lower is None:
            return result

        avg_price = float(np.mean(closes[start_idx:end_idx + 1]))
        upper.slope_pct = upper.slope / avg_price if avg_price else 0.0
        lower.slope_pct = lower.slope / avg_price if avg_price else 0.0

        # 匹配 "上升三角形"
        asc = self._match_ascending_triangle(
            upper, lower, start_idx, end_idx, closes, volumes, avg_price
        )
        if asc is not None:
            result.matches.append(asc)

        # 匹配 "下降趋势线突破"
        desc = self._match_descending_break(
            upper, lower, start_idx, end_idx, closes, volumes, avg_price
        )
        if desc is not None:
            result.matches.append(desc)

        return result

    # ------------- 摆动高低点 ------------- #

    def _find_pivots(
        self, series: np.ndarray, mode: str
    ) -> List[Tuple[int, float]]:
        """寻找 pivot 点：左右 pivot_k 根都比自己低(高)即为 swing high(low)"""
        k = self.pivot_k
        pivots: List[Tuple[int, float]] = []
        n = len(series)
        for i in range(k, n - k):
            window = series[i - k:i + k + 1]
            center = series[i]
            if mode == "high" and center == window.max() and center > window[0] and center >= window[-1]:
                pivots.append((i, float(center)))
            elif mode == "low" and center == window.min() and center < window[0] and center <= window[-1]:
                pivots.append((i, float(center)))
        return pivots

    # ------------- pivot 极值筛选 ------------- #

    def _filter_extreme(
        self,
        pivots: List[Tuple[int, float]],
        keep_high: bool,
        top_ratio: float = 0.6,
    ) -> List[Tuple[int, float]]:
        """只保留"偏极端"的 pivot，避免中间小波动拖平趋势线。

        对 swing high：只保留价格排在前 top_ratio 的点；
        对 swing low ：只保留价格排在后 top_ratio 的点（即更低的那部分）。
        """
        if len(pivots) <= self.min_touches:
            return pivots
        prices = np.array([p[1] for p in pivots], dtype=float)
        if keep_high:
            threshold = np.quantile(prices, 1 - top_ratio)
            return [p for p in pivots if p[1] >= threshold]
        else:
            threshold = np.quantile(prices, top_ratio)
            return [p for p in pivots if p[1] <= threshold]

    # ------------- 趋势线拟合 ------------- #

    def _fit_line_robust(
        self,
        pivots: List[Tuple[int, float]],
        origin: int,
        side: str,
        iterations: int = 3,
    ) -> Optional[TrendLine]:
        """单侧鲁棒拟合

        上轨：迭代剔除"远低于当前拟合线"的点，让直线收敛到真正的高包络；
        下轨：迭代剔除"远高于当前拟合线"的点，收敛到低包络。
        """
        current = list(pivots)
        line: Optional[TrendLine] = self._fit_line(current, origin)
        for _ in range(iterations):
            if line is None or len(current) <= self.min_touches:
                break

            xs = np.array([p[0] - origin for p in current], dtype=float)
            ys = np.array([p[1] for p in current], dtype=float)
            y_hat = line.slope * xs + line.intercept
            mean_price = float(ys.mean()) if len(ys) else 1.0
            residuals = (ys - y_hat) / mean_price

            if side == "upper":
                # 保留"在线上或略低于线"的点：低于线过多的点被剔除
                mask = residuals >= -self.touch_tolerance
            else:
                mask = residuals <= self.touch_tolerance

            new_points = [pt for pt, keep in zip(current, mask) if keep]
            if len(new_points) == len(current) or len(new_points) < self.min_touches:
                break
            current = new_points
            line = self._fit_line(current, origin)

        return line

    def _fit_line(
        self, pivots: List[Tuple[int, float]], origin: int
    ) -> Optional[TrendLine]:
        """对 pivot 点做最小二乘拟合，x 相对 origin 平移"""
        if len(pivots) < self.min_touches:
            return None

        xs = np.array([p[0] - origin for p in pivots], dtype=float)
        ys = np.array([p[1] for p in pivots], dtype=float)

        slope, intercept = np.polyfit(xs, ys, 1)
        y_hat = slope * xs + intercept

        ss_res = float(np.sum((ys - y_hat) ** 2))
        ss_tot = float(np.sum((ys - ys.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-9 else 1.0

        # 统计真实"触线"点数：距离 / 均价 < 容差
        mean_price = float(ys.mean()) if len(ys) else 1.0
        touches = int(np.sum(np.abs(ys - y_hat) / mean_price <= self.touch_tolerance))

        return TrendLine(
            slope=float(slope),
            intercept=float(intercept),
            slope_pct=0.0,  # 上层填充
            r_squared=float(r2),
            touch_count=touches,
            points=pivots,
        )

    # ------------- 形态匹配：上升三角形 ------------- #

    def _match_ascending_triangle(
        self,
        upper: TrendLine,
        lower: TrendLine,
        start_idx: int,
        end_idx: int,
        closes: np.ndarray,
        volumes: np.ndarray,
        avg_price: float,
    ) -> Optional[PatternMatch]:
        # 必须：上轨近似水平，下轨向上，两线收敛
        if abs(upper.slope_pct) > self.flat_slope_pct:
            return None
        if lower.slope_pct <= self.flat_slope_pct:
            return None
        if lower.slope >= upper.slope:
            # 没有收敛（下轨应该比上轨更陡地向上）
            if not (lower.slope > 0 and abs(upper.slope) < abs(lower.slope)):
                return None
        if upper.touch_count < self.min_touches or lower.touch_count < self.min_touches:
            return None

        neckline = upper.value_at(end_idx - start_idx)
        match = PatternMatch(
            pattern_type=PatternType.ASCENDING_TRIANGLE,
            start_idx=start_idx,
            end_idx=end_idx,
            upper_line=upper,
            lower_line=lower,
        )

        # 突破判定：最近收盘价 > 水平颈线 * (1 + breakout_pct)
        last_close = float(closes[end_idx])
        match.breakout_pct = (last_close - neckline) / neckline if neckline else 0.0
        vol_ma = float(np.mean(volumes[max(0, end_idx - 20):end_idx])) if end_idx >= 5 else 0.0
        match.breakout_volume_ratio = (
            float(volumes[end_idx]) / vol_ma if vol_ma > 0 else 0.0
        )
        match.breakout = (
            match.breakout_pct >= self.breakout_pct
            and match.breakout_volume_ratio >= self.volume_ratio
        )

        self._score_match(match, avg_price)
        match.reasons.insert(0, f"上轨水平(斜率 {upper.slope_pct*100:.2f}%/根)")
        match.reasons.insert(1, f"下轨上行(斜率 {lower.slope_pct*100:.2f}%/根)")
        return match

    # ------------- 形态匹配：下降趋势线突破 ------------- #

    def _match_descending_break(
        self,
        upper: TrendLine,
        lower: TrendLine,
        start_idx: int,
        end_idx: int,
        closes: np.ndarray,
        volumes: np.ndarray,
        avg_price: float,
    ) -> Optional[PatternMatch]:
        # 必须：上轨下行，下轨近似水平
        if upper.slope_pct >= -self.flat_slope_pct:
            return None
        if abs(lower.slope_pct) > self.flat_slope_pct:
            return None
        if upper.touch_count < self.min_touches or lower.touch_count < self.min_touches:
            return None

        trendline_val = upper.value_at(end_idx - start_idx)
        match = PatternMatch(
            pattern_type=PatternType.DESCENDING_TRENDLINE_BREAK,
            start_idx=start_idx,
            end_idx=end_idx,
            upper_line=upper,
            lower_line=lower,
        )

        last_close = float(closes[end_idx])
        match.breakout_pct = (last_close - trendline_val) / trendline_val if trendline_val else 0.0
        vol_ma = float(np.mean(volumes[max(0, end_idx - 20):end_idx])) if end_idx >= 5 else 0.0
        match.breakout_volume_ratio = (
            float(volumes[end_idx]) / vol_ma if vol_ma > 0 else 0.0
        )
        match.breakout = (
            match.breakout_pct >= self.breakout_pct
            and match.breakout_volume_ratio >= self.volume_ratio
        )

        self._score_match(match, avg_price)
        match.reasons.insert(0, f"上轨下行(斜率 {upper.slope_pct*100:.2f}%/根)")
        match.reasons.insert(1, f"下轨水平(斜率 {lower.slope_pct*100:.2f}%/根)")
        return match

    # ------------- 综合打分 ------------- #

    def _score_match(self, match: PatternMatch, avg_price: float) -> None:
        """0~100 分：触点 30 + 拟合 25 + 跨度 15 + 突破 30"""
        score = 0.0
        reasons: List[str] = []

        # 触点数（30）
        touches = (match.upper_line.touch_count if match.upper_line else 0) + \
                  (match.lower_line.touch_count if match.lower_line else 0)
        touch_score = min(touches / 6.0, 1.0) * 30
        score += touch_score
        reasons.append(f"触线点 {touches} 个 (+{touch_score:.0f})")

        # 拟合优度（25）
        r2 = 0.0
        if match.upper_line and match.lower_line:
            r2 = (match.upper_line.r_squared + match.lower_line.r_squared) / 2
        r2_score = max(0.0, r2) * 25
        score += r2_score
        reasons.append(f"拟合R² {r2:.2f} (+{r2_score:.0f})")

        # 形态跨度（15）
        span = match.end_idx - match.start_idx
        span_score = min(span / 60.0, 1.0) * 15
        score += span_score
        reasons.append(f"跨度 {span} 根 (+{span_score:.0f})")

        # 突破（30）
        if match.breakout:
            brk_score = 20 + min(match.breakout_volume_ratio / 3.0, 1.0) * 10
            score += brk_score
            reasons.append(
                f"放量突破 (幅度 {match.breakout_pct*100:.2f}% / "
                f"量比 {match.breakout_volume_ratio:.2f}) (+{brk_score:.0f})"
            )
        elif match.breakout_pct > 0:
            reasons.append(
                f"接近颈线但未达突破阈值 (幅度 {match.breakout_pct*100:.2f}% / "
                f"量比 {match.breakout_volume_ratio:.2f})"
            )

        match.score = round(score, 2)
        match.reasons.extend(reasons)


# ----------------------------- 便捷函数 ----------------------------- #

def detect_patterns(df: pd.DataFrame, **kwargs) -> DetectResult:
    """便捷入口：单只股票形态识别"""
    return PatternDetector(**kwargs).detect(df)


if __name__ == "__main__":
    # 构造一个理想的"上升三角形 + 向上放量突破"样本做烟测
    np.random.seed(1)
    n = 60
    dates = pd.date_range("2025-01-01", periods=n, freq="D")

    highs = np.zeros(n)
    lows = np.zeros(n)
    closes = np.zeros(n)

    # 手工放 3 个水平高点 + 3 个递增低点
    pivot_highs_idx = [10, 25, 40]
    pivot_lows_idx = [5, 20, 35, 50]

    base = np.full(n, 11.0)
    for i in range(n):
        base[i] += np.random.uniform(-0.15, 0.15)
    for idx in pivot_highs_idx:
        base[idx] = 13.0  # 水平压力
    for k, idx in enumerate(pivot_lows_idx):
        base[idx] = 9.0 + k * 0.6  # 逐步抬高

    closes = base.copy()
    highs = base + 0.1
    lows = base - 0.1
    # 保证 pivot 的 high/low 真的极值
    for idx in pivot_highs_idx:
        highs[idx] = 13.0
    for idx in pivot_lows_idx:
        lows[idx] = base[idx]

    # 最后 3 根放量突破水平颈线
    closes[-3:] = [13.05, 13.35, 13.70]
    highs[-3:] = closes[-3:] + 0.1
    lows[-3:] = closes[-3:] - 0.1

    volume = np.random.randint(1_000_000, 2_000_000, n).astype(float)
    volume[-3:] = [4_000_000, 5_000_000, 6_000_000]

    df = pd.DataFrame({
        "date": dates,
        "open": closes,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volume,
    })

    res = detect_patterns(df, pivot_k=2, min_pattern_bars=15)
    if not res.matches:
        print("(未识别出形态，试试调小 pivot_k 或 min_touches)")
    for m in res.matches:
        print(f"[{m.pattern_type.value}] score={m.score} breakout={m.breakout}")
        print(f"  窗口: {m.start_idx} -> {m.end_idx}")
        for r in m.reasons:
            print("  -", r)
