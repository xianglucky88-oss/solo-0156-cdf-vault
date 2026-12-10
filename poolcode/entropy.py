"""码字经验熵的计算与确定性比较。

模型目标是让全批样本编码后的码字经验熵最小。若码字（颜色类）的全局频数为
``n_k``、样本总量为 ``N``，经验熵为

    H = -Σ (n_k/N) log2(n_k/N) = log2(N) - (1/N) Σ n_k log2(n_k)

枚举着色时用浮点值快速比较；两套着色着色的浮点分差小于阈值时，改用高精度
十进制算术重算，保证任何真实的严格优劣关系都不会被舍入误差翻转。完全相等的
目标值由调用方按规范的字典序平局规则处理。
"""
import math
from collections.abc import Sequence
from decimal import Decimal, getcontext

_TIE_EPSILON = 1e-12
_DECIMAL_PRECISION = 60
getcontext().prec = _DECIMAL_PRECISION


def empirical_entropy(class_weights: Sequence[int]) -> float:
    """给定各类频数计算经验熵（比特/符号），总量为零时返回 0.0。"""
    total = sum(class_weights)
    if total <= 0:
        return 0.0
    return float(_entropy_decimal(class_weights, total))


def class_score(class_weights: Sequence[int]) -> float:
    """与熵同序的快速打分：``Σ n_k log2(n_k)``，越大越优。"""
    return sum(weight * math.log2(weight) for weight in class_weights if weight > 0)


def prefer(candidate: Sequence[int], incumbent: Sequence[int]) -> bool:
    """候选权重分布是否严格优于现任（熵更低）。

    两者总量相同；浮点差距足够大时直接判定，接近平局时走高精度比较，
    完全相等返回 ``False``，平局交给规范字典序规则。
    """
    total = sum(candidate)
    if total != sum(incumbent):
        raise ValueError('比较的两个分布样本总量必须一致')
    if total == 0:
        return False
    fast = class_score(candidate) - class_score(incumbent)
    if abs(fast) >= _TIE_EPSILON:
        return fast > 0.0
    precise = _entropy_decimal(candidate, total) - _entropy_decimal(incumbent, total)
    return precise < 0


def _entropy_decimal(class_weights: Sequence[int], total: int) -> Decimal:
    """高精度熵值，仅在疑似平局时使用。"""
    base = Decimal(total)
    log2 = Decimal(2).ln()
    entropy = Decimal(0)
    for weight in class_weights:
        if weight <= 0:
            continue
        probability = Decimal(weight) / base
        entropy -= probability * probability.ln() / log2
    return entropy
