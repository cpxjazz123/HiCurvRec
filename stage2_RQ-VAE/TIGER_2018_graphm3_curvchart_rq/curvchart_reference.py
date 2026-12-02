"""Scalar reference for the issue #524 product chart (independent of curvchart.py)."""
from __future__ import annotations

import math

RHO_CAP = 3.0


def psi(c: float, rho: float) -> float:
    abs_c = abs(c)
    if abs_c <= 1e-6:
        if rho <= RHO_CAP:
            return rho * (1.0 + c / 6.0 * (rho * rho - 1.0))
        y = RHO_CAP * (1.0 + c / 6.0 * (RHO_CAP * RHO_CAP - 1.0))
        m = 1.0 + c / 6.0 * (3.0 * RHO_CAP * RHO_CAP - 1.0)
        return y + m * (rho - RHO_CAP)
    s = math.sqrt(abs_c)
    a = math.asinh(s)
    y_cap = math.sinh(a * RHO_CAP) / s
    m_cap = a * math.cosh(a * RHO_CAP) / s
    if c > 0:
        if rho <= RHO_CAP:
            return math.sinh(a * rho) / s
        return y_cap + m_cap * (rho - RHO_CAP)
    if rho <= y_cap:
        return math.asinh(s * rho) / a
    return RHO_CAP + (rho - y_cap) / m_cap


def invert(c: float, value: float) -> float:
    return psi(-c, value)
