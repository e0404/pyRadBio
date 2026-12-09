"""Repair-misrepair (RMR) model (Tobias 1985).

Tobias, *The Repair-Misrepair Model in Radiobiology: Comparison to Other Models*,
Radiat. Res. **104**(2s):S77-S95 (Suppl. 8), doi:10.2307/3583515.

A dose ``D`` creates ``U_0 = delta D`` uncommitted lesions (eq. 1). They are
removed by first-order self-repair at rate ``lambda`` and by second-order,
pairwise ("quadratic") repair at rate ``kappa`` (eq. 2). A fraction ``phi`` of the
linear repairs is correct (eurepair, eq. 8); the rest is lethal misrepair. A
fraction ``psi`` of the quadratic misrepairs is viable (eq. 10); the rest is
lethal. Lethal lesions are Poisson-distributed, so ``S = exp(-lethal)``:

```text
(2)   dU/dt = -lambda U - kappa U^2                 acute dose at t = 0
(3)   U(t)  = U_0 e^{-lambda t} / (1 + U_0 T / eps)  T = 1 - e^{-lambda t}, eps = lambda/kappa
(4)   R_L(t) = int lambda U dt = eps ln(1 + U_0 T / eps)
(10)  S = exp{-delta D + psi (delta D - U(t))} {1 + (phi - psi) delta T D / mu}^mu,
      mu = (phi - psi) eps
(9)   (dS/dD)_{D->0} = -delta (1 - phi T)
```

Eq. (10) contains eq. (8) (``psi = 0``) and eq. (7) (``psi = 0``, ``phi = 1``,
``T = 1``). Lesions still unrepaired at ``t`` count as lethal, as in the paper.

**Printed defects.** Eq. (4) prints ``R_Q = int lambda U^2 dt``; the balance of
eq. (5) needs ``kappa``. Table I prints ``epsilon`` in the ``beta`` and ``gamma``
rows of the RMR column; only the eurepair ratio ``mu = phi epsilon`` reproduces the
series of eq. (8), so it is read as ``mu`` here. Both are checked in
``tests/models/test_rmr.py``.

**No radiation quality.** The paper's lesion yield is ``delta`` per Gy, or
``sigma F`` for a particle fluence ``F`` (eq. 1), with ``sigma`` an unspecified
function of LET and track structure. Nothing here maps an ion to ``delta``, so
this is not a [`BiophysicalModel`][pyradbio.models.base.BiophysicalModel]: it is
the kinetic dose-response for one radiation quality. The track RMR calculation
and the continuous-irradiation survival the paper refers to (its refs. 7 and 28)
are not printed in it and are not implemented; neither are the two-modality
memory equations (12)-(15). Carlson et al. 2008 state the limit in
which their RMF model reduces to this one; ``tests/models/test_rmf_limits.py``
checks it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from pyradbio.core.lq import LQParameters
from pyradbio.models.base import ModelCapabilities, invert_survival_curve


def _check_dose_and_time(dose_Gy: float, repair_time_h: float) -> None:
    if not dose_Gy >= 0.0:
        raise ValueError(f"dose_Gy must be >= 0, got {dose_Gy!r}")
    if not repair_time_h >= 0.0:
        raise ValueError(f"repair_time_h must be >= 0, got {repair_time_h!r}")


@dataclass(frozen=True, slots=True)
class RMRModel:
    """Tobias's RMR model for an acute dose (eqs. 1-10).

    Rates are per hour, the unit [`pyradbio.core.protraction`][] uses; Tobias's
    Fig. 3 quotes them per minute.
    """

    lesion_yield_per_Gy: float
    """``delta``: uncommitted ``U`` lesions per Gy per cell (eq. 1)."""
    linear_repair_rate_per_h: float
    """``lambda``: first-order self-repair rate [1/h] (eq. 2)."""
    quadratic_repair_rate_per_h: float
    """``kappa``: second-order (pairwise) repair rate [1/(h lesion)] (eq. 2)."""
    fidelity: float = 1.0
    """``phi``: probability that a linear self-repair is a correct eurepair (eq. 8)."""
    viable_misrepair: float = 0.0
    """``psi``: fraction of the quadratic misrepairs that is viable (eq. 10)."""

    capabilities: ClassVar[ModelCapabilities] = ModelCapabilities(
        ion_route=False, mixed_field=False, lq_exact=False
    )
    """No radiation-quality input, so no ion route; survival is not LQ, and
    [`alpha_beta`][] is the low-dose series (Table I).
    """

    def __post_init__(self) -> None:
        for name in (
            "lesion_yield_per_Gy",
            "linear_repair_rate_per_h",
            "quadratic_repair_rate_per_h",
        ):
            value = getattr(self, name)
            if not value > 0.0:
                raise ValueError(f"{name} must be > 0, got {value!r}")
        for name in ("fidelity", "viable_misrepair"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")

    @property
    def repair_ratio(self) -> float:
        """``eps = lambda / kappa`` [lesions] (sec. "Calculation of cell survival")."""
        return self.linear_repair_rate_per_h / self.quadratic_repair_rate_per_h

    @property
    def eurepair_ratio(self) -> float:
        """``mu = (phi - psi) eps`` (eq. 10; ``phi eps`` in eq. 8)."""
        return (self.fidelity - self.viable_misrepair) * self.repair_ratio

    def time_saturation(self, repair_time_h: float) -> float:
        """``T = 1 - exp(-lambda t)``; ``1`` for complete repair (``t = inf``)."""
        return -math.expm1(-self.linear_repair_rate_per_h * repair_time_h)

    def remaining_lesions(self, dose_Gy: float, repair_time_h: float) -> float:
        """``U(t)`` of eq. (3), the unrepaired lesions per cell at ``t``."""
        _check_dose_and_time(dose_Gy, repair_time_h)
        u0 = self.lesion_yield_per_Gy * dose_Gy
        decay = math.exp(-self.linear_repair_rate_per_h * repair_time_h)
        return u0 * decay / (1.0 + u0 * self.time_saturation(repair_time_h) / self.repair_ratio)

    def linear_repairs(self, dose_Gy: float, repair_time_h: float) -> float:
        """``R_L(t) = eps ln(1 + U_0 T/eps)`` of eq. (4), all linear self-repairs."""
        _check_dose_and_time(dose_Gy, repair_time_h)
        u0 = self.lesion_yield_per_Gy * dose_Gy
        eps = self.repair_ratio
        return eps * math.log1p(u0 * self.time_saturation(repair_time_h) / eps)

    def log_kill(self, dose_Gy: float, *, repair_time_h: float = math.inf) -> float:
        """Mean lethal lesions per cell, ``-ln S`` of eq. (10)."""
        u0 = self.lesion_yield_per_Gy * dose_Gy
        unrepaired = self.remaining_lesions(dose_Gy, repair_time_h)
        eurepairs = (self.fidelity - self.viable_misrepair) * self.linear_repairs(
            dose_Gy, repair_time_h
        )
        return u0 - self.viable_misrepair * (u0 - unrepaired) - eurepairs

    def survival(self, dose_Gy: float, *, repair_time_h: float = math.inf) -> float:
        """Surviving fraction, eq. (10) (eq. 8 for ``psi = 0``, eq. 7 for ``phi = 1``)."""
        return math.exp(-self.log_kill(dose_Gy, repair_time_h=repair_time_h))

    def dose_for_survival(
        self, survival_fraction: float, *, repair_time_h: float = math.inf
    ) -> float:
        """Dose [Gy] at which [`survival`][] reaches ``survival_fraction`` (numerical inverse)."""
        return invert_survival_curve(
            survival_fraction, lambda d: self.survival(d, repair_time_h=repair_time_h)
        )

    def initial_slope(self, *, repair_time_h: float = math.inf) -> float:
        """``(dS/dD)_{D->0} = -delta (1 - phi T)`` [Gy^-1] (eq. 9)."""
        return -self.lesion_yield_per_Gy * (
            1.0 - self.fidelity * self.time_saturation(repair_time_h)
        )

    def alpha_beta(self) -> LQParameters:
        """Low-dose LQ coefficients at complete repair (``T = 1``), Table I's RMR column.

        ``alpha = delta (1 - phi)`` and ``beta = (phi - psi) delta^2 / (2 eps)``, the
        series of eq. (10). For ``psi = 0`` this is Table I's ``delta^2 phi^2/(2 mu)``,
        with the table's printed ``epsilon`` read as ``mu`` (module docstring). A
        descriptor of the curve, not the curve: use [`survival`][] at any real dose.
        """
        if self.viable_misrepair > self.fidelity:
            raise ValueError(
                "viable_misrepair > fidelity makes the D^2 coefficient of eq. (10) "
                "negative, which is not an LQ beta; use survival() instead"
            )
        delta = self.lesion_yield_per_Gy
        alpha = delta * (1.0 - self.fidelity)
        beta = (self.fidelity - self.viable_misrepair) * delta * delta / (2.0 * self.repair_ratio)
        return LQParameters(alpha=alpha, beta=beta)


__all__ = ["RMRModel"]
