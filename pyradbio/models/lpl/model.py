"""Lethal-potentially lethal (LPL) model (Curtis 1986).

Curtis, *Lethal and Potentially Lethal Lesions Induced by Radiation -- A Unified
Repair Model*, Radiat. Res. **106**(2):252-270 (1986), doi:10.2307/3576798.

Radiation creates two kinds of lesion at rates proportional to the dose rate:
**lethal** ones (``eta_L`` per Gy), which are irreparable, and **potentially
lethal** ones (``eta_PL`` per Gy), which are either repaired correctly at rate
``eps_PL`` or interact pairwise (binary misrepair, rate ``eps_2PL``) to form a
lethal lesion. Whatever potentially lethal lesions remain when the repair time
``t_r`` runs out are fixed. Lethal lesions are Poisson-distributed:

```text
(1)   dn_PL/dt = eta_PL Ddot - eps_PL n_PL - eps_2PL n_PL^2      during exposure
(2)   dn_L/dt  = eta_L Ddot + eps_2PL n_PL^2
(3)   n_PL(t) = 2 eta_PL Ddot (1 - e^{-eps_0 t}) / [eps_0 + eps_PL + (eps_0 - eps_PL) e^{-eps_0 t}]
(4)   eps_0 = (eps_PL^2 + 4 eps_2PL eta_PL Ddot)^{1/2}
(5)   n_L(t) = eta_L D + eps ln[2 eps_0 / (...)] + (eps_0 - eps_PL)^2 t/(4 eps_2PL) - n_PL(t)
(8)-(9)  the same without source terms for the repair time t_r after exposure
(13)  S = e^{-N_TOT} [1 + N_PL/eps (1 - e^{-eps_PL t_r})]^eps,   eps = eps_PL/eps_2PL
(20)  alpha = eta_L + eta_PL e^{-eps_PL t_r}                      acute, low dose
(21)  beta  = eta_PL^2 (1 - e^{-eps_PL t_r})^2 / (2 eps)
(23)  -ln S = eta_L D + (eta_PL^2 D^2 / 2 eps) G(T)               protracted, t_r -> inf
```

with ``N_TOT = N_L + N_PL`` the lesions at the end of an exposure of duration
``T = D/Ddot`` (eqs. 3, 5). An acute dose (``Ddot -> inf``) leaves ``N_L = eta_L D``
and ``N_PL = eta_PL D``, and eq. (13) becomes eq. (16).

!!! note "Erratum; no parameter set ships"
    Curtis 1986 has a published erratum, Radiat. Res. **119**(3):584 (1989),
    doi:10.2307/3577534. It re-typesets eqs. (8), (9), (12), (17), (24), (38),
    (43) and footnote 2, whose fraction layout was ambiguous in 1986; it changes
    no equation and no number, and leaves eqs. (1)-(2) alone. The forms used here
    are the erratum's (``tests/models/test_lpl.py::TestErratum1989``), and each is
    also checked against numerical integration of eqs. (1)-(2) and (6)-(7).
    No coefficient from the paper (the C3H10T1/2 or Ehrlich ascites sets, the
    track-segment cross sections of eqs. 31-43) is bundled yet. See
    ``docs/references/LPL_Curtis1986.md``.

**No radiation quality.** The track-segment cross sections that would map an ion
to ``eta_L`` and ``eta_PL`` (eqs. 31-43) are not implemented: they depend on
fitted constants, and eq. (37) as printed drops an exponent that the erratum
does not restore.
So this is not a [`BiophysicalModel`][pyradbio.models.base.BiophysicalModel]: it
is the kinetic dose-response for one radiation quality. Neither are the
hypertonic-treatment class (eq. 30) and split doses (eqs. 25-29). Carlson et al.
2008 state the limit in which their RMF model reduces to this one;
``tests/models/test_rmf_limits.py`` checks it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from pyradbio.core.lq import LQParameters
from pyradbio.core.protraction import DoseSchedule, lea_catcheside_g, repair_half_time_h_from_rate
from pyradbio.models.base import ModelCapabilities, invert_survival_curve


@dataclass(frozen=True, slots=True)
class LPLLesions:
    """Mean lesions per cell at one instant; returned by [`LPLModel`][]'s tallies."""

    lethal: float
    """``n_L``: irreparable lesions."""
    potentially_lethal: float
    """``n_PL``: repairable lesions still present."""

    @property
    def total(self) -> float:
        """``n_TOT = n_L + n_PL`` (eq. 10): the lethal count if repair stops now."""
        return self.lethal + self.potentially_lethal


def _check(dose_Gy: float, dose_rate_Gy_per_h: float, repair_time_h: float) -> None:
    if not dose_Gy >= 0.0:
        raise ValueError(f"dose_Gy must be >= 0, got {dose_Gy!r}")
    if not dose_rate_Gy_per_h > 0.0:
        raise ValueError(f"dose_rate_Gy_per_h must be > 0, got {dose_rate_Gy_per_h!r}")
    if not repair_time_h >= 0.0:
        raise ValueError(f"repair_time_h must be >= 0, got {repair_time_h!r}")


@dataclass(frozen=True, slots=True)
class LPLModel:
    """Curtis's LPL model at an arbitrary constant dose rate (eqs. 1-24).

    Rates are per hour and dose rates in Gy/h, as in the paper. No published
    parameter set is bundled (module docstring).
    """

    lethal_yield_per_Gy: float
    """``eta_L``: lethal lesions per Gy per cell."""
    potentially_lethal_yield_per_Gy: float
    """``eta_PL``: potentially lethal lesions per Gy per cell."""
    repair_rate_per_h: float
    """``eps_PL``: first-order correct-repair rate [1/h]."""
    binary_misrepair_rate_per_h: float
    """``eps_2PL``: pairwise misrepair rate [1/(h lesion)]."""

    capabilities: ClassVar[ModelCapabilities] = ModelCapabilities(
        ion_route=False, mixed_field=False, lq_exact=False
    )
    """No radiation-quality input, so no ion route; survival is not LQ, and
    [`alpha_beta`][] is the low-dose series (eqs. 20-21, 23).
    """

    def __post_init__(self) -> None:
        if not self.lethal_yield_per_Gy >= 0.0:
            raise ValueError(f"lethal_yield_per_Gy must be >= 0, got {self.lethal_yield_per_Gy!r}")
        for name in (
            "potentially_lethal_yield_per_Gy",
            "repair_rate_per_h",
            "binary_misrepair_rate_per_h",
        ):
            value = getattr(self, name)
            if not value > 0.0:
                raise ValueError(f"{name} must be > 0, got {value!r}")

    @property
    def epsilon(self) -> float:
        """``eps = eps_PL / eps_2PL`` [lesions], the repair-to-misrepair ratio."""
        return self.repair_rate_per_h / self.binary_misrepair_rate_per_h

    def epsilon_0(self, dose_rate_Gy_per_h: float) -> float:
        """``eps_0 = (eps_PL^2 + 4 eps_2PL eta_PL Ddot)^{1/2}`` [1/h] (eq. 4)."""
        source = self.binary_misrepair_rate_per_h * self.potentially_lethal_yield_per_Gy
        return math.sqrt(self.repair_rate_per_h**2 + 4.0 * source * dose_rate_Gy_per_h)

    @property
    def low_dose_rate_threshold_Gy_per_h(self) -> float:
        """Below ``eps_PL^2/(2 eta_PL eps_2PL)`` survival is ``exp(-eta_L D)`` (eq. 15)."""
        eps_pl, eta_pl = self.repair_rate_per_h, self.potentially_lethal_yield_per_Gy
        return eps_pl**2 / (2.0 * eta_pl * self.binary_misrepair_rate_per_h)

    @property
    def high_dose_rate_threshold_Gy_per_h(self) -> float:
        """Above ``eps_PL^2/(4 eta_PL eps_2PL)`` (and ``T << 2/eps_0``) eq. (16) holds."""
        return 0.5 * self.low_dose_rate_threshold_Gy_per_h

    def lq_dose_limit_Gy(self, *, repair_time_h: float = math.inf) -> float:
        """Eqs. (20)-(21) need ``D << 3 eps / [2 eta_PL (1 - e^{-eps_PL t_r})]``.

        ``inf`` for ``repair_time_h = 0``: with no repair time ``-ln S`` is exactly
        linear in dose (``beta = 0``), so the LQ form has no dose limit.
        """
        _check(0.0, 1.0, repair_time_h)
        fixed = -math.expm1(-self.repair_rate_per_h * repair_time_h)
        if fixed == 0.0:
            return math.inf
        return 3.0 * self.epsilon / (2.0 * self.potentially_lethal_yield_per_Gy * fixed)

    def lesions_at_end_of_exposure(
        self, dose_Gy: float, *, dose_rate_Gy_per_h: float = math.inf
    ) -> LPLLesions:
        """``N_L``, ``N_PL`` after ``dose_Gy`` at a constant rate (eqs. 3, 5).

        ``dose_rate_Gy_per_h = inf`` is the acute limit ``N_L = eta_L D``,
        ``N_PL = eta_PL D``.
        """
        _check(dose_Gy, dose_rate_Gy_per_h, 0.0)
        eta_l, eta_pl = self.lethal_yield_per_Gy, self.potentially_lethal_yield_per_Gy
        if math.isinf(dose_rate_Gy_per_h) or dose_Gy == 0.0:
            return LPLLesions(lethal=eta_l * dose_Gy, potentially_lethal=eta_pl * dose_Gy)
        rate, eps_pl, eps_2pl = (
            dose_rate_Gy_per_h,
            self.repair_rate_per_h,
            self.binary_misrepair_rate_per_h,
        )
        t = dose_Gy / rate
        eps_0 = self.epsilon_0(rate)
        # eps_0 - eps_PL without cancellation at low dose rate (eq. 4 rationalised)
        gap = 4.0 * eps_2pl * eta_pl * rate / (eps_0 + eps_pl)
        decay = math.exp(-eps_0 * t)
        denominator = eps_0 + eps_pl + gap * decay
        n_pl = -2.0 * eta_pl * rate * math.expm1(-eps_0 * t) / denominator
        n_l = (
            eta_l * dose_Gy
            + self.epsilon * math.log(2.0 * eps_0 / denominator)
            + gap * gap * t / (4.0 * eps_2pl)
            - n_pl
        )
        return LPLLesions(lethal=n_l, potentially_lethal=n_pl)

    def lesions_after_repair(
        self,
        dose_Gy: float,
        *,
        dose_rate_Gy_per_h: float = math.inf,
        repair_time_h: float = math.inf,
    ) -> LPLLesions:
        """``n_L``, ``n_PL`` a time ``t_r`` after the end of the exposure (eqs. 8-9)."""
        _check(dose_Gy, dose_rate_Gy_per_h, repair_time_h)
        start = self.lesions_at_end_of_exposure(dose_Gy, dose_rate_Gy_per_h=dose_rate_Gy_per_h)
        n0, eps = start.potentially_lethal, self.epsilon
        repaired = -math.expm1(-self.repair_rate_per_h * repair_time_h)  # 1 - e^{-eps_PL t_r}
        growth = 1.0 + n0 * repaired / eps
        n_pl = n0 * math.exp(-self.repair_rate_per_h * repair_time_h) / growth
        n_l = (
            start.lethal
            + n0 * (1.0 + n0 / eps) * repaired / growth
            - eps * math.log1p(n0 * repaired / eps)
        )
        return LPLLesions(lethal=n_l, potentially_lethal=n_pl)

    def log_kill(
        self,
        dose_Gy: float,
        *,
        dose_rate_Gy_per_h: float = math.inf,
        repair_time_h: float = math.inf,
    ) -> float:
        """``-ln S`` of eq. (13): ``N_TOT - eps ln[1 + N_PL/eps (1 - e^{-eps_PL t_r})]``."""
        _check(dose_Gy, dose_rate_Gy_per_h, repair_time_h)
        start = self.lesions_at_end_of_exposure(dose_Gy, dose_rate_Gy_per_h=dose_rate_Gy_per_h)
        repaired = -math.expm1(-self.repair_rate_per_h * repair_time_h)
        return start.total - self.epsilon * math.log1p(
            start.potentially_lethal * repaired / self.epsilon
        )

    def survival(
        self,
        dose_Gy: float,
        *,
        dose_rate_Gy_per_h: float = math.inf,
        repair_time_h: float = math.inf,
    ) -> float:
        """Surviving fraction, eq. (13) (eq. 14 for ``t_r = inf``, eq. 16 for an acute dose)."""
        return math.exp(
            -self.log_kill(
                dose_Gy, dose_rate_Gy_per_h=dose_rate_Gy_per_h, repair_time_h=repair_time_h
            )
        )

    def dose_for_survival(
        self,
        survival_fraction: float,
        *,
        dose_rate_Gy_per_h: float = math.inf,
        repair_time_h: float = math.inf,
    ) -> float:
        """Dose [Gy] at which [`survival`][] reaches ``survival_fraction`` (numerical inverse)."""
        return invert_survival_curve(
            survival_fraction,
            lambda d: self.survival(
                d, dose_rate_Gy_per_h=dose_rate_Gy_per_h, repair_time_h=repair_time_h
            ),
        )

    def alpha_beta(
        self, *, repair_time_h: float = math.inf, duration_h: float = 0.0
    ) -> LQParameters:
        """Low-dose LQ coefficients: eqs. (20)-(21) acute, eq. (23) protracted.

        An acute dose (``duration_h = 0``) gives ``alpha = eta_L + eta_PL e^{-eps_PL t_r}``
        and ``beta = eta_PL^2 (1 - e^{-eps_PL t_r})^2/(2 eps)``. A constant-rate exposure
        of ``duration_h`` gives eq. (23), ``alpha = eta_L`` and ``beta = eta_PL^2/(2 eps)
        G(T)``, whose ``G`` is the Lea-Catcheside factor of
        [`lea_catcheside_g`][pyradbio.core.protraction.lea_catcheside_g] at the repair
        rate ``eps_PL``. Eq. (23) is derived for ``t_r -> inf`` only, so a protracted
        exposure with a finite ``repair_time_h`` raises. Valid only well below
        [`lq_dose_limit_Gy`][]; use [`survival`][] at real doses.
        """
        _check(0.0, 1.0, repair_time_h)
        if not duration_h >= 0.0:
            raise ValueError(f"duration_h must be >= 0, got {duration_h!r}")
        eps_pl, eta_pl = self.repair_rate_per_h, self.potentially_lethal_yield_per_Gy
        if duration_h > 0.0:
            if math.isfinite(repair_time_h):
                raise ValueError(
                    "eq. (23) holds for repair_time_h = inf only; a protracted exposure "
                    f"with repair_time_h={repair_time_h!r} has no LPL LQ form"
                )
            g = lea_catcheside_g(
                DoseSchedule.continuous(1.0, duration_h=duration_h),
                repair_half_time_h=repair_half_time_h_from_rate(eps_pl),
            )
            beta = eta_pl * eta_pl / (2.0 * self.epsilon) * g
            return LQParameters(alpha=self.lethal_yield_per_Gy, beta=beta)
        remaining = math.exp(-eps_pl * repair_time_h)
        repaired = -math.expm1(-eps_pl * repair_time_h)
        alpha = self.lethal_yield_per_Gy + eta_pl * remaining
        beta = eta_pl * eta_pl * repaired * repaired / (2.0 * self.epsilon)
        return LQParameters(alpha=alpha, beta=beta)


__all__ = ["LPLLesions", "LPLModel"]
