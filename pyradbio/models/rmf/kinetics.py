"""The kinetic scheme behind RMF: Carlson et al. 2008, eqs. (7)-(10).

Carlson, Stewart, Semenenko & Sandison 2008, *Radiat. Res.* **169**(4):447-459,
doi:10.1667/RR1046.1, sec. "Rates of DSB induction, processing and conversion
into lethal damage". [`RMFModel`][pyradbio.models.rmf.model.RMFModel] works with
the two lumped tissue parameters ``theta`` and ``kappa`` that come out of these
equations; this module keeps the rate constants they are lumped from, so that
the limits in which RMF reduces to its two ancestors can be stated and tested.

Per cell, for ``L`` potentially rejoinable DSBs and ``F`` lethal lesions:

```text
(7)  dL/dt = f_R Sigma Ddot - (lambda + eta f_R z_F Sigma) L - eta L^2
(8)  dF/dt = (1 - f_R) Sigma Ddot + (theta lambda + gamma eta f_R z_F Sigma) L + gamma eta L^2
     lambda = lambda_R + lambda_F,   theta = [(1 - a) phi lambda_R + lambda_F] / lambda
(9)  alpha = [1 - f_R (1 - theta)] Sigma + kappa z_F (f_R Sigma)^2
(10) beta  = (kappa/2) (f_R Sigma)^2,   kappa = (eta/lambda)(gamma - theta)
```

Carlson states the two limits (after eq. 8):

- **RMR** (Tobias 1985, [`pyradbio.models.rmr`][]): ``lambda_F = 0``, ``f_R = 1``
  and negligible intratrack binary misrepair (``eta f_R z_F Sigma << lambda``);
- **LPL** (Curtis 1986, [`pyradbio.models.lpl`][]): negligible intratrack binary
  misrepair, ``phi = 0``, ``lambda_F = 0`` and ``gamma = 1``.

Both are checked in ``tests/models/test_rmf_limits.py``, on the LQ coefficients,
on the full acute dose response and on eqs. (7)-(8) integrated numerically.

**Exact acute solution (derived here, not printed by Carlson).** For an acute dose
``D`` (``L_0 = f_R Sigma D``) eqs. (7)-(8) integrate in closed form to

```text
F_inf = (1 - f_R) Sigma D + gamma L_0 - (lambda/eta)(gamma - theta) ln(1 + eta L_0 / lambda'),
lambda' = lambda + eta f_R z_F Sigma
```

whose series in ``D`` is eqs. (9)-(10) to first order in ``eta f_R z_F Sigma/lambda``
(Carlson's eq. 9 treats intratrack pairing to that order). With ``z_F = 0`` it is
Tobias's eq. (10) at complete repair and Curtis's eq. (16) at ``t_r -> inf``.

Units are Carlson's: DSB yields per Gy **per cell**, so ``theta`` is dimensionless
and ``kappa`` is per DSB. [`RMFModel`][pyradbio.models.rmf.model.RMFModel] uses
Frese's per-Gbp units; ``theta_Frese = G theta`` and ``kappa_Frese = G^2 kappa``
with ``G =`` [`GBP_PER_CELL`][pyradbio.micro.mcds.GBP_PER_CELL].
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _non_negative(name: str, value: float) -> None:
    if not value >= 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


@dataclass(frozen=True, slots=True)
class RMFKinetics:
    """Carlson's rate constants and probabilities (eqs. 7-10), per cell.

    Rates are per hour. The DSB yield ``Sigma`` and the frequency-mean specific
    energy ``z_F`` are arguments of each method, because they belong to the
    radiation, not to the tissue.
    """

    repair_rate_per_h: float
    """``lambda_R``: first-order DSB repair rate [1/h]."""
    binary_misrepair_rate_per_h: float
    """``eta``: rate at which two break ends of different DSBs interact [1/(h DSB)]."""
    misrepair_probability: float
    """``1 - a``: probability that a single DSB is misrepaired."""
    lethal_misrepair_probability: float
    """``phi``: probability that a misrepaired DSB is lethal."""
    lethal_exchange_fraction: float
    """``gamma``: fraction of pairwise exchanges that are lethal (Carlson: ``~0.5``)."""
    fixation_rate_per_h: float = 0.0
    """``lambda_F``: rate of DSB fixation [1/h]."""
    rejoinable_fraction: float = 1.0
    """``f_R``: fraction of the initial DSBs that are potentially rejoinable."""

    def __post_init__(self) -> None:
        _non_negative("repair_rate_per_h", self.repair_rate_per_h)
        _non_negative("fixation_rate_per_h", self.fixation_rate_per_h)
        if not self.repair_rate_per_h + self.fixation_rate_per_h > 0.0:
            raise ValueError("repair_rate_per_h + fixation_rate_per_h must be > 0")
        if not self.binary_misrepair_rate_per_h > 0.0:
            raise ValueError(
                f"binary_misrepair_rate_per_h must be > 0, got {self.binary_misrepair_rate_per_h!r}"
            )
        for name in (
            "misrepair_probability",
            "lethal_misrepair_probability",
            "lethal_exchange_fraction",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
        if not 0.0 < self.rejoinable_fraction <= 1.0:
            raise ValueError(
                f"rejoinable_fraction must be in (0, 1], got {self.rejoinable_fraction!r}"
            )

    @property
    def total_rate_per_h(self) -> float:
        """``lambda = lambda_R + lambda_F`` [1/h], the first-order removal rate."""
        return self.repair_rate_per_h + self.fixation_rate_per_h

    @property
    def theta(self) -> float:
        """``theta = [(1-a) phi lambda_R + lambda_F]/lambda``: lethal first-order fraction."""
        lethal = self.misrepair_probability * self.lethal_misrepair_probability
        return (lethal * self.repair_rate_per_h + self.fixation_rate_per_h) / self.total_rate_per_h

    @property
    def kappa(self) -> float:
        """``kappa = (eta/lambda)(gamma - theta)`` [1/DSB] (after eq. 10)."""
        ratio = self.binary_misrepair_rate_per_h / self.total_rate_per_h
        return ratio * (self.lethal_exchange_fraction - self.theta)

    def rates(
        self, rejoinable_dsb: float, *, dsb_per_Gy: float, z_F_Gy: float, dose_rate_Gy_per_h: float
    ) -> tuple[float, float]:
        """``(dL/dt, dF/dt)`` of eqs. (7)-(8) at ``L = rejoinable_dsb``, per hour."""
        f_r, eta, lethal_l = (
            self.rejoinable_fraction,
            self.binary_misrepair_rate_per_h,
            rejoinable_dsb,
        )
        intratrack = eta * f_r * z_F_Gy * dsb_per_Gy
        pairs = eta * lethal_l * lethal_l
        d_l = (
            f_r * dsb_per_Gy * dose_rate_Gy_per_h
            - (self.total_rate_per_h + intratrack) * lethal_l
            - pairs
        )
        gamma = self.lethal_exchange_fraction
        d_f = (
            (1.0 - f_r) * dsb_per_Gy * dose_rate_Gy_per_h
            + (self.theta * self.total_rate_per_h + gamma * intratrack) * lethal_l
            + gamma * pairs
        )
        return d_l, d_f

    def alpha(self, *, dsb_per_Gy: float, z_F_Gy: float) -> float:
        """Eq. (9): ``[1 - f_R(1 - theta)] Sigma + kappa z_F (f_R Sigma)^2`` [Gy^-1]."""
        _non_negative("dsb_per_Gy", dsb_per_Gy)
        _non_negative("z_F_Gy", z_F_Gy)
        f_r = self.rejoinable_fraction
        linear = (1.0 - f_r * (1.0 - self.theta)) * dsb_per_Gy
        return linear + self.kappa * z_F_Gy * (f_r * dsb_per_Gy) ** 2

    def beta(self, *, dsb_per_Gy: float) -> float:
        """Eq. (10): ``(kappa/2)(f_R Sigma)^2`` [Gy^-2]."""
        _non_negative("dsb_per_Gy", dsb_per_Gy)
        return 0.5 * self.kappa * (self.rejoinable_fraction * dsb_per_Gy) ** 2

    def log_kill_acute(self, dose_Gy: float, *, dsb_per_Gy: float, z_F_Gy: float) -> float:
        """Lethal lesions per cell after complete repair of an acute dose, ``F_inf``.

        The exact solution of eqs. (7)-(8) given in the module docstring (derived
        here; Carlson prints only its LQ series). ``S = exp(-F_inf)``.
        """
        _non_negative("dose_Gy", dose_Gy)
        _non_negative("dsb_per_Gy", dsb_per_Gy)
        _non_negative("z_F_Gy", z_F_Gy)
        f_r, eta, lam = (
            self.rejoinable_fraction,
            self.binary_misrepair_rate_per_h,
            self.total_rate_per_h,
        )
        l0 = f_r * dsb_per_Gy * dose_Gy
        lam_eff = lam + eta * f_r * z_F_Gy * dsb_per_Gy
        gamma = self.lethal_exchange_fraction
        log_term = (lam / eta) * (gamma - self.theta) * math.log1p(eta * l0 / lam_eff)
        return (1.0 - f_r) * dsb_per_Gy * dose_Gy + gamma * l0 - log_term


__all__ = ["RMFKinetics"]
