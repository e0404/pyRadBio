"""Repair-misrepair (RMR) model (Tobias 1985, doi:10.2307/3583515).

Every closed form is tested against the paper's own differential equation (eq. 2)
integrated numerically, so a transcription error in a closed form cannot hide
behind another closed form. The only printed numbers used are Fig. 3's caption
values, checked for their internal arithmetic; nothing is digitized.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from pyradbio.models.base import ModelCapabilities
from pyradbio.models.rmr import RMRModel

# An illustrative parameter set (not from the paper): lesions per Gy per cell,
# rates per hour, a repair ratio eps = lambda/kappa of 20 lesions.
DELTA, LAM, KAPPA = 1.7, 0.6, 0.03


def model(**kw: float) -> RMRModel:
    params = {
        "lesion_yield_per_Gy": DELTA,
        "linear_repair_rate_per_h": LAM,
        "quadratic_repair_rate_per_h": KAPPA,
    }
    params.update(kw)
    return RMRModel(**params)


def integrate_eq2(u0: float, t_h: float) -> tuple[float, float, float]:
    """Eq. (2) with the repair tallies of eq. (4): returns ``U(t), R_L(t), R_Q(t)``."""

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        u = y[0]
        return [-LAM * u - KAPPA * u * u, LAM * u, KAPPA * u * u]

    sol = solve_ivp(rhs, (0.0, t_h), [u0, 0.0, 0.0], method="LSODA", rtol=1e-12, atol=1e-14)
    u, r_l, r_q = sol.y[:, -1]
    return float(u), float(r_l), float(r_q)


class TestKinetics:
    @pytest.mark.parametrize("t_h", [0.1, 1.0, 5.0])
    def test_eq3_solves_eq2(self, t_h: float) -> None:
        m = model()
        u_ode, _, _ = integrate_eq2(DELTA * 8.0, t_h)
        assert m.remaining_lesions(8.0, t_h) == pytest.approx(u_ode, rel=1e-9)

    @pytest.mark.parametrize("t_h", [0.5, 3.0, 40.0])
    def test_eq4_linear_repairs_and_eq5_conservation(self, t_h: float) -> None:
        """``R_L = eps ln(1 + U0 T/eps)`` and ``U0 = U + R_L + R_Q``.

        The paper prints ``R_Q = int lambda U^2 dt``; eq. (5) only balances with
        ``kappa`` in place of ``lambda``, which is what eq. (2) removes.
        """
        m, dose = model(), 8.0
        u, r_l, r_q = integrate_eq2(DELTA * dose, t_h)
        assert m.linear_repairs(dose, t_h) == pytest.approx(r_l, rel=1e-9)
        assert u + r_l + r_q == pytest.approx(DELTA * dose, rel=1e-12)

    def test_time_saturation_term(self) -> None:
        m = model()
        assert m.time_saturation(0.0) == 0.0
        assert m.time_saturation(math.inf) == 1.0
        assert m.time_saturation(2.0) == pytest.approx(1.0 - math.exp(-LAM * 2.0))

    def test_repair_and_eurepair_ratios(self) -> None:
        m = model(fidelity=0.9, viable_misrepair=0.2)
        assert m.repair_ratio == pytest.approx(LAM / KAPPA)
        assert m.eurepair_ratio == pytest.approx((0.9 - 0.2) * LAM / KAPPA)


class TestSurvival:
    @pytest.mark.parametrize("dose", [0.5, 3.0, 12.0])
    def test_eq7_perfect_fidelity_complete_repair(self, dose: float) -> None:
        """``S = e^{-delta D} {1 + delta D/eps}^eps`` (eq. 7)."""
        m = model()
        eps = LAM / KAPPA
        expected = math.exp(-DELTA * dose) * (1.0 + DELTA * dose / eps) ** eps
        assert m.survival(dose) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize(("dose", "t_h"), [(2.0, 1.0), (10.0, 3.0), (6.0, math.inf)])
    def test_eq8_fidelity_survival(self, dose: float, t_h: float) -> None:
        """``S_phi = e^{-delta D} {1 + delta phi T D/mu}^mu``, ``mu = phi eps`` (eq. 8)."""
        phi = 0.85
        m = model(fidelity=phi)
        mu = phi * LAM / KAPPA
        t_sat = 1.0 - math.exp(-LAM * t_h)
        expected = math.exp(-DELTA * dose) * (1.0 + DELTA * phi * t_sat * dose / mu) ** mu
        assert m.survival(dose, repair_time_h=t_h) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize(("dose", "t_h"), [(2.0, 1.0), (10.0, 3.0), (6.0, math.inf)])
    def test_eq10_viable_quadratic_misrepair(self, dose: float, t_h: float) -> None:
        """``S_psi = exp{-delta D + psi(delta D - U(t))}{1 + (phi-psi) delta T D/mu}^mu``,
        ``mu = (phi - psi) eps`` (eq. 10)."""
        phi, psi = 0.9, 0.3
        m = model(fidelity=phi, viable_misrepair=psi)
        mu = (phi - psi) * LAM / KAPPA
        t_sat = 1.0 - math.exp(-LAM * t_h)
        u0 = DELTA * dose
        u_t = u0 * math.exp(-LAM * t_h) / (1.0 + u0 * t_sat * KAPPA / LAM)
        expected = (
            math.exp(-u0 + psi * (u0 - u_t)) * (1.0 + (phi - psi) * DELTA * t_sat * dose / mu) ** mu
        )
        assert m.survival(dose, repair_time_h=t_h) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("t_h", [0.7, 4.0])
    def test_eq10_is_the_poisson_tally_of_eq2(self, t_h: float) -> None:
        """Lethal lesions = ``U0 - phi R_L - psi R_Q``, from the integrated eq. (2)."""
        phi, psi, dose = 0.9, 0.3, 7.0
        m = model(fidelity=phi, viable_misrepair=psi)
        _, r_l, r_q = integrate_eq2(DELTA * dose, t_h)
        lethal = DELTA * dose - phi * r_l - psi * r_q
        assert m.log_kill(dose, repair_time_h=t_h) == pytest.approx(lethal, rel=1e-9)

    def test_eq10_reduces_to_eq8_without_viable_misrepair(self) -> None:
        a = model(fidelity=0.8)
        b = model(fidelity=0.8, viable_misrepair=0.0)
        assert a.survival(5.0, repair_time_h=2.0) == b.survival(5.0, repair_time_h=2.0)

    @pytest.mark.parametrize("t_h", [0.5, 2.0, math.inf])
    def test_eq9_initial_slope(self, t_h: float) -> None:
        """``(dS/dD)_{D->0} = -delta(1 - phi T)`` (eq. 9)."""
        phi = 0.8
        m = model(fidelity=phi, viable_misrepair=0.2)
        t_sat = 1.0 if math.isinf(t_h) else 1.0 - math.exp(-LAM * t_h)
        expected = -DELTA * (1.0 - phi * t_sat)
        h = 1e-6
        numeric = (m.survival(h, repair_time_h=t_h) - 1.0) / h
        assert m.initial_slope(repair_time_h=t_h) == pytest.approx(expected, rel=1e-12)
        assert numeric == pytest.approx(expected, rel=1e-4)

    def test_perfect_repair_has_zero_initial_slope(self) -> None:
        """Tobias: with phi = 1 and T = 1 'the slope would be zero, as in Eq. (7)'."""
        assert model().initial_slope() == 0.0

    def test_high_dose_slope_is_the_non_viable_lesion_yield(self) -> None:
        """At complete repair ``-ln S -> delta(1-psi) D - mu ln(D) + const``: the slope
        tends to ``delta (1 - psi)``. Derived from eq. (10), not printed."""
        m = model(fidelity=0.9, viable_misrepair=0.25)
        d1, d2 = 4.0e4, 4.1e4
        slope = (m.log_kill(d2) - m.log_kill(d1)) / (d2 - d1)
        assert slope == pytest.approx(DELTA * 0.75, rel=1e-3)

    def test_zero_dose_survives(self) -> None:
        assert model(fidelity=0.7, viable_misrepair=0.1).survival(0.0, repair_time_h=1.0) == 1.0

    def test_dose_for_survival_inverts(self) -> None:
        m = model(fidelity=0.9, viable_misrepair=0.1)
        dose = m.dose_for_survival(0.01, repair_time_h=3.0)
        assert m.survival(dose, repair_time_h=3.0) == pytest.approx(0.01, rel=1e-9)


class TestLinearQuadratic:
    def test_table_I_alpha_and_beta_against_the_series_of_eq10(self) -> None:
        """Tobias Table I, RMR column (T = 1): ``alpha = delta(1-phi)``,
        ``beta = delta^2 phi^2 / (2 mu)``.

        Table I prints ``epsilon`` in the beta and gamma rows; only the eurepair
        ratio ``mu = phi epsilon`` reproduces the series of eq. (8), so the table's
        ``epsilon`` is read as ``mu`` (see docs/references/RMR_Tobias1985.md).
        The fit below recovers the coefficients from ``-ln S`` itself.
        """
        phi = 0.8
        m = model(fidelity=phi)
        mu = phi * LAM / KAPPA
        lq = m.alpha_beta()
        assert lq.alpha == pytest.approx(DELTA * (1.0 - phi), rel=1e-12)
        assert lq.beta == pytest.approx(DELTA**2 * phi**2 / (2.0 * mu), rel=1e-12)
        doses = np.linspace(1e-4, 1e-2, 9)
        y = np.array([m.log_kill(d) for d in doses]) / doses
        slope, intercept = np.polyfit(doses, y, 1)
        assert intercept == pytest.approx(lq.alpha, rel=1e-5)
        assert slope == pytest.approx(lq.beta, rel=1e-3)

    def test_table_I_with_epsilon_as_printed_is_not_the_series(self) -> None:
        """Documents the printed defect: ``delta^2 phi^2/(2 eps)`` is off by ``phi``."""
        phi = 0.8
        printed = DELTA**2 * phi**2 / (2.0 * LAM / KAPPA)
        assert model(fidelity=phi).alpha_beta().beta == pytest.approx(printed / phi)

    def test_viable_misrepair_leaves_alpha_and_lowers_beta(self) -> None:
        """Tobias: viable misrepairs 'do not change the initial slope'."""
        base = model(fidelity=0.9).alpha_beta()
        vm = model(fidelity=0.9, viable_misrepair=0.3).alpha_beta()
        assert vm.alpha == pytest.approx(base.alpha)
        assert vm.beta == pytest.approx(base.beta * (0.9 - 0.3) / 0.9)

    def test_more_viable_misrepair_than_fidelity_has_no_lq_beta(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            model(fidelity=0.2, viable_misrepair=0.5).alpha_beta()

    @pytest.mark.golden
    def test_fig3_caption_eurepair_ratio(self) -> None:
        """Tobias 1985 Fig. 3 (doi:10.2307/3583515) prints, for EAT cells,
        ``lambda = 0.022 min^-1``, ``kappa = 0.00079 min^-1``, ``Phi = 0.89`` and
        ``mu = 25``: the eurepair ratio ``mu = phi lambda/kappa`` of eq. (8)."""
        m = RMRModel(
            lesion_yield_per_Gy=1.6,
            linear_repair_rate_per_h=0.022 * 60.0,
            quadratic_repair_rate_per_h=0.00079 * 60.0,
            fidelity=0.89,
        )
        assert round(m.eurepair_ratio) == 25


class TestInterface:
    def test_capabilities(self) -> None:
        assert RMRModel.capabilities == ModelCapabilities(
            ion_route=False, mixed_field=False, lq_exact=False
        )

    def test_is_not_a_biophysical_model(self) -> None:
        from pyradbio.models.base import BiophysicalModel

        assert not issubclass(RMRModel, BiophysicalModel)

    @pytest.mark.parametrize(
        "kw",
        [
            {"lesion_yield_per_Gy": 0.0},
            {"linear_repair_rate_per_h": -1.0},
            {"quadratic_repair_rate_per_h": 0.0},
            {"fidelity": 1.2},
            {"viable_misrepair": -0.1},
        ],
    )
    def test_invalid_parameters_are_rejected(self, kw: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            model(**kw)

    def test_negative_dose_and_time_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="dose"):
            model().survival(-1.0)
        with pytest.raises(ValueError, match="repair_time"):
            model().survival(1.0, repair_time_h=-1.0)

    def test_quad_of_lambda_u_is_eq4(self) -> None:
        """A second, quadrature-based check of eq. (4) through eq. (3)."""
        m, dose, t_h = model(), 5.0, 2.5
        r_l, _ = quad(lambda t: LAM * m.remaining_lesions(dose, t), 0.0, t_h, epsabs=1e-13)
        assert m.linear_repairs(dose, t_h) == pytest.approx(r_l, rel=1e-10)
