"""Lethal-potentially lethal (LPL) model (Curtis 1986, doi:10.2307/3576798).

Every closed form is tested against the paper's own differential equations
(eqs. 1-2 during, 6-7 after the irradiation) integrated numerically.

Curtis 1986 has an erratum (Radiat. Res. 119:584, 1989, doi:10.2307/3577534).
It re-typesets eqs. (8), (9), (12), (17), (24), (38), (43) and footnote 2, whose
1986 fraction layout was ambiguous; it changes no equation and no number.
``TestErratum1989`` transcribes its forms of the implemented equations. The one
test class that uses the paper's C3H10T1/2 numbers checks the paper's own
arithmetic; it is not a golden test and the set is not shipped as a preset.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pyradbio.core.protraction import DoseSchedule, lea_catcheside_g, repair_half_time_h_from_rate
from pyradbio.models.base import ModelCapabilities
from pyradbio.models.lpl import LPLLesions, LPLModel

# An illustrative parameter set, lesions per Gy per cell and rates per hour. It has
# the magnitudes of the Ehrlich ascites set recorded in LPL_Curtis1986.md, but no
# test here compares against a number printed for those cells.
ETA_L, ETA_PL, EPS_PL, EPS_2PL = 0.2, 1.1, 0.5, 0.05


def model(**kw: float) -> LPLModel:
    params = {
        "lethal_yield_per_Gy": ETA_L,
        "potentially_lethal_yield_per_Gy": ETA_PL,
        "repair_rate_per_h": EPS_PL,
        "binary_misrepair_rate_per_h": EPS_2PL,
    }
    params.update(kw)
    return LPLModel(**params)


def integrate(dose_rate: float, exposure_h: float, repair_h: float) -> tuple[float, float]:
    """Eqs. (1)-(2) for ``exposure_h``, then eqs. (6)-(7) for ``repair_h``: ``(n_L, n_PL)``."""

    def rhs(t: float, y: np.ndarray) -> list[float]:
        n_pl = y[1]
        rate = dose_rate if t < exposure_h else 0.0
        return [ETA_L * rate + EPS_2PL * n_pl**2, ETA_PL * rate - EPS_PL * n_pl - EPS_2PL * n_pl**2]

    y = np.zeros(2)
    if exposure_h > 0.0:
        y = solve_ivp(rhs, (0.0, exposure_h), y, method="LSODA", rtol=1e-12, atol=1e-14).y[:, -1]
    if repair_h > 0.0:
        span = (exposure_h, exposure_h + repair_h)
        y = solve_ivp(rhs, span, y, method="LSODA", rtol=1e-12, atol=1e-14).y[:, -1]
    return float(y[0]), float(y[1])


class TestDuringIrradiation:
    def test_eq4_epsilon_0(self) -> None:
        m = model()
        assert m.epsilon_0(2.0) == pytest.approx(math.sqrt(EPS_PL**2 + 4 * EPS_2PL * ETA_PL * 2.0))
        assert m.epsilon_0(0.0) == pytest.approx(EPS_PL)

    @pytest.mark.parametrize(("dose", "dose_rate"), [(3.0, 1.0), (7.0, 10.0), (4.0, 0.2)])
    def test_eqs_3_and_5_solve_eqs_1_and_2(self, dose: float, dose_rate: float) -> None:
        n_l, n_pl = integrate(dose_rate, dose / dose_rate, 0.0)
        lesions = model().lesions_at_end_of_exposure(dose, dose_rate_Gy_per_h=dose_rate)
        assert lesions.potentially_lethal == pytest.approx(n_pl, rel=1e-9)
        assert lesions.lethal == pytest.approx(n_l, rel=1e-9)

    def test_acute_exposure_leaves_the_initial_yields(self) -> None:
        """The high-dose-rate limit used for eq. (16): ``N_L = eta_L D``, ``N_PL = eta_PL D``."""
        lesions = model().lesions_at_end_of_exposure(5.0)
        assert lesions == LPLLesions(lethal=ETA_L * 5.0, potentially_lethal=ETA_PL * 5.0)
        assert lesions.total == pytest.approx((ETA_L + ETA_PL) * 5.0)

    def test_a_very_high_dose_rate_approaches_the_acute_limit(self) -> None:
        m = model()
        fast = m.lesions_at_end_of_exposure(5.0, dose_rate_Gy_per_h=1e7)
        assert fast.lethal == pytest.approx(ETA_L * 5.0, rel=1e-5)
        assert fast.potentially_lethal == pytest.approx(ETA_PL * 5.0, rel=1e-5)


class TestAfterIrradiation:
    @pytest.mark.parametrize(("dose_rate", "repair_h"), [(1.0, 0.5), (math.inf, 2.0), (0.3, 6.0)])
    def test_eqs_8_and_9_solve_eqs_6_and_7(self, dose_rate: float, repair_h: float) -> None:
        dose = 4.0
        exposure = 0.0 if math.isinf(dose_rate) else dose / dose_rate
        if math.isinf(dose_rate):
            n_l, n_pl = integrate_acute(dose, repair_h)
        else:
            n_l, n_pl = integrate(dose_rate, exposure, repair_h)
        lesions = model().lesions_after_repair(
            dose, dose_rate_Gy_per_h=dose_rate, repair_time_h=repair_h
        )
        assert lesions.potentially_lethal == pytest.approx(n_pl, rel=1e-8)
        assert lesions.lethal == pytest.approx(n_l, rel=1e-8)

    @pytest.mark.parametrize(("dose_rate", "repair_h"), [(1.0, 0.5), (math.inf, 2.0), (0.3, 6.0)])
    def test_eq13_is_eqs_10_and_11(self, dose_rate: float, repair_h: float) -> None:
        """``S = exp(-n_L - n_PL)`` at ``T + t_r`` (eqs. 10-11), written as eq. (13)."""
        m = model()
        tally = m.lesions_after_repair(3.0, dose_rate_Gy_per_h=dose_rate, repair_time_h=repair_h)
        log_kill = m.log_kill(3.0, dose_rate_Gy_per_h=dose_rate, repair_time_h=repair_h)
        assert log_kill == pytest.approx(tally.total, rel=1e-12)

    @pytest.mark.parametrize(("dose", "repair_h"), [(2.0, 1.0), (10.0, 3.0), (20.0, math.inf)])
    def test_eq16_high_dose_rate(self, dose: float, repair_h: float) -> None:
        """``S = e^{-(eta_L + eta_PL) D}[1 + eta_PL D/eps (1 - e^{-eps_PL t_r})]^eps``."""
        eps = EPS_PL / EPS_2PL
        x = 1.0 if math.isinf(repair_h) else 1.0 - math.exp(-EPS_PL * repair_h)
        expected = math.exp(-(ETA_L + ETA_PL) * dose) * (1.0 + ETA_PL * dose / eps * x) ** eps
        assert model().survival(dose, repair_time_h=repair_h) == pytest.approx(expected, rel=1e-12)

    def test_eq14_delayed_plating_is_the_infinite_repair_time(self) -> None:
        m = model()
        lesions = m.lesions_at_end_of_exposure(6.0, dose_rate_Gy_per_h=2.0)
        eps = EPS_PL / EPS_2PL
        expected = math.exp(-lesions.total) * (1.0 + lesions.potentially_lethal / eps) ** eps
        assert m.survival(6.0, dose_rate_Gy_per_h=2.0) == pytest.approx(expected, rel=1e-12)

    def test_eq15_low_dose_rate_limit(self) -> None:
        """Far below the low-dose-rate threshold ``S -> exp(-eta_L D)`` (eq. 15)."""
        m = model()
        rate = 1e-4 * m.low_dose_rate_threshold_Gy_per_h
        assert m.log_kill(5.0, dose_rate_Gy_per_h=rate) == pytest.approx(ETA_L * 5.0, rel=1e-3)

    def test_eq24_high_dose_slope(self) -> None:
        """``lim d(-ln S)/dD = eta_L + eta_PL`` (eq. 24)."""
        m = model()
        d1, d2 = 2.0e4, 2.1e4
        slope = (m.log_kill(d2) - m.log_kill(d1)) / (d2 - d1)
        assert slope == pytest.approx(ETA_L + ETA_PL, rel=1e-3)

    def test_dose_for_survival_inverts(self) -> None:
        m = model()
        dose = m.dose_for_survival(1e-3, dose_rate_Gy_per_h=0.5, repair_time_h=4.0)
        assert m.survival(dose, dose_rate_Gy_per_h=0.5, repair_time_h=4.0) == pytest.approx(1e-3)

    def test_zero_dose_survives(self) -> None:
        assert model().survival(0.0, dose_rate_Gy_per_h=1.0, repair_time_h=1.0) == 1.0


def integrate_acute(dose: float, repair_h: float) -> tuple[float, float]:
    """Eqs. (6)-(7) from ``N_L = eta_L D``, ``N_PL = eta_PL D``."""

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        n_pl = y[1]
        return [EPS_2PL * n_pl**2, -EPS_PL * n_pl - EPS_2PL * n_pl**2]

    y0 = [ETA_L * dose, ETA_PL * dose]
    sol = solve_ivp(rhs, (0.0, repair_h), y0, method="LSODA", rtol=1e-12, atol=1e-14)
    return float(sol.y[0, -1]), float(sol.y[1, -1])


class TestErratum1989:
    """The equations as the erratum typesets them (doi:10.2307/3577534, p. 584).

    Written out term by term from the erratum, independently of the model's own
    arrangement. Eqs. (38) and (43) and footnote 2 belong to parts of the paper
    that are not implemented.
    """

    DOSE = 6.0

    @staticmethod
    def exposure(dose_rate: float) -> tuple[float, float, float]:
        """``N_L``, ``N_PL`` at the end of the exposure and ``eps``."""
        start = model().lesions_at_end_of_exposure(
            TestErratum1989.DOSE, dose_rate_Gy_per_h=dose_rate
        )
        return start.lethal, start.potentially_lethal, EPS_PL / EPS_2PL

    @pytest.mark.parametrize(("dose_rate", "t_r"), [(math.inf, 0.7), (2.0, 3.0), (0.5, 12.0)])
    def test_eq8_and_eq9(self, dose_rate: float, t_r: float) -> None:
        n_l0, n_pl0, eps = self.exposure(dose_rate)
        decay = math.exp(-EPS_PL * t_r)
        bracket = 1.0 + (n_pl0 / eps) * (1.0 - decay)
        eq8 = n_pl0 * decay / bracket
        eq9 = n_l0 + n_pl0 * (1.0 + n_pl0 / eps) * (1.0 - decay) / bracket - eps * math.log(bracket)
        lesions = model().lesions_after_repair(
            self.DOSE, dose_rate_Gy_per_h=dose_rate, repair_time_h=t_r
        )
        assert lesions.potentially_lethal == pytest.approx(eq8, rel=1e-12)
        assert lesions.lethal == pytest.approx(eq9, rel=1e-12)

    @pytest.mark.parametrize(("dose_rate", "t_r"), [(math.inf, 0.7), (2.0, 3.0), (0.5, 12.0)])
    def test_eq12_both_lines(self, dose_rate: float, t_r: float) -> None:
        n_l0, n_pl0, eps = self.exposure(dose_rate)
        bracket = 1.0 + (n_pl0 / eps) * (1.0 - math.exp(-EPS_PL * t_r))
        first_line = math.exp(-(n_l0 + n_pl0) + eps * math.log(bracket))
        second_line = math.exp(-(n_l0 + n_pl0)) * bracket**eps
        survival = model().survival(self.DOSE, dose_rate_Gy_per_h=dose_rate, repair_time_h=t_r)
        assert survival == pytest.approx(first_line, rel=1e-12)
        assert survival == pytest.approx(second_line, rel=1e-12)

    @pytest.mark.parametrize("t_r", [0.7, 3.0, math.inf])
    def test_eq17_acute_log_kill(self, t_r: float) -> None:
        eps = EPS_PL / EPS_2PL
        fixed = 1.0 if math.isinf(t_r) else 1.0 - math.exp(-EPS_PL * t_r)
        eq17 = (ETA_L + ETA_PL) * self.DOSE - eps * math.log(
            1.0 + (ETA_PL * self.DOSE / eps) * fixed
        )
        assert model().log_kill(self.DOSE, repair_time_h=t_r) == pytest.approx(eq17, rel=1e-12)

    @pytest.mark.parametrize("t_r", [0.7, 3.0])
    def test_eq24_derivative_before_the_limit(self, t_r: float) -> None:
        """The bracket of eq. (24) is ``d(-ln S)/dD`` of eq. (17) at any dose."""
        eps = EPS_PL / EPS_2PL
        fixed = 1.0 - math.exp(-EPS_PL * t_r)
        m, dose, h = model(), 8.0, 1e-4
        eq24 = ETA_L + ETA_PL - ETA_PL * fixed / (1.0 + (ETA_PL * dose / eps) * fixed)
        slope = (
            m.log_kill(dose + h, repair_time_h=t_r) - m.log_kill(dose - h, repair_time_h=t_r)
        ) / (2.0 * h)
        assert slope == pytest.approx(eq24, rel=1e-7)


class TestLinearQuadratic:
    @pytest.mark.parametrize("repair_h", [1.0, 4.0, math.inf])
    def test_eqs_20_21_against_the_series_of_eq17(self, repair_h: float) -> None:
        """``alpha = eta_L + eta_PL e^{-eps_PL t_r}`` (eq. 20) and
        ``beta = eta_PL^2 (1-e^{-eps_PL t_r})^2/(2 eps)`` (eq. 21)."""
        m = model()
        eps = EPS_PL / EPS_2PL
        decay = 0.0 if math.isinf(repair_h) else math.exp(-EPS_PL * repair_h)
        lq = m.alpha_beta(repair_time_h=repair_h)
        assert lq.alpha == pytest.approx(ETA_L + ETA_PL * decay, rel=1e-12)
        assert lq.beta == pytest.approx(ETA_PL**2 * (1.0 - decay) ** 2 / (2.0 * eps), rel=1e-12)
        doses = np.linspace(1e-4, 1e-2, 9)
        y = np.array([m.log_kill(d, repair_time_h=repair_h) for d in doses]) / doses
        slope, intercept = np.polyfit(doses, y, 1)
        assert intercept == pytest.approx(lq.alpha, rel=1e-6)
        assert slope == pytest.approx(lq.beta, rel=1e-3)

    @pytest.mark.parametrize("duration_h", [0.0, 0.5, 3.0, 20.0])
    def test_eq23_protraction_factor_is_lea_catcheside(self, duration_h: float) -> None:
        """Eq. (23): ``beta G(T)`` with ``G = 2(eps_PL T + e^{-eps_PL T} - 1)/(eps_PL T)^2``,
        the same function as [`lea_catcheside_g`] for one continuous block."""
        m = model()
        x = EPS_PL * duration_h
        g_printed = 1.0 if x == 0.0 else 2.0 * (x + math.exp(-x) - 1.0) / x**2
        g_core = lea_catcheside_g(
            DoseSchedule.continuous(1.0, duration_h=duration_h),
            repair_half_time_h=repair_half_time_h_from_rate(EPS_PL),
        )
        lq = m.alpha_beta(duration_h=duration_h)
        assert g_core == pytest.approx(g_printed, rel=1e-12)
        assert lq.alpha == pytest.approx(ETA_L)
        assert lq.beta == pytest.approx(ETA_PL**2 / (2.0 * EPS_PL / EPS_2PL) * g_printed, rel=1e-12)

    def test_eq23_is_the_low_dose_limit_of_eq13(self) -> None:
        """Eq. (23) neglects binary misrepair in eqs. (1)/(6): the full eq. (13) must
        approach it at low dose."""
        m, duration = model(), 4.0
        beta = m.alpha_beta(duration_h=duration).beta
        dose = 1e-3
        quad_part = (m.log_kill(dose, dose_rate_Gy_per_h=dose / duration) - ETA_L * dose) / dose**2
        assert quad_part == pytest.approx(beta, rel=1e-3)

    def test_eq23_needs_complete_repair(self) -> None:
        """Eq. (22) drops the potentially lethal lesions left at ``t_r``, so it is
        only a survival statement for ``t_r -> inf``."""
        with pytest.raises(ValueError, match="repair_time_h"):
            model().alpha_beta(repair_time_h=2.0, duration_h=1.0)

    def test_lq_dose_limit_is_infinite_without_repair_time(self) -> None:
        """At ``t_r = 0`` nothing is repaired or misrepaired: ``-ln S`` is exactly linear."""
        m = model()
        assert m.lq_dose_limit_Gy(repair_time_h=0.0) == math.inf
        lq = m.alpha_beta(repair_time_h=0.0)
        assert lq.beta == 0.0
        assert m.log_kill(30.0, repair_time_h=0.0) == pytest.approx(lq.alpha * 30.0, rel=1e-12)

    def test_thresholds_are_the_printed_expressions(self) -> None:
        m = model()
        assert m.low_dose_rate_threshold_Gy_per_h == pytest.approx(
            EPS_PL**2 / (2 * ETA_PL * EPS_2PL)
        )
        assert m.high_dose_rate_threshold_Gy_per_h == pytest.approx(
            EPS_PL**2 / (4 * ETA_PL * EPS_2PL)
        )
        eps = EPS_PL / EPS_2PL
        assert m.lq_dose_limit_Gy() == pytest.approx(3 * eps / (2 * ETA_PL))
        x = 1.0 - math.exp(-EPS_PL * 2.0)
        assert m.lq_dose_limit_Gy(repair_time_h=2.0) == pytest.approx(3 * eps / (2 * ETA_PL * x))


class TestCurtisArithmetic:
    """The paper's C3H10T1/2 set (sec. 'Comparison with experiment'): ``eta_L = 1/7.32``,
    ``eta_PL = 0.6 Gy^-1``, ``eps = 9.0``, ``eps_PL = 0.5 h^-1``.

    The 1989 erratum (doi:10.2307/3577534) does not touch these values. These
    tests check that the paper's printed consequences follow from its printed
    inputs through our equations; they are not goldens, and the set is not shipped
    as a preset (see ROADMAP).
    """

    @staticmethod
    def c3h() -> LPLModel:
        return LPLModel(
            lethal_yield_per_Gy=1.0 / 7.32,
            potentially_lethal_yield_per_Gy=0.6,
            repair_rate_per_h=0.5,
            binary_misrepair_rate_per_h=0.5 / 9.0,
        )

    def test_eta_L_is_printed_as_0_1366(self) -> None:
        assert round(self.c3h().lethal_yield_per_Gy, 4) == 0.1366

    def test_low_dose_rate_threshold_is_printed_as_3_75_Gy_per_h(self) -> None:
        assert self.c3h().low_dose_rate_threshold_Gy_per_h == pytest.approx(3.75)

    def test_lq_dose_limit_is_printed_as_22_5_Gy(self) -> None:
        assert self.c3h().lq_dose_limit_Gy() == pytest.approx(22.5)

    def test_beta_is_printed_as_0_02(self) -> None:
        lq = self.c3h().alpha_beta()
        assert lq.beta == pytest.approx(0.02)
        assert lq.alpha == pytest.approx(0.1366, abs=5e-5)


class TestInterface:
    def test_no_paper_parameter_set_ships(self) -> None:
        """No preset ships yet: bundling the paper's fitted sets is open work (ROADMAP)."""
        assert not hasattr(LPLModel, "published_presets")
        assert [name for name in vars(LPLModel) if "curtis" in name.lower()] == []

    def test_capabilities(self) -> None:
        assert LPLModel.capabilities == ModelCapabilities(
            ion_route=False, mixed_field=False, lq_exact=False
        )

    def test_is_not_a_biophysical_model(self) -> None:
        from pyradbio.models.base import BiophysicalModel

        assert not issubclass(LPLModel, BiophysicalModel)

    def test_epsilon_is_the_rate_ratio(self) -> None:
        assert model().epsilon == pytest.approx(EPS_PL / EPS_2PL)

    @pytest.mark.parametrize(
        "kw",
        [
            {"lethal_yield_per_Gy": -0.1},
            {"potentially_lethal_yield_per_Gy": 0.0},
            {"repair_rate_per_h": 0.0},
            {"binary_misrepair_rate_per_h": -1.0},
        ],
    )
    def test_invalid_parameters_are_rejected(self, kw: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            model(**kw)

    def test_bad_arguments_are_rejected(self) -> None:
        m = model()
        with pytest.raises(ValueError, match="dose_Gy"):
            m.survival(-1.0)
        with pytest.raises(ValueError, match="dose_rate"):
            m.survival(1.0, dose_rate_Gy_per_h=0.0)
        with pytest.raises(ValueError, match="repair_time_h"):
            m.survival(1.0, repair_time_h=-1.0)
        with pytest.raises(ValueError, match="duration_h"):
            m.alpha_beta(duration_h=-1.0)
