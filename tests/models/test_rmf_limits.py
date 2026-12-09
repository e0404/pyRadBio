"""RMF reduces to RMR and to LPL in the limits Carlson et al. 2008 state.

Carlson, Stewart, Semenenko & Sandison 2008 (doi:10.1667/RR1046.1), sec. "RMF
model", after eq. (8):

- **RMR** (Tobias 1985) when ``lambda_F = 0``, ``f_R = 1`` and intratrack binary
  misrepair is negligible (``eta f_R z_F Sigma << lambda``);
- **LPL** (Curtis 1986) when intratrack binary misrepair is negligible,
  ``phi = 0``, ``lambda_F = 0`` and ``gamma = 1``.

Each limit is checked three ways: on the LQ coefficients (eqs. 9-10), on the
full acute dose response, and on the kinetic equations (7)-(8) integrated
numerically, including a protracted exposure with a finite repair time for LPL.
The parameter values are illustrative, not from any paper.

The dictionary between the three notations (Carlson per cell):

| RMF (Carlson) | RMR (Tobias) | LPL (Curtis) |
| --- | --- | --- |
| ``f_R Sigma`` | ``delta`` (``f_R = 1``) | ``eta_PL`` |
| ``(1 - f_R) Sigma`` | 0 | ``eta_L`` |
| ``lambda = lambda_R`` | ``lambda`` | ``eps_PL`` |
| ``eta`` | ``kappa`` | ``eps_2PL`` |
| ``theta = (1-a) phi`` | ``1 - phi`` (fidelity) | 0 |
| ``gamma`` | ``1 - psi`` | 1 |
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pyradbio.core.photon import PhotonParameters
from pyradbio.core.radiation import Ion
from pyradbio.micro.mcds import GBP_PER_CELL
from pyradbio.models.lpl import LPLModel
from pyradbio.models.rmf import CO60_REFERENCE, Z_F_PREFACTOR, RMFKinetics, RMFModel
from pyradbio.models.rmr import RMRModel

SIGMA = 40.0  # DSB per Gy per cell, Carlson's "typically ~40" for low LET
LAMBDA_R, ETA = 0.5, 0.02  # 1/h and 1/(h DSB)
DOSES = (0.5, 2.0, 8.0, 25.0)


def integrate(
    kin: RMFKinetics,
    *,
    sigma: float,
    z_f: float,
    dose: float,
    dose_rate: float = math.inf,
    repair_h: float = 200.0,
) -> tuple[float, float]:
    """Eqs. (7)-(8): ``(L, F)`` after the exposure and ``repair_h`` of repair.

    An acute dose starts from ``L = f_R Sigma D`` and ``F = (1 - f_R) Sigma D``.
    """
    f_r = kin.rejoinable_fraction

    def rhs(_t: float, y: np.ndarray, rate: float) -> list[float]:
        dl, df = kin.rates(y[0], dsb_per_Gy=sigma, z_F_Gy=z_f, dose_rate_Gy_per_h=rate)
        return [dl, df]

    opts = {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12}
    if math.isinf(dose_rate):
        y = np.array([f_r * sigma * dose, (1.0 - f_r) * sigma * dose])
    else:
        exposure = dose / dose_rate
        y = solve_ivp(rhs, (0.0, exposure), [0.0, 0.0], args=(dose_rate,), **opts).y[:, -1]
    if repair_h > 0.0:
        y = solve_ivp(rhs, (0.0, repair_h), y, args=(0.0,), **opts).y[:, -1]
    return float(y[0]), float(y[1])


# ---- the two limits ---------------------------------------------------------

PHI_T, PSI = 0.9, 0.25  # Tobias fidelity and viable quadratic misrepair
MISREPAIR = 0.4  # Carlson's (1 - a)


def rmr_limit() -> tuple[RMFKinetics, RMRModel]:
    kin = RMFKinetics(
        repair_rate_per_h=LAMBDA_R,
        binary_misrepair_rate_per_h=ETA,
        misrepair_probability=MISREPAIR,
        lethal_misrepair_probability=(1.0 - PHI_T) / MISREPAIR,
        lethal_exchange_fraction=1.0 - PSI,
        fixation_rate_per_h=0.0,
        rejoinable_fraction=1.0,
    )
    rmr = RMRModel(
        lesion_yield_per_Gy=SIGMA,
        linear_repair_rate_per_h=LAMBDA_R,
        quadratic_repair_rate_per_h=ETA,
        fidelity=PHI_T,
        viable_misrepair=PSI,
    )
    return kin, rmr


F_R = 0.8


def lpl_limit() -> tuple[RMFKinetics, LPLModel]:
    kin = RMFKinetics(
        repair_rate_per_h=LAMBDA_R,
        binary_misrepair_rate_per_h=ETA,
        misrepair_probability=MISREPAIR,
        lethal_misrepair_probability=0.0,
        lethal_exchange_fraction=1.0,
        fixation_rate_per_h=0.0,
        rejoinable_fraction=F_R,
    )
    lpl = LPLModel(
        lethal_yield_per_Gy=(1.0 - F_R) * SIGMA,
        potentially_lethal_yield_per_Gy=F_R * SIGMA,
        repair_rate_per_h=LAMBDA_R,
        binary_misrepair_rate_per_h=ETA,
    )
    return kin, lpl


class TestRMFKinetics:
    def test_theta_and_kappa_are_carlsons_definitions(self) -> None:
        """``theta = [(1-a) phi lambda_R + lambda_F]/lambda`` and
        ``kappa = (eta/lambda)(gamma - theta)`` (Carlson, after eqs. 8 and 10)."""
        kin = RMFKinetics(
            repair_rate_per_h=0.6,
            binary_misrepair_rate_per_h=0.03,
            misrepair_probability=0.3,
            lethal_misrepair_probability=0.5,
            lethal_exchange_fraction=0.5,
            fixation_rate_per_h=0.1,
        )
        lam = 0.7
        theta = (0.3 * 0.5 * 0.6 + 0.1) / lam
        assert kin.total_rate_per_h == pytest.approx(lam)
        assert kin.theta == pytest.approx(theta)
        assert kin.kappa == pytest.approx(0.03 / lam * (0.5 - theta))

    def test_eqs_9_and_10(self) -> None:
        kin, _ = lpl_limit()
        kin = RMFKinetics(**{**_fields(kin), "lethal_misrepair_probability": 0.3})
        z_f = 0.8
        f_s = F_R * SIGMA
        assert kin.alpha(dsb_per_Gy=SIGMA, z_F_Gy=z_f) == pytest.approx(
            (1.0 - F_R * (1.0 - kin.theta)) * SIGMA + kin.kappa * z_f * f_s**2
        )
        assert kin.beta(dsb_per_Gy=SIGMA) == pytest.approx(0.5 * kin.kappa * f_s**2)

    @pytest.mark.parametrize("dose", DOSES)
    def test_acute_closed_form_solves_eqs_7_and_8(self, dose: float) -> None:
        """Outside both limits: fixation, unrejoinable DSBs and intratrack pairing on."""
        kin = RMFKinetics(
            repair_rate_per_h=LAMBDA_R,
            binary_misrepair_rate_per_h=ETA,
            misrepair_probability=0.3,
            lethal_misrepair_probability=0.5,
            lethal_exchange_fraction=0.5,
            fixation_rate_per_h=0.05,
            rejoinable_fraction=0.9,
        )
        z_f = 0.4
        _, f = integrate(kin, sigma=SIGMA, z_f=z_f, dose=dose)
        assert kin.log_kill_acute(dose, dsb_per_Gy=SIGMA, z_F_Gy=z_f) == pytest.approx(f, rel=1e-8)

    def test_eq9_is_the_first_order_series_of_the_kinetics(self) -> None:
        """Eq. (9) treats intratrack pairing to first order in ``eta f_R z_F Sigma/lambda``;
        the exact initial slope of eqs. (7)-(8) differs at second order only."""
        kin = RMFKinetics(**{**_fields(lpl_limit()[0]), "lethal_misrepair_probability": 0.3})
        for z_f, tol in ((1e-3, 1e-5), (1e-2, 1e-3)):
            h = 1e-7
            slope = kin.log_kill_acute(h, dsb_per_Gy=SIGMA, z_F_Gy=z_f) / h
            assert slope == pytest.approx(kin.alpha(dsb_per_Gy=SIGMA, z_F_Gy=z_f), rel=tol)


def _fields(kin: RMFKinetics) -> dict[str, float]:
    names = (
        "repair_rate_per_h",
        "binary_misrepair_rate_per_h",
        "misrepair_probability",
        "lethal_misrepair_probability",
        "lethal_exchange_fraction",
        "fixation_rate_per_h",
        "rejoinable_fraction",
    )
    return {name: getattr(kin, name) for name in names}


class TestRMRLimit:
    def test_lq_coefficients(self) -> None:
        kin, rmr = rmr_limit()
        lq = rmr.alpha_beta()
        assert kin.alpha(dsb_per_Gy=SIGMA, z_F_Gy=0.0) == pytest.approx(lq.alpha, rel=1e-12)
        assert kin.beta(dsb_per_Gy=SIGMA) == pytest.approx(lq.beta, rel=1e-12)

    @pytest.mark.parametrize("dose", DOSES)
    def test_acute_dose_response(self, dose: float) -> None:
        """Tobias eq. (10) at complete repair is RMF's exact acute solution."""
        kin, rmr = rmr_limit()
        log_kill = kin.log_kill_acute(dose, dsb_per_Gy=SIGMA, z_F_Gy=0.0)
        assert log_kill == pytest.approx(rmr.log_kill(dose), rel=1e-12)

    @pytest.mark.parametrize("repair_h", [0.5, 3.0, 200.0])
    def test_kinetics_with_a_finite_repair_time(self, repair_h: float) -> None:
        """Eqs. (7)-(8) integrated: ``L + F`` at ``t`` is Tobias's lethal tally
        ``U0 - phi R_L - psi R_Q``, unrepaired lesions counted lethal."""
        kin, rmr = rmr_limit()
        el, f = integrate(kin, sigma=SIGMA, z_f=0.0, dose=3.0, repair_h=repair_h)
        assert el + f == pytest.approx(rmr.log_kill(3.0, repair_time_h=repair_h), rel=1e-8)

    def test_intratrack_pairing_breaks_the_limit(self) -> None:
        kin, rmr = rmr_limit()
        assert kin.alpha(dsb_per_Gy=SIGMA, z_F_Gy=0.5) > rmr.alpha_beta().alpha * 1.01


class TestLPLLimit:
    def test_lq_coefficients(self) -> None:
        kin, lpl = lpl_limit()
        lq = lpl.alpha_beta()
        assert kin.alpha(dsb_per_Gy=SIGMA, z_F_Gy=0.0) == pytest.approx(lq.alpha, rel=1e-12)
        assert kin.beta(dsb_per_Gy=SIGMA) == pytest.approx(lq.beta, rel=1e-12)

    @pytest.mark.parametrize("dose", DOSES)
    def test_acute_dose_response(self, dose: float) -> None:
        """Curtis eq. (16) at ``t_r -> inf`` is RMF's exact acute solution."""
        kin, lpl = lpl_limit()
        log_kill = kin.log_kill_acute(dose, dsb_per_Gy=SIGMA, z_F_Gy=0.0)
        assert log_kill == pytest.approx(lpl.log_kill(dose), rel=1e-12)

    @pytest.mark.parametrize(("dose_rate", "repair_h"), [(2.0, 1.0), (30.0, 4.0), (0.5, 200.0)])
    def test_kinetics_at_a_finite_dose_rate(self, dose_rate: float, repair_h: float) -> None:
        """Eqs. (7)-(8) integrated through a constant-rate exposure and ``t_r`` of
        repair; LPL fixes what is left, so its ``-ln S`` (eq. 13) is ``L + F``."""
        kin, lpl = lpl_limit()
        el, f = integrate(
            kin, sigma=SIGMA, z_f=0.0, dose=2.0, dose_rate=dose_rate, repair_h=repair_h
        )
        expected = lpl.log_kill(2.0, dose_rate_Gy_per_h=dose_rate, repair_time_h=repair_h)
        assert el + f == pytest.approx(expected, rel=1e-8)

    def test_lethal_misrepair_breaks_the_limit(self) -> None:
        kin, lpl = lpl_limit()
        off = RMFKinetics(**{**_fields(kin), "lethal_misrepair_probability": 0.2})
        assert off.alpha(dsb_per_Gy=SIGMA, z_F_Gy=0.0) > lpl.alpha_beta().alpha * 1.01


# ---- the same limits on RMFModel, Frese's per-Gbp formulation ----------------

CARBON = Ion(Z=6, A=12, energy_MeV_u=200.0)
NO_INTRATRACK_UM = 1.0e6  # z_F = 0.204 LET/d^2 -> 0: intratrack pairing negligible


def rmf_with(theta_per_Gbp: float, kappa_per_Gbp2: float, **kw: float) -> RMFModel:
    """An RMFModel whose derived ``theta``/``kappa`` are the given ones.

    Frese eqs. (5)-(6) at the reference radiation give the photon parameters.
    """
    d = kw.get("site_diameter_um", NO_INTRATRACK_UM)
    sigma_x = CO60_REFERENCE.dsb_per_Gy_per_Gbp
    z_f_x = Z_F_PREFACTOR * CO60_REFERENCE.let_keV_um / d**2
    photon = PhotonParameters(
        alpha_x=theta_per_Gbp * sigma_x + kappa_per_Gbp2 * z_f_x * sigma_x**2,
        beta_x=0.5 * kappa_per_Gbp2 * sigma_x**2,
    )
    return RMFModel(photon=photon, reference_radiation=CO60_REFERENCE, site_diameter_um=d)


class TestRMFModelLimits:
    """``theta = G theta_C`` [Gbp], ``kappa = G^2 kappa_C`` [Gbp^2], ``Sigma_cell = G Sigma``."""

    G = GBP_PER_CELL

    def test_rmr_limit(self) -> None:
        kin, _ = rmr_limit()
        model = rmf_with(self.G * kin.theta, self.G**2 * kin.kappa)
        delta = self.G * model.dsb_per_Gy_per_Gbp(CARBON)
        rmr = RMRModel(
            lesion_yield_per_Gy=delta,
            linear_repair_rate_per_h=LAMBDA_R,
            quadratic_repair_rate_per_h=ETA,
            fidelity=PHI_T,
            viable_misrepair=PSI,
        )
        lq, expected = model.alpha_beta(CARBON), rmr.alpha_beta()
        assert lq.alpha == pytest.approx(expected.alpha, rel=1e-9)
        assert lq.beta == pytest.approx(expected.beta, rel=1e-12)

    def test_lpl_limit(self) -> None:
        kin, _ = lpl_limit()
        assert kin.theta == 0.0
        model = rmf_with(0.0, self.G**2 * kin.kappa)
        sigma_cell = self.G * model.dsb_per_Gy_per_Gbp(CARBON)
        lpl = LPLModel(
            lethal_yield_per_Gy=(1.0 - F_R) * sigma_cell,
            potentially_lethal_yield_per_Gy=F_R * sigma_cell,
            repair_rate_per_h=LAMBDA_R,
            binary_misrepair_rate_per_h=ETA,
        )
        expected = lpl.alpha_beta()
        alpha = model.carlson_alpha(CARBON, rejoinable_fraction=F_R)
        beta = model.carlson_beta(CARBON, rejoinable_fraction=F_R)
        assert alpha == pytest.approx(expected.alpha, rel=1e-9)
        assert beta == pytest.approx(expected.beta, rel=1e-12)

    @pytest.mark.parametrize("f_r", [0.6, 1.0])
    def test_rmf_model_is_the_lq_of_the_kinetics(self, f_r: float) -> None:
        """With intratrack pairing on (a 5 um nucleus), RMFModel's Carlson forms are
        RMFKinetics's eqs. (9)-(10) in per-Gbp units."""
        kin = RMFKinetics(
            repair_rate_per_h=LAMBDA_R,
            binary_misrepair_rate_per_h=ETA,
            misrepair_probability=0.3,
            lethal_misrepair_probability=0.5,
            lethal_exchange_fraction=0.5,
            fixation_rate_per_h=0.05,
            rejoinable_fraction=f_r,
        )
        model = rmf_with(self.G * kin.theta, self.G**2 * kin.kappa, site_diameter_um=5.0)
        sigma_cell = self.G * model.dsb_per_Gy_per_Gbp(CARBON)
        z_f = model.z_F_Gy(model.let_keV_um(CARBON))
        alpha = model.carlson_alpha(CARBON, rejoinable_fraction=f_r)
        assert alpha == pytest.approx(kin.alpha(dsb_per_Gy=sigma_cell, z_F_Gy=z_f), rel=1e-9)
        beta = model.carlson_beta(CARBON, rejoinable_fraction=f_r)
        assert beta == pytest.approx(kin.beta(dsb_per_Gy=sigma_cell), rel=1e-12)


class TestRMFKineticsGuardRails:
    @pytest.mark.parametrize(
        "kw",
        [
            {"repair_rate_per_h": -0.1},
            {"binary_misrepair_rate_per_h": 0.0},
            {"misrepair_probability": 1.5},
            {"lethal_misrepair_probability": -0.2},
            {"lethal_exchange_fraction": 2.0},
            {"fixation_rate_per_h": -1.0},
            {"rejoinable_fraction": 0.0},
            {"repair_rate_per_h": 0.0, "fixation_rate_per_h": 0.0},
        ],
    )
    def test_invalid_parameters_are_rejected(self, kw: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            RMFKinetics(**{**_fields(rmr_limit()[0]), **kw})

    def test_negative_inputs_are_rejected(self) -> None:
        kin, _ = rmr_limit()
        with pytest.raises(ValueError, match="dose_Gy"):
            kin.log_kill_acute(-1.0, dsb_per_Gy=SIGMA, z_F_Gy=0.0)
        with pytest.raises(ValueError, match="z_F_Gy"):
            kin.alpha(dsb_per_Gy=SIGMA, z_F_Gy=-1.0)
        with pytest.raises(ValueError, match="dsb_per_Gy"):
            kin.beta(dsb_per_Gy=-1.0)
