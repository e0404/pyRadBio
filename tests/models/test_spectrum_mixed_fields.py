"""Mixed radiation fields for the spectrum-driven MKM family.

Every model of the family mixes a field on the **dose-weighted single-event
spectrum** ``d_mix(y) = sum_i w_i d_i(y)`` (``w_i`` the dose fractions), which
each paper states in the form of the moments it integrates:

* mMKM / IMK: dose-averaged ``z*_1D`` (Inaniwa 2010 eq. 8,
  doi:10.1088/0031-9155/55/22/008);
* SMK: dose-averaged ``z_d,D``, ``z*_d,D`` and ``z_n,D`` (Inaniwa & Kanematsu
  2018 eqs. 29-31, doi:10.1088/1361-6560/aabede), then eqs. (15), (16), (24);
* OSMK: the same three averages (2021 eqs. 22-24, doi:10.1088/1361-6560/ac29cc),
  with ``R`` evaluated at the *field's* ``z_d,D``;
* MCF MKM: dose-averaged ``alpha`` and ``sqrt(beta)`` (Hartzell 2025 eq. 5,
  doi:10.1088/1361-6560/adcfec), which for this model *is* the dose-weighted
  ``d(y)``.

The oracles are written out here, independent of `pyradbio.core.mixing`. The
moment models share one site geometry so the impact-parameter cache serves all
of them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.integrate import simpson

from pyradbio.core.protraction import DoseSchedule
from pyradbio.core.radiation import Ion, RadiationField, SpectrumComponent
from pyradbio.micro.lineal_energy import AmorphousTrackEngine, Spectrum, SphericalSite
from pyradbio.models.mkm import (
    OSMK2021,
    OSMK2023,
    IMKModel,
    MCFMKMModel,
    ModifiedMKM,
    StochasticMKM,
)
from pyradbio.track.kiefer_chatterjee import KieferChatterjeeRadialDose
from pyradbio.track.stopping_power import default_stopping_power

# One site geometry for every moment model: (r_d, R_n, z0) of the HSG SMK column
# of Inaniwa & Kanematsu 2018 table 1. The cell parameters differ per model.
GEOMETRY: dict[str, Any] = {"domain_radius_um": 0.28, "nucleus_radius_um": 8.1, "z0_Gy": 66.0}

MMKM = ModifiedMKM(alpha0_Gy_inv=0.150, beta0_Gy2=0.0593, **GEOMETRY)
SMK = StochasticMKM.hsg_inaniwa2018()
OSMK21 = OSMK2021.hsg_inaniwa2021(**GEOMETRY)
OSMK23 = OSMK2023.hsg_inaniwa2023(**GEOMETRY)
IMK = IMKModel.hsg_matsuya2025(**GEOMETRY)
SP = default_stopping_power()


class _LognormalEngine:
    """A smooth stand-in spectrum engine: a log-normal ``f(y)`` with ``y_D = 1.1 LET``.

    The MCF MKM is engine-agnostic, and a spectrum that varies smoothly with
    energy lets the quadrature and regridding claims be tested tightly (the
    default amorphous engine's ``y_D(E)`` moves in steps of several percent).
    """

    def single_event_spectrum(self, ion: Ion, y_grid_keV_um: Any = None) -> Spectrum:
        sigma = 0.35
        median = 1.1 * SP.let_keV_um(ion) / math.exp(1.5 * sigma * sigma)
        y = np.geomspace(median * math.exp(-6.0 * sigma), median * math.exp(6.0 * sigma), 2001)
        f = np.exp(-((np.log(y / median)) ** 2) / (2.0 * sigma * sigma)) / y
        return Spectrum(y_keV_um=y, f=f / float(simpson(f, x=y)))


MCF = MCFMKMModel(engine=_LognormalEngine())
MCF_DEFAULT = MCFMKMModel()

MOMENT_MODELS = [MMKM, SMK, OSMK21, OSMK23, IMK]
ALL_MODELS = [*MOMENT_MODELS, MCF]
IDS = ["mMKM", "SMK", "OSMK2021", "OSMK2023", "IMK", "MCF"]

LOW = Ion(Z=6, A=12, energy_MeV_u=12.0)  # high LET, saturating
HIGH = Ion(Z=6, A=12, energy_MeV_u=200.0)  # low LET
PROTON = Ion(Z=1, A=1, energy_MeV_u=20.0)


def _field(*parts: tuple[Ion, float]) -> RadiationField:
    return RadiationField([SpectrumComponent(ion, dose_Gy=dose) for ion, dose in parts])


def _mean(values: list[float], weights: list[float]) -> float:
    return sum(v * w for v, w in zip(values, weights, strict=True)) / sum(weights)


# ---- capability and the degenerate fields ---------------------------------


@pytest.mark.parametrize("model", ALL_MODELS, ids=IDS)
def test_family_declares_mixed_field_support(model: Any) -> None:
    assert type(model).capabilities.mixed_field is True


@pytest.mark.parametrize("model", ALL_MODELS, ids=IDS)
def test_one_component_field_is_the_monoenergetic_result(model: Any) -> None:
    """A field of one ion is that ion, on every entry point."""
    field = _field((LOW, 1.7))
    mono, mixed = model.alpha_beta(LOW), model.alpha_beta(field)
    assert mixed.alpha == pytest.approx(mono.alpha, rel=1e-13)
    assert mixed.beta == pytest.approx(mono.beta, rel=1e-13)
    assert model.survival(field, 2.0) == pytest.approx(model.survival(LOW, 2.0), rel=1e-12)
    assert model.dose_for_survival(field, 0.1) == pytest.approx(
        model.dose_for_survival(LOW, 0.1), rel=1e-12
    )
    assert model.rbe_at_survival(field, 0.1) == pytest.approx(
        model.rbe_at_survival(LOW, 0.1), rel=1e-12
    )
    assert model.rbe_at_dose(field, 2.0) == pytest.approx(model.rbe_at_dose(LOW, 2.0), rel=1e-12)


@pytest.mark.parametrize("model", ALL_MODELS, ids=IDS)
def test_splitting_a_beam_into_two_identical_halves_changes_nothing(model: Any) -> None:
    whole = _field((LOW, 2.0), (HIGH, 1.0))
    split = _field((LOW, 1.0), (HIGH, 1.0), (LOW, 1.0))
    a, b = model.alpha_beta(whole), model.alpha_beta(split)
    assert b.alpha == pytest.approx(a.alpha, rel=1e-13)
    assert b.beta == pytest.approx(a.beta, rel=1e-13)
    assert model.survival(split, 3.0) == pytest.approx(model.survival(whole, 3.0), rel=1e-12)


@pytest.mark.parametrize("model", ALL_MODELS, ids=IDS)
def test_only_the_dose_fractions_matter(model: Any) -> None:
    """Scaling every component dose by one factor leaves the mix unchanged."""
    a = model.alpha_beta(_field((LOW, 1.0), (HIGH, 3.0)))
    b = model.alpha_beta(_field((LOW, 0.2), (HIGH, 0.6)))
    assert b.alpha == pytest.approx(a.alpha, rel=1e-13)
    assert b.beta == pytest.approx(a.beta, rel=1e-13)


# ---- the mixing rule, per model -------------------------------------------


@pytest.mark.parametrize("model", [MMKM, IMK], ids=["mMKM", "IMK"])
def test_mmkm_mixes_on_z_star_so_alpha_is_linear_in_the_dose_weights(model: Any) -> None:
    """Inaniwa 2010 eq. (8): ``z*_1D`` is dose-averaged; ``beta = beta0``."""
    a_low, a_high = model.alpha_beta(LOW).alpha, model.alpha_beta(HIGH).alpha
    for w in (0.25, 0.5, 0.9):
        lq = model.alpha_beta(_field((LOW, w), (HIGH, 1.0 - w)))
        assert lq.alpha == pytest.approx(w * a_low + (1.0 - w) * a_high, rel=1e-12)
        assert lq.beta == model.beta0


def test_smk_mixes_the_three_specific_energy_moments() -> None:
    """Inaniwa & Kanematsu 2018 eqs. (29)-(31), then eqs. (15), (16) and (24)."""
    doses = [1.0, 2.5, 0.5]
    ions = [LOW, HIGH, PROTON]
    z = [SMK.specific_energies(ion) for ion in ions]
    z_1D = _mean([m.z_1D_Gy for m in z], doses)
    z_star = _mean([m.z_star_1D_Gy for m in z], doses)
    z_n = _mean([m.z_nucleus_Gy for m in z], doses)
    field = _field(*zip(ions, doses, strict=True))

    lq = SMK.alpha_beta(field)
    assert lq.alpha == pytest.approx(SMK.alpha0 + SMK.beta0 * z_star, rel=1e-12)
    assert lq.beta == pytest.approx(SMK.beta0 * z_star / z_1D, rel=1e-12)

    dose = np.array([0.5, 2.0, 6.0])
    expected = SMK.survival_from_specific_energies(
        dose, z_star_1D_Gy=z_star, z_1D_Gy=z_1D, z_nucleus_Gy=z_n
    )
    assert SMK.survival(field, dose) == pytest.approx(expected, rel=1e-12)
    d10 = SMK.dose_for_survival(field, 0.1)
    assert SMK.survival(field, d10) == pytest.approx(0.1, rel=1e-9)


def test_smk_beta_is_not_the_dose_averaged_square_root() -> None:
    """The ratio of two dose averages is not the generic LQ rule; pin the difference."""
    field = _field((LOW, 1.0), (HIGH, 1.0))
    generic = (
        0.5 * math.sqrt(SMK.alpha_beta(LOW).beta) + 0.5 * math.sqrt(SMK.alpha_beta(HIGH).beta)
    ) ** 2
    assert SMK.alpha_beta(field).beta < 0.9 * generic


def test_smk_alpha_is_linear_in_the_dose_weights() -> None:
    a_low, a_high = SMK.alpha_beta(LOW).alpha, SMK.alpha_beta(HIGH).alpha
    lq = SMK.alpha_beta(_field((LOW, 0.3), (HIGH, 0.7)))
    assert lq.alpha == pytest.approx(0.3 * a_low + 0.7 * a_high, rel=1e-12)


def test_mcf_mixing_is_dose_averaged_alpha_and_sqrt_beta() -> None:
    """Hartzell 2025 eq. (5): ``alpha`` and ``sqrt(beta)`` are dose-averaged."""
    lq_low, lq_high = MCF_DEFAULT.alpha_beta(LOW), MCF_DEFAULT.alpha_beta(HIGH)
    lq = MCF_DEFAULT.alpha_beta(_field((LOW, 0.3), (HIGH, 0.7)))
    assert lq.alpha == pytest.approx(0.3 * lq_low.alpha + 0.7 * lq_high.alpha, rel=1e-12)
    root = 0.3 * math.sqrt(lq_low.beta) + 0.7 * math.sqrt(lq_high.beta)
    assert lq.beta == pytest.approx(root * root, rel=1e-12)


def test_mcf_mixing_equals_the_model_on_the_dose_weighted_spectrum() -> None:
    """Both terms of the MCF MKM are linear in ``d(y)``, so the rule *is* ``d_mix(y)``."""
    field = _field((LOW, 0.3), (HIGH, 0.7))
    y, d = MCF.field_dose_spectrum(field)
    assert float(simpson(d, x=y)) == pytest.approx(1.0, rel=1e-12)
    from_spectrum = MCF.alpha_beta_from_dose_spectrum(y, d)
    lq = MCF.alpha_beta(field)
    assert from_spectrum.alpha == pytest.approx(lq.alpha, rel=1e-5)
    assert from_spectrum.beta == pytest.approx(lq.beta, rel=1e-5)


def test_field_dose_spectrum_of_one_ion_is_its_own_spectrum() -> None:
    spectrum = MCF_DEFAULT._single_event_spectrum(LOW)
    for field in (LOW, _field((LOW, 1.0)), _field((LOW, 0.5), (LOW, 0.5))):
        y, d = MCF_DEFAULT.field_dose_spectrum(field)
        assert np.array_equal(y, spectrum.y_keV_um)
        # ... renormalised to unit area, as every model integral does.
        assert d == pytest.approx(spectrum.d / simpson(spectrum.d, x=y), rel=1e-12)


def test_field_dose_spectrum_integrates_a_binned_component_on_the_sub_grid() -> None:
    lo, hi = 8.0, 40.0
    centre = Ion(6, 12, math.sqrt(lo * hi))
    field = RadiationField(
        [SpectrumComponent(centre, fluence=1.0e7, energy_lo_MeV_u=lo, energy_hi_MeV_u=hi)]
    )
    y, d = MCF.field_dose_spectrum(field)
    lq = MCF.alpha_beta(field)
    assert MCF.alpha_beta_from_dose_spectrum(y, d).alpha == pytest.approx(lq.alpha, rel=1e-5)
    assert MCF.alpha_beta(centre).alpha != pytest.approx(lq.alpha, rel=1e-2)


class _BoxEngine:
    """Uniform ``f(y)`` on a ``y`` range chosen by the ion's energy: sharp support edges."""

    def __init__(self, ranges: dict[float, tuple[float, float]]) -> None:
        self.ranges = ranges

    def single_event_spectrum(self, ion: Ion, y_grid_keV_um: Any = None) -> Spectrum:
        lo, hi = self.ranges[ion.energy_MeV_u]
        y = np.linspace(lo, hi, 101)
        return Spectrum(y_keV_um=y, f=np.full(y.size, 1.0 / (hi - lo)))


@pytest.mark.parametrize(
    "ranges",
    [
        {12.0: (100.0, 200.0), 200.0: (1.0, 2.0)},  # disjoint, a wide empty gap
        {12.0: (2.0, 6.0), 200.0: (1.0, 3.0)},  # partial overlap
        {12.0: (1.0, 4.0), 200.0: (2.0, 3.0)},  # one support inside the other
        {12.0: (2.0, 4.0), 200.0: (1.0, 2.0)},  # touching
    ],
    ids=["disjoint", "overlap", "nested", "touching"],
)
def test_field_dose_spectrum_keeps_each_components_mass_across_support_edges(
    ranges: dict[float, tuple[float, float]],
) -> None:
    """Spectra with sharp, non-coinciding support edges must not gain or lose mass.

    Simpson on the plain union of the components' nodes bridges a gap (or a
    support edge) with a parabola and invents spectral mass there: for the
    disjoint pair the low component came out with ~45 times its area.
    """
    model = MCFMKMModel(engine=_BoxEngine(ranges))
    w_low, w_high = 0.3, 0.7
    field = _field((LOW, w_low), (HIGH, w_high))
    y, d = model.field_dose_spectrum(field)
    assert np.all(np.diff(y) > 0.0)
    assert float(simpson(d, x=y)) == pytest.approx(1.0, rel=1e-12)

    # d(y) = 2y/(hi^2 - lo^2) on [lo, hi]: the moments are closed form.
    def moment(lo: float, hi: float, power: int) -> float:
        return 2.0 * (hi ** (power + 2) - lo ** (power + 2)) / ((power + 2) * (hi**2 - lo**2))

    for power in (1, 2, -1):
        expected = w_low * moment(*ranges[12.0], power) + w_high * moment(*ranges[200.0], power)
        assert float(simpson(y**power * d, x=y)) == pytest.approx(expected, rel=1e-4)

    lq = model.alpha_beta(field)
    from_spectrum = model.alpha_beta_from_dose_spectrum(y, d)
    assert from_spectrum.alpha == pytest.approx(lq.alpha, rel=1e-4)
    assert from_spectrum.beta == pytest.approx(lq.beta, rel=1e-4)


def test_field_dose_spectrum_refuses_a_field_without_dose() -> None:
    with pytest.raises(ValueError, match="total dose"):
        MCF.field_dose_spectrum(_field((LOW, 0.0), (HIGH, 0.0)))


def test_mmkm_on_the_dose_weighted_spectrum_matches_its_engine_route() -> None:
    """With an injected engine mMKM is on the ``d(y)`` route; so is its mixed field."""
    sp = default_stopping_power()
    engine = AmorphousTrackEngine(
        radial_dose=KieferChatterjeeRadialDose(stopping_power=sp),
        site=SphericalSite(diameter_um=0.56),
        stopping_power=sp,
    )
    model = ModifiedMKM(domain_radius_um=0.28, engine=engine)
    field = _field((LOW, 0.4), (HIGH, 0.6))
    y, d = model.field_dose_spectrum(field)
    # The amorphous engine's d(y) is not smooth near its upper edge, so regridding
    # it costs up to about 1%; the smooth-engine tests above pin the identity.
    assert model.alpha_beta_from_dose_spectrum(y, d).alpha == pytest.approx(
        model.alpha_beta(field).alpha, rel=1.5e-2
    )


def test_fluence_components_are_weighted_by_the_models_own_let() -> None:
    fluences = {LOW: 2.0e7, HIGH: 9.0e7}
    by_fluence = RadiationField([SpectrumComponent(i, fluence=f) for i, f in fluences.items()])
    by_dose = _field(*[(i, f * SP.let_keV_um(i)) for i, f in fluences.items()])
    for model in (MMKM, SMK):
        a, b = model.alpha_beta(by_fluence), model.alpha_beta(by_dose)
        assert a.alpha == pytest.approx(b.alpha, rel=1e-12)
        assert a.beta == pytest.approx(b.beta, rel=1e-12)


# ---- binned components: sub-grid, not bin centre -------------------------

C_LO, C_HI = 4.0, 60.0


def _carbon_bin() -> RadiationField:
    centre = Ion(6, 12, math.sqrt(C_LO * C_HI))
    return RadiationField(
        [SpectrumComponent(centre, fluence=1.0e7, energy_lo_MeV_u=C_LO, energy_hi_MeV_u=C_HI)]
    )


def _dense_dose_average(
    quantity: Callable[[Ion], float], lo: float, hi: float, nodes: int
) -> float:
    """``int S(E) q(E) dE / int S(E) dE`` on a dense log grid (uniform fluence density)."""
    energies = np.geomspace(lo, hi, nodes)
    ions = [Ion(6, 12, float(e)) for e in energies]
    s = np.array([SP.let_keV_um(ion) for ion in ions])
    q = np.array([quantity(ion) for ion in ions])
    u = np.log(energies)
    return float(simpson(s * q * energies, x=u) / simpson(s * energies, x=u))


@pytest.fixture(scope="module")
def dense_moments() -> tuple[float, float, float]:
    """Dense-reference dose averages of ``(z*_1D, z_1D, z_n)`` over the carbon bin."""
    star = _dense_dose_average(lambda i: SMK.specific_energies(i).z_star_1D_Gy, C_LO, C_HI, 49)
    plain = _dense_dose_average(lambda i: SMK.specific_energies(i).z_1D_Gy, C_LO, C_HI, 49)
    nucleus = _dense_dose_average(lambda i: SMK.specific_energies(i).z_nucleus_Gy, C_LO, C_HI, 49)
    return star, plain, nucleus


def test_mmkm_binned_component_converges_to_the_dense_integral(
    dense_moments: tuple[float, float, float],
) -> None:
    z_star, _, _ = dense_moments
    reference = MMKM.alpha0 + MMKM.beta0 * z_star
    centre = MMKM.alpha_beta(Ion(6, 12, math.sqrt(C_LO * C_HI))).alpha
    assert abs(centre - reference) / reference > 0.05, "the bin must expose the covariance error"
    assert MMKM.alpha_beta(_carbon_bin()).alpha == pytest.approx(reference, rel=2e-3)


def test_smk_binned_component_converges_to_the_dense_integral(
    dense_moments: tuple[float, float, float],
) -> None:
    z_star, z_1D, z_n = dense_moments
    lq = SMK.alpha_beta(_carbon_bin())
    assert lq.alpha == pytest.approx(SMK.alpha0 + SMK.beta0 * z_star, rel=2e-3)
    assert lq.beta == pytest.approx(SMK.beta0 * z_star / z_1D, rel=2e-3)
    centre = SMK.alpha_beta(Ion(6, 12, math.sqrt(C_LO * C_HI)))
    assert abs(centre.beta - lq.beta) / lq.beta > 0.05
    expected = SMK.survival_from_specific_energies(
        2.0, z_star_1D_Gy=z_star, z_1D_Gy=z_1D, z_nucleus_Gy=z_n
    )
    assert math.log(SMK.survival(_carbon_bin(), 2.0)) == pytest.approx(
        math.log(float(expected)), rel=2e-3
    )


def test_sub_nodes_reach_the_moment_models() -> None:
    coarse = MMKM.alpha_beta(_carbon_bin(), sub_nodes=3).alpha
    fine = MMKM.alpha_beta(_carbon_bin()).alpha
    assert coarse != pytest.approx(fine, rel=1e-4)


def test_mcf_binned_component_converges_to_the_dense_integral() -> None:
    lo, hi = 8.0, 40.0
    alpha = _dense_dose_average(lambda i: MCF.alpha_beta(i).alpha, lo, hi, 129)
    root_beta = _dense_dose_average(lambda i: math.sqrt(MCF.alpha_beta(i).beta), lo, hi, 129)
    centre_ion = Ion(6, 12, math.sqrt(lo * hi))
    field = RadiationField(
        [SpectrumComponent(centre_ion, fluence=1.0e7, energy_lo_MeV_u=lo, energy_hi_MeV_u=hi)]
    )
    assert abs(MCF.alpha_beta(centre_ion).alpha - alpha) / alpha > 0.02
    assert MCF.alpha_beta(field).alpha == pytest.approx(alpha, rel=1e-4)
    assert MCF.alpha_beta(field).beta == pytest.approx(root_beta**2, rel=1e-4)


# ---- OSMK: the oxygen argument on the field route -------------------------

HYPOXIC = 1.0  # mmHg


@pytest.mark.parametrize("model", [OSMK21, OSMK23], ids=["OSMK2021", "OSMK2023"])
def test_osmk_po2_reaches_every_field_entry_point(model: Any) -> None:
    field = _field((LOW, 1.0), (HIGH, 2.0))
    assert model.alpha_beta(field, pO2_mmHg=HYPOXIC).alpha < model.alpha_beta(field).alpha
    assert model.survival(field, 3.0, pO2_mmHg=HYPOXIC) > model.survival(field, 3.0)
    d_hypoxic = model.dose_for_survival(field, 0.1, pO2_mmHg=HYPOXIC)
    d_aerobic = model.dose_for_survival(field, 0.1)
    assert d_hypoxic > d_aerobic
    assert model.rbe_at_survival(field, 0.1, pO2_mmHg=HYPOXIC) < model.rbe_at_survival(field, 0.1)
    assert model.rbe_at_dose(field, 2.0, pO2_mmHg=HYPOXIC) < model.rbe_at_dose(field, 2.0)
    assert model.oer_at_survival(field, HYPOXIC) == pytest.approx(d_hypoxic / d_aerobic, rel=1e-12)
    one = _field((LOW, 1.0))
    assert model.survival(one, 2.0, pO2_mmHg=HYPOXIC) == pytest.approx(
        model.survival(LOW, 2.0, pO2_mmHg=HYPOXIC), rel=1e-12
    )


def test_osmk_field_template_entry_and_validity_ceiling() -> None:
    field = _field((LOW, 1.0), (HIGH, 2.0))
    aerobic = OSMK21.alpha_beta(field)
    assert OSMK21._alpha_beta_field(field, sub_nodes=16, spacing="log") == aerobic
    ceiling = OSMK21.survival_valid_to_Gy(field, pO2_mmHg=HYPOXIC)
    assert 0.0 < ceiling < math.inf
    assert ceiling != pytest.approx(OSMK21.survival_valid_to_Gy(LOW, pO2_mmHg=HYPOXIC), rel=1e-3)
    assert SMK.survival_valid_to_Gy(_field((LOW, 1.0))) == pytest.approx(
        SMK.survival_valid_to_Gy(LOW), rel=1e-12
    )


def test_osmk2021_evaluates_r_at_the_fields_dose_mean_specific_energy() -> None:
    """2021 eqs. (21)-(24) feed eqs. (15)-(18): ``R`` sees the *mixed* ``z_d,D``."""
    doses = [1.0, 2.0]
    z = [OSMK21.specific_energies(ion) for ion in (LOW, HIGH)]
    z_1D = _mean([m.z_1D_Gy for m in z], doses)
    z_star = _mean([m.z_star_1D_Gy for m in z], doses)
    expected = OSMK21.alpha_beta_from_specific_energies_at(
        pO2_mmHg=HYPOXIC, z_star_1D_Gy=z_star, z_1D_Gy=z_1D
    )
    lq = OSMK21.alpha_beta(_field((LOW, 1.0), (HIGH, 2.0)), pO2_mmHg=HYPOXIC)
    assert lq.alpha == pytest.approx(expected.alpha, rel=1e-12)
    assert lq.beta == pytest.approx(expected.beta, rel=1e-12)
    # ... which is not the dose average of the per-ion alphas (R is nonlinear in z_d,D).
    per_ion = _mean([OSMK21.alpha_beta(ion, pO2_mmHg=HYPOXIC).alpha for ion in (LOW, HIGH)], doses)
    assert lq.alpha != pytest.approx(per_ion, rel=1e-3)


def test_osmk2023_averages_the_moments_rescored_at_the_hypoxic_site() -> None:
    """2023 eqs. (6)-(12): the event-by-event moments at ``(r_d', z_0')``, dose-averaged."""
    doses = [1.0, 2.0]
    z = [OSMK23.specific_energies_at(ion, HYPOXIC) for ion in (LOW, HIGH)]
    aerobic = OSMK23.specific_energies(LOW)
    assert z[0].z_1D_Gy != pytest.approx(aerobic.z_1D_Gy, rel=1e-2)  # the site did move
    expected = OSMK23.alpha_beta_from_specific_energies_at(
        pO2_mmHg=HYPOXIC,
        z_star_1D_Gy=_mean([m.z_star_1D_Gy for m in z], doses),
        z_1D_Gy=_mean([m.z_1D_Gy for m in z], doses),
    )
    lq = OSMK23.alpha_beta(_field((LOW, 1.0), (HIGH, 2.0)), pO2_mmHg=HYPOXIC)
    assert lq.alpha == pytest.approx(expected.alpha, rel=1e-12)
    assert lq.beta == pytest.approx(expected.beta, rel=1e-12)


def test_osmk_in_the_strict_aerobic_limit_is_smk_on_a_field() -> None:
    smk = StochasticMKM(alpha0_Gy_inv=OSMK21.alpha0, beta0_Gy2=OSMK21.beta0, **GEOMETRY)
    field = _field((LOW, 1.0), (PROTON, 2.0))
    assert OSMK21.survival(field, 3.0, pO2_mmHg=math.inf) == pytest.approx(
        smk.survival(field, 3.0), rel=1e-12
    )


def test_osmk2023_refuses_a_site_bound_engine_on_a_hypoxic_field() -> None:
    sp = default_stopping_power()
    engine = AmorphousTrackEngine(
        radial_dose=KieferChatterjeeRadialDose(stopping_power=sp),
        site=SphericalSite(diameter_um=0.58),
        stopping_power=sp,
    )
    model = OSMK2023.hsg_inaniwa2023(engine=engine)
    with pytest.raises(ValueError, match="bound to a fixed site size"):
        model.alpha_beta(_field((LOW, 1.0), (HIGH, 1.0)), pO2_mmHg=HYPOXIC)


# ---- IMK: the schedule argument on the field route ------------------------


def test_imk_schedule_reaches_every_field_entry_point() -> None:
    field = _field((LOW, 1.0), (HIGH, 2.0))
    schedule = DoseSchedule.continuous(4.0, duration_h=2.0)
    factor = IMK.time_factor(schedule)
    assert 0.0 < factor < 1.0
    acute, protracted = IMK.alpha_beta(field), IMK.alpha_beta(field, schedule=schedule)
    assert protracted.alpha == acute.alpha
    assert protracted.beta == pytest.approx(factor * IMK.beta0, rel=1e-14)
    assert IMK.survival(field, 4.0, schedule=schedule) > IMK.survival(field, 4.0)
    assert IMK.dose_for_survival(field, 0.1, schedule=schedule) > IMK.dose_for_survival(field, 0.1)
    assert IMK.rbe_at_survival(field, 0.1, schedule=schedule) < IMK.rbe_at_survival(field, 0.1)
    assert IMK.rbe_at_dose(field, 4.0, schedule=schedule) < IMK.rbe_at_dose(field, 4.0)


def test_imk_field_alpha_is_eq1_at_the_dose_averaged_z_star() -> None:
    z = [IMK.specific_energies(ion).z_star_1D_Gy for ion in (LOW, HIGH)]
    lq = IMK.alpha_beta(_field((LOW, 1.0), (HIGH, 3.0)))
    assert lq.alpha == pytest.approx(IMK.alpha0 + IMK.beta0 * _mean(z, [1.0, 3.0]), rel=1e-12)
    assert IMK.rbe_mn(lq) == pytest.approx(lq.alpha / IMK.reference().alpha_x, rel=1e-14)


# ---- SMK treatment axes on the field route --------------------------------


def test_smk_sato_moments_needs_a_real_spectrum_on_a_field_too() -> None:
    sato = StochasticMKM.hsg_inaniwa2018(domain_treatment="sato_moments")
    with pytest.raises(ValueError, match="frequency means"):
        sato.alpha_beta(_field((LOW, 1.0), (HIGH, 1.0)))


def test_smk_sato_moments_dose_averages_the_frequency_ratio() -> None:
    """``z*_d,F / z_d,F`` of ``d_mix(y)`` is the dose average of the per-ion ratios.

    Events of component ``i`` occur at a rate proportional to ``D_i / z_F,i``, so
    ``z*_F,mix / z_F,mix = sum_i D_i (z*_F,i / z_F,i) / sum_i D_i``.
    """
    sp = default_stopping_power()

    def engine(radius_um: float) -> AmorphousTrackEngine:
        return AmorphousTrackEngine(
            radial_dose=KieferChatterjeeRadialDose(stopping_power=sp),
            site=SphericalSite(diameter_um=2.0 * radius_um),
            stopping_power=sp,
        )

    sato = StochasticMKM(
        nucleus_radius_um=4.3,
        engine=engine(0.28),
        nucleus_engine=engine(4.3),
        domain_treatment="sato_moments",
    )
    z = [sato.specific_energies(ion) for ion in (LOW, HIGH)]
    doses = [1.0, 2.0]
    ratio = _mean([sato.z_star_F_Gy_ratio(m) for m in z], doses)
    z_star = _mean([m.z_star_1D_Gy for m in z], doses)
    lq = sato.alpha_beta(_field((LOW, 1.0), (HIGH, 2.0)))
    assert lq.alpha == pytest.approx(sato.alpha0 * ratio + sato.beta0 * z_star, rel=1e-12)
    assert ratio < 1.0


NUMERICAL = StochasticMKM.hsg_inaniwa2018(nucleus_treatment="numerical")


def test_smk_numerical_nucleus_route_on_degenerate_fields() -> None:
    one = _field((LOW, 1.3))
    split = _field((LOW, 0.5), (LOW, 0.5))
    for field in (one, split):
        assert NUMERICAL.survival(field, 2.0) == pytest.approx(
            NUMERICAL.survival(LOW, 2.0), rel=1e-12
        )
    assert NUMERICAL.dose_for_survival(one, 0.1) == pytest.approx(
        NUMERICAL.dose_for_survival(LOW, 0.1), rel=1e-9
    )
    assert NUMERICAL.survival_valid_to_Gy(one) == math.inf


def test_smk_numerical_nucleus_density_of_a_field_is_the_fluence_mixture() -> None:
    """Sato & Furusawa 2012 eq. (23): ``f_n,1 = int F_L(L) f_n,1(z_n; L) dL``."""
    field = _field((LOW, 1.0), (HIGH, 1.0))
    z, mass = NUMERICAL.nucleus_single_event_density(field)
    assert float(mass.sum()) == pytest.approx(1.0, rel=1e-12)
    means = []
    for ion in (LOW, HIGH):
        z_i, mass_i = NUMERICAL.nucleus_single_event_density(ion)
        means.append(float(np.sum(z_i * mass_i)))
    # equal doses -> event numbers proportional to 1 / LET
    events = [1.0 / SP.let_keV_um(LOW), 1.0 / SP.let_keV_um(HIGH)]
    assert float(np.sum(z * mass)) == pytest.approx(_mean(means, events), rel=2e-3)


def test_smk_numerical_nucleus_route_mixes_a_field() -> None:
    field = _field((LOW, 1.0), (HIGH, 1.0))
    s_field = NUMERICAL.survival(field, 3.0)
    assert NUMERICAL.survival(LOW, 3.0) != pytest.approx(s_field, rel=1e-2)
    assert 0.0 < s_field < 1.0
    d10 = NUMERICAL.dose_for_survival(field, 0.1)
    assert NUMERICAL.survival(field, d10) == pytest.approx(0.1, rel=1e-6)
    # Where eq. (24) is a controlled expansion, the two nucleus treatments agree on
    # the LQ core by construction and stay close on the curve.
    assert s_field == pytest.approx(SMK.survival(field, 3.0), rel=0.2)
