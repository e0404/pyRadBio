# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # RMR and LPL: survival from repair kinetics
#
# Two kinetic models that came before RMF and that RMF contains as limits:
#
# - **RMR**, the repair-misrepair model — Tobias (1985), Radiat. Res.
#   **104**:S77, [doi:10.2307/3583515](https://doi.org/10.2307/3583515). One
#   class of uncommitted lesion $U$, removed by linear self-repair (rate
#   $\lambda$, correct with probability $\phi$) and by pairwise quadratic
#   misrepair (rate $\kappa$):
#   $\mathrm{d}U/\mathrm{d}t = -\lambda U - \kappa U^2$.
# - **LPL**, the lethal-potentially lethal model — Curtis (1986), Radiat. Res.
#   **106**:252, [doi:10.2307/3576798](https://doi.org/10.2307/3576798). Two
#   classes: lethal lesions ($\eta_L$ per Gy) and potentially lethal ones
#   ($\eta_{PL}$ per Gy), which are repaired (rate $\epsilon_{PL}$) or pair up
#   into lethal lesions (rate $\epsilon_{2PL}$). Curtis solves it for any
#   constant dose rate.
#
# Neither model has a radiation-quality input: each describes the dose response
# of **one** radiation quality, so there is no ion and no stopping power here.
# Neither is a linear-quadratic model either; `alpha_beta()` returns the
# low-dose series of the survival curve.
#
# **The parameters below are illustrative**, chosen for this example to give
# curves in a familiar range. They are not a fit to any cell line, and pyRadBio
# ships no RMR or LPL preset. See `docs/references/RMR_Tobias1985.md` and
# `docs/references/LPL_Curtis1986.md`.

# %%
import math

import matplotlib.pyplot as plt
import numpy as np

from pyradbio.models.lpl import LPLModel
from pyradbio.models.rmf import RMFKinetics
from pyradbio.models.rmr import RMRModel
from pyradbio.plotting import figures_dir, save_figure

FIGURES = figures_dir(globals().get("__file__"))

# Illustrative parameters (see above): lesions per Gy per cell, rates per hour.
RMR = RMRModel(
    lesion_yield_per_Gy=1.5,  # delta
    linear_repair_rate_per_h=0.7,  # lambda
    quadratic_repair_rate_per_h=0.05,  # kappa
    fidelity=0.92,  # phi
)
LPL = LPLModel(
    lethal_yield_per_Gy=0.15,  # eta_L
    potentially_lethal_yield_per_Gy=0.7,  # eta_PL
    repair_rate_per_h=0.5,  # eps_PL
    binary_misrepair_rate_per_h=0.05,  # eps_2PL
)

DOSES = np.linspace(0.0, 16.0, 161)  # Gy
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#1a1a19", "#8a897f"


def hours(t: float) -> str:
    return r"$\infty$" if math.isinf(t) else f"{t:g} h"


# %% [markdown]
# ## Repair time and dose rate
#
# **Panel 1 (RMR).** The time available for repair after an acute dose sets the
# curve. With no time, every lesion stays uncommitted and counts as lethal:
# survival is the exponential $e^{-\delta D}$. As the time grows, linear repair
# removes lesions and the shoulder appears; the quadratic misrepair that
# competes with it bends the curve at high dose.
#
# **Panel 2 (LPL).** The same parameters at four dose rates, with complete
# repair afterwards. At a low dose rate potentially lethal lesions are repaired
# before they can meet, and survival tends to $e^{-\eta_L D}$ (Curtis eq. 15).
# An acute dose gives eq. (16), whose final slope is $\eta_L + \eta_{PL}$
# (eq. 24).
#
# **Panel 3 (LPL).** For a protracted exposure the low-dose $\beta$ of eq. (23)
# is the acute one times the Lea-Catcheside factor $G(T)$ at the repair rate
# $\epsilon_{PL}$, the same function `pyradbio.core.protraction` evaluates.
#
# **Panel 4.** Carlson et al. (2008,
# [doi:10.1667/RR1046.1](https://doi.org/10.1667/RR1046.1)) state the limits in
# which RMF reduces to each model. `RMFKinetics` holds Carlson's rate constants;
# with intratrack pairing switched off ($z_F = 0$) and the constants mapped as
# below, its exact acute solution lands on both curves.

# %%
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))


def finish(ax, xlabel, ylabel, title, **legend):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5)
    ax.legend(**({"fontsize": 8, "frameon": False} | legend))
    ax.grid(alpha=0.25)


ax = axes[0, 0]
repair_times = (0.0, 0.5, 2.0, math.inf)
shades = plt.cm.Blues(np.linspace(0.4, 0.95, len(repair_times)))
for t_r, shade in zip(repair_times, shades, strict=True):
    survival = [RMR.survival(float(d), repair_time_h=t_r) for d in DOSES]
    ax.semilogy(DOSES, survival, color=shade, lw=2, label=f"repair time {hours(t_r)}")
ax.set_ylim(1e-6, 1.5)
finish(ax, "dose [Gy]", "surviving fraction", "1. RMR: time for repair after an acute dose")

ax = axes[0, 1]
dose_rates = (math.inf, 10.0, 1.0, 0.1)  # Gy/h
shades = plt.cm.Oranges(np.linspace(0.95, 0.4, len(dose_rates)))
for rate, shade in zip(dose_rates, shades, strict=True):
    survival = [LPL.survival(float(d), dose_rate_Gy_per_h=rate) for d in DOSES]
    label = "acute" if math.isinf(rate) else f"{rate:g} Gy/h"
    ax.semilogy(DOSES, survival, color=shade, lw=2, label=label)
limit = np.exp(-LPL.lethal_yield_per_Gy * DOSES)
ax.semilogy(DOSES, limit, color=MUTED, ls="--", lw=1.2, label=r"$e^{-\eta_L D}$ (eq. 15)")
ax.set_ylim(1e-6, 1.5)
finish(ax, "dose [Gy]", "surviving fraction", "2. LPL: dose rate, complete repair afterwards")
threshold = LPL.low_dose_rate_threshold_Gy_per_h
ax.text(
    0.03,
    0.05,
    f"low-dose-rate threshold: {threshold:.2f} Gy/h",
    transform=ax.transAxes,
    fontsize=8,
    color=INK,
)

ax = axes[1, 0]
durations = np.logspace(-2, 2, 120)  # h
beta_acute = LPL.alpha_beta().beta
ratio = [LPL.alpha_beta(duration_h=float(t)).beta / beta_acute for t in durations]
ax.semilogx(durations, ratio, color=ORANGE, lw=2, label=r"$\beta(T)/\beta_{\rm acute} = G(T)$")
half_time = math.log(2.0) / LPL.repair_rate_per_h
ax.axvline(half_time, color=MUTED, ls=":", lw=1.2, label=f"repair half-time {half_time:.2f} h")
ax.set_ylim(0.0, 1.05)
finish(
    ax,
    "exposure duration $T$ [h]",
    r"low-dose $\beta$ relative to an acute dose",
    "3. LPL eq. (23): protraction lowers the quadratic term",
)

# RMF in the RMR limit: no fixation, every DSB rejoinable, and Tobias's fidelity
# and viable misrepair mapped onto Carlson's probabilities (phi_T = 1 - (1-a) phi,
# gamma = 1 - psi).
MISREPAIR = 0.4  # Carlson's (1 - a); any value works, only (1 - a) phi matters
rmf_as_rmr = RMFKinetics(
    repair_rate_per_h=RMR.linear_repair_rate_per_h,
    binary_misrepair_rate_per_h=RMR.quadratic_repair_rate_per_h,
    misrepair_probability=MISREPAIR,
    lethal_misrepair_probability=(1.0 - RMR.fidelity) / MISREPAIR,
    lethal_exchange_fraction=1.0 - RMR.viable_misrepair,
)
# RMF in the LPL limit: no lethal single-DSB misrepair, every exchange lethal,
# and the unrejoinable DSBs playing the lethal lesions.
sigma = LPL.lethal_yield_per_Gy + LPL.potentially_lethal_yield_per_Gy
rmf_as_lpl = RMFKinetics(
    repair_rate_per_h=LPL.repair_rate_per_h,
    binary_misrepair_rate_per_h=LPL.binary_misrepair_rate_per_h,
    misrepair_probability=MISREPAIR,
    lethal_misrepair_probability=0.0,
    lethal_exchange_fraction=1.0,
    rejoinable_fraction=LPL.potentially_lethal_yield_per_Gy / sigma,
)

ax = axes[1, 1]
marks = DOSES[::16]
ax.semilogy(DOSES, [RMR.survival(float(d)) for d in DOSES], color=BLUE, lw=2, label="RMR")
ax.semilogy(DOSES, [LPL.survival(float(d)) for d in DOSES], color=ORANGE, lw=2, label="LPL")
for kinetics, yield_per_Gy, label in (
    (rmf_as_rmr, RMR.lesion_yield_per_Gy, "RMF kinetics, RMR limit"),
    (rmf_as_lpl, sigma, "RMF kinetics, LPL limit"),
):
    log_kill = [
        kinetics.log_kill_acute(float(d), dsb_per_Gy=yield_per_Gy, z_F_Gy=0.0) for d in marks
    ]
    marker = "o" if "RMR" in label else "s"
    ax.semilogy(marks, np.exp(-np.array(log_kill)), marker, color=INK, mfc="none", label=label)
ax.set_ylim(1e-6, 1.5)
finish(
    ax, "dose [Gy]", "surviving fraction", "4. RMF reduces to both (acute dose, complete repair)"
)

fig.suptitle(
    "Repair kinetics: RMR (Tobias 1985, doi:10.2307/3583515) and LPL "
    "(Curtis 1986, doi:10.2307/3576798) — illustrative parameters",
    fontsize=11.5,
)
fig.tight_layout(rect=(0, 0, 1, 0.97))
save_figure(fig, "rmr_lpl_repair_kinetics.png", directory=FIGURES, dpi=140)

# %% [markdown]
# ## The low-dose LQ coefficients
#
# Both models give a linear-quadratic curve only as a low-dose series. For LPL
# the series holds well below `lq_dose_limit_Gy()` (after eq. 19); at real doses
# use `survival()`.

# %%
rmr_lq = RMR.alpha_beta()
lpl_lq = LPL.alpha_beta()
print(f"RMR  alpha = {rmr_lq.alpha:.3f} Gy^-1   beta = {rmr_lq.beta:.4f} Gy^-2   (Table I)")
print(f"LPL  alpha = {lpl_lq.alpha:.3f} Gy^-1   beta = {lpl_lq.beta:.4f} Gy^-2   (eqs. 20-21)")
print(f"LPL  LQ series valid well below {LPL.lq_dose_limit_Gy():.1f} Gy\n")

print(f"{'dose [Gy]':>9} {'RMR':>10} {'RMF->RMR':>10} {'LPL':>10} {'RMF->LPL':>10}")
for dose in (1.0, 4.0, 10.0):
    as_rmr = rmf_as_rmr.log_kill_acute(dose, dsb_per_Gy=RMR.lesion_yield_per_Gy, z_F_Gy=0.0)
    as_lpl = rmf_as_lpl.log_kill_acute(dose, dsb_per_Gy=sigma, z_F_Gy=0.0)
    print(
        f"{dose:>9.1f} {RMR.survival(dose):>10.3e} {math.exp(-as_rmr):>10.3e} "
        f"{LPL.survival(dose):>10.3e} {math.exp(-as_lpl):>10.3e}"
    )
