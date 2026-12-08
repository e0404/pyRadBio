# LPL: the lethal-potentially lethal model (Curtis 1986, doi:10.2307/3576798)

- **Curtis (1986)**, *Lethal and Potentially Lethal Lesions Induced by Radiation --
  A Unified Repair Model*, Radiat. Res. **106**(2):252-270,
  **doi:10.2307/3576798**. Read from the PDF.
- **Erratum**: Radiat. Res. **119**(3):584 (1989), **doi:10.2307/3577534**.
  Read from the PDF (one page).

Implemented in `pyradbio/models/lpl/model.py` (`LPLModel`, `LPLLesions`); tests
`tests/models/test_lpl.py`; the RMF limit in `tests/models/test_rmf_limits.py`.

## The 1989 erratum: what it says and what follows

The erratum's whole text: "Because of the typographical construction used,
several of the equations in the paper are ambiguous. The following equations
present the correct typographical construction and should clear up any
ambiguity." It then re-typesets eqs. (8), (9), (12), (17), (24), (38), (43) with
built-up fractions, and the first equation of footnote 2 as the binomial
coefficient `(n_i choose 2) = n_i (n_i - 1)/2`.

- **It changes no equation and no number.** Eqs. (1)-(2), the parameter values,
  the figures and eq. (37) are not mentioned.
- **Our reading of the 1986 layout was the erratum's.** Its eqs. (8), (9), (12),
  (17) and (24) are the forms in the block below;
  `tests/models/test_lpl.py::TestErratum1989` writes them out term by term from
  the erratum and compares them with `LPLModel` (agreement to 1e-12). Eq. (24)
  is tested as the derivative of eq. (17) at finite dose, i.e. the bracket before
  the limit.
- **Independent of the erratum**, every closed form used (eqs. 3, 4, 5, 8, 9,
  12-16, 20, 21, 23 and the dose-rate thresholds) is checked against numerical
  integration of the paper's own ODEs, eqs. (1)-(2) and (6)-(7), or against the
  full eq. (13).
- **Eq. (37) stays a printed defect.** It prints
  `sigma_L = sigma_0[1 - (1 - P_{>=2})]` without the exponent `n` that eq. (36)
  and the right-hand side of eq. (37) carry, and the erratum does not correct it.
  The erratum's eqs. (38) and (43) belong to the same track-segment section
  (eqs. 31-43), which is not implemented.
- **No parameter set ships yet.** The erratum is no longer a reason: the C3H10T1/2
  set (`eta_L = 1/7.32`, `eta_PL = 0.6`, `eps = 9.0`, `eps_PL = 0.5 h^-1`), the
  Ehrlich ascites set (`eta_L = 0.2`, `eta_PL = 1.1`, `eps = 10`, `eps_PL = 0.5`)
  and the cross-section constants (`sigma_0 = 45 um^2`, `n = 12`, `F_PL`, `k_0`)
  stand as printed in 1986. Bundling the two cell sets as presets is open work
  (ROADMAP). `TestInterface::test_no_paper_parameter_set_ships` records the
  current state.
- `tests/models/test_lpl.py::TestCurtisArithmetic` uses the C3H10T1/2 numbers
  **in tests only**, to check that the paper's printed consequences follow from
  its printed inputs (`eta_L = 0.1366`, the low-dose-rate threshold 3.75 Gy/h, the
  LQ limit 22.5 Gy, `beta = 0.02 Gy^-2`). They all do. Not goldens.

## One-paragraph idea

Two lesion classes are created at rates proportional to the dose rate: lethal
(irreparable) ones and potentially lethal ones. A potentially lethal lesion is
either repaired correctly (first order, `eps_PL`), or meets another one and forms a
lethal lesion (binary misrepair, second order, `eps_2PL`), or is fixed when the
available repair time `t_r` runs out (e.g. by plating or a repair inhibitor).
Lethal lesions are Poisson-distributed. Sublethal-damage repair and the slow
component of potentially-lethal-damage repair are the same process here.

## Inputs

| symbol | meaning | unit | source |
|---|---|---|---|
| `eta_L` | lethal lesions per Gy | Gy^-1 cell^-1 | assumption (iv) |
| `eta_PL` | potentially lethal lesions per Gy | Gy^-1 cell^-1 | assumption (iv) |
| `eps_PL` | correct-repair rate | h^-1 | assumption (i) |
| `eps_2PL` | binary misrepair rate | h^-1 (per lesion) | assumption (i) |
| `eps = eps_PL/eps_2PL` | | lesions | after eq. (5) |
| `Ddot`, `T = D/Ddot` | dose rate, exposure time | Gy/h, h | |
| `t_r` | repair time after exposure | h | eq. (9) |

## Core equations (numbered as in the paper)

```
(1)  dn_PL/dt = eta_PL Ddot - eps_PL n_PL - eps_2PL n_PL^2
(2)  dn_L/dt  = eta_L Ddot + eps_2PL n_PL^2
(3)  n_PL(t) = 2 eta_PL Ddot (1 - e^{-eps_0 t}) / [eps_0 + eps_PL + (eps_0 - eps_PL) e^{-eps_0 t}]
(4)  eps_0 = (eps_PL^2 + 4 eps_2PL eta_PL Ddot)^{1/2}
(5)  n_L(t) = eta_L D + eps ln[2 eps_0/(eps_0 + eps_PL + (eps_0 - eps_PL) e^{-eps_0 t})]
              + (eps_0 - eps_PL)^2 t/(4 eps_2PL) - n_PL(t)
(6)-(7) eqs. (1)-(2) without source terms, after the exposure
(8)  n_PL(t) = N_PL e^{-eps_PL t_r} / [1 + N_PL/eps (1 - e^{-eps_PL t_r})]
(9)  n_L(t) = N_L + N_PL (1 + N_PL/eps)(1 - e^{-eps_PL t_r}) / [1 + N_PL/eps (1 - e^{-eps_PL t_r})]
              - eps ln[1 + N_PL/eps (1 - e^{-eps_PL t_r})]
(10) n_TOT = n_L + n_PL at T + t_r          (leftover PL lesions are fixed)
(11) S = exp(-n_TOT)
(12)-(13) S = e^{-N_TOT} [1 + N_PL/eps (1 - e^{-eps_PL t_r})]^eps
(14) t_r -> inf (delayed plating)
     low-dose-rate condition  Ddot << eps_PL^2/(2 eta_PL eps_2PL)  ->  (15) S = e^{-eta_L D}
     high-dose-rate condition Ddot >> eps_PL^2/(4 eta_PL eps_2PL), T << 2/eps_0  ->
(16) S = e^{-(eta_L + eta_PL) D} [1 + eta_PL D/eps (1 - e^{-eps_PL t_r})]^eps
(17)-(19) series of (16); valid for D << 3 eps / [2 eta_PL (1 - e^{-eps_PL t_r})]
(20) alpha = eta_L + eta_PL e^{-eps_PL t_r}
(21) beta  = eta_PL^2 (1 - e^{-eps_PL t_r})^2 / (2 eps)
(22) n_L(t_r), eqs. (1)/(6) without the n_PL^2 term (low dose, small eps_2PL)
(23) n_TOT = eta_L D + (eta_PL^2 D^2/(2 eps)) G(T),  G(T) = 2(eps_PL T + e^{-eps_PL T} - 1)/(eps_PL T)^2
(24) lim_{D->inf} d(-ln S)/dD = eta_L + eta_PL
(25)-(29) split dose; (30) hypertonic class; (31)-(43) track-segment cross sections
```

## Parameters & default values

None yet. See the erratum section.

## Known limits / failure modes

- **No radiation quality.** The track-segment section (eqs. 31-43) would map
  `z*^2/beta^2` to `eta_L`, `eta_PL` through cross sections, but it needs fitted
  constants and contains the eq. (37) misprint, so it is not implemented and
  `LPLModel` is not a `BiophysicalModel` (`capabilities`: no ion route, no mixed
  field, not LQ-exact).
- Quiescent (plateau-phase) cells only: "Cells moving through the cell cycle
  present problems that within the context of the present model have not been
  solved."
- Dose rates must stay below ~10^3 Gy/s (intertrack physical/chemical overlap).
- Not implemented: split doses (eqs. 25-29, the composition rule is clear but not
  needed), the hypertonic class (eq. 30), cross sections (31-43).
- Eq. (22)/(23) counts only lethal lesions, so it is a survival statement only for
  `t_r -> inf`; `LPLModel.alpha_beta(duration_h > 0)` therefore raises for a finite
  `repair_time_h`.

## Golden values for tests

None (no parameter set ships). Structural tests only: the erratum's eqs. (8),
(9), (12), (17), (24) verbatim; eqs. (3), (5) against eqs. (1)-(2)
integrated; eqs. (8), (9) against (6)-(7); eq. (13) = eqs. (10)-(11); eq. (16)
verbatim; eq. (15) and (24) as limits; eqs. (20)-(21) against a fit of `-ln S`;
eq. (23)'s `G(T)` against `core.protraction.lea_catcheside_g` and as the low-dose
limit of eq. (13).

## Implementation notes / gotchas

- **Eq. (23) is the Lea-Catcheside factor** for one continuous block at the repair
  rate `eps_PL`, the same function `core/protraction.py` evaluates (Thames 1985
  eq. 8). `LPLModel.alpha_beta(duration_h=...)` calls it rather than re-coding it.
- `eps_0 - eps_PL` is evaluated as `4 eps_2PL eta_PL Ddot/(eps_0 + eps_PL)` to avoid
  cancellation at low dose rate.
- Footnote 2 (first equation as corrected by the erratum): the quadratic terms
  come from pairwise interaction `n(n-1)/2` with a
  Poisson distribution, `<n(n-1)> = <n>^2`, which is why eq. (1) carries `n_PL^2`.
  Note that Curtis absorbs the 1/2 into `eps_2PL` and lets one interaction remove as
  many PL lesions as it creates lethal ones (same as Carlson with `gamma = 1`).
- **Relation to RMF.** Carlson et al. 2008 state that RMF reduces to LPL when
  intratrack binary misrepair is negligible, `phi = 0`, `lambda_F = 0` and
  `gamma = 1`. Dictionary: `eta_L = (1 - f_R) Sigma`, `eta_PL = f_R Sigma`,
  `eps_PL = lambda_R`, `eps_2PL = eta`. RMF's eqs. (9)-(10) then give eqs. (20)-(21)
  at `t_r -> inf`, RMF's exact acute solution is eq. (16) at `t_r -> inf`, and RMF's
  eqs. (7)-(8) integrated through a constant-rate exposure and a finite repair
  time give eq. (13) (`tests/models/test_rmf_limits.py`).
- Tobias 1985 Table I lists LPL's `alpha`, `beta` (as eqs. 20-21) and a cubic term
  `eta_PL^3 (1 - e^{-eps_PL t_r})^3/(3 eps^2)`, consistent with the series of eq. (17).
