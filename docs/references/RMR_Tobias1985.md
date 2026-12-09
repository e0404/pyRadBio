# RMR: the repair-misrepair model (Tobias 1985, doi:10.2307/3583515)

- **Tobias (1985)**, *The Repair-Misrepair Model in Radiobiology: Comparison to
  Other Models*, Radiat. Res. **104**(2s):S77-S95 (Suppl. 8),
  **doi:10.2307/3583515** (Crossref also carries a duplicate record,
  10.2307/3576635; prefer the supplement one). Read from the PDF.
- The original formulation is Tobias, Blakely, Ngo & Yang 1980 (in *Radiation
  Biology and Cancer Research*, Raven Press), not held here.

Implemented in `pyradbio/models/rmr/model.py` (`RMRModel`); tests
`tests/models/test_rmr.py`; the RMF limit in `tests/models/test_rmf_limits.py`.

## One-paragraph idea

Radiation produces "uncommitted" `U` lesions, linear in dose. Their fate is decided
later by repair: first-order self-repair at rate `lambda` (correct with probability
`phi`, "eurepair"; otherwise lethal misrepair) and second-order pairwise repair at
rate `kappa`, which is a misrepair (lethal, or viable with probability `psi`).
Lesions are Poisson-distributed among cells, so survival is the probability of no
lethal event. The shoulder comes from the pairwise channel, the initial slope from
imperfect fidelity or insufficient repair time.

## Inputs

| symbol | meaning | unit | source |
|---|---|---|---|
| `delta` | lesion yield (`U_0 = delta D`, or `sigma F`) | Gy^-1 cell^-1 | eq. 1 |
| `lambda` | linear self-repair rate | 1/time | eq. 2 |
| `kappa` | quadratic (pairwise) repair rate | 1/(time lesion) | eq. 2 |
| `eps = lambda/kappa` | repair ratio | lesions | text after eq. 2 |
| `t`, `T = 1 - e^{-lambda t}` | repair time, time-saturation term | | text after eq. 2 |
| `phi` | fidelity of linear repair | | eq. 8, assumption (a) |
| `mu = phi eps` | eurepair ratio | | eq. 8 |
| `psi` | viable fraction of quadratic misrepairs | | eq. 10 |

The code uses hours for the rates (`*_per_h`); Fig. 3 quotes them per minute.

## Core equations (numbered as in the paper)

```
(1)  U_0 = sigma F = delta D
(2)  dU/dt = -lambda U - kappa U^2                       (acute dose at t = 0)
(3)  U(t) = U_0 e^{-lambda t} / (1 + U_0 T / eps)
(4)  R_L(t) = int lambda U dt = eps ln(1 + U_0 T / eps),   R_Q(t) = int kappa U^2 dt  [printed: lambda, see defects]
(5)  U_0 = U(t) + R_L(t) + R_Q(t)
(6)  R_Q(inf) = U_0 - R_L(inf)                           (all quadratic repairs lethal)
(7)  S = e^{-delta D} {1 + delta D / eps}^eps            (phi = 1, T = 1)
(8)  S_phi = e^{-delta D} {1 + delta phi T D / mu}^mu,   mu = phi eps
(9)  (dS/dD)_{D->0} = -delta (1 - phi T)
(10) S_psi = exp{-delta D + psi (delta D - U(t))} {1 + (phi - psi) delta T D / mu}^mu,  mu = (phi - psi) eps
(11) P(vm) = (S_psi - S_phi) / S_psi                     (not implemented)
(12)-(15) two-modality / split-dose memory              (not implemented)
Table I (RMR column, T = 1):  alpha = delta (1 - phi),  beta = delta^2 phi^2 / (2 eps) [read eps as mu],
                              gamma = delta^3 phi^3 / (3 eps^2) [same]
```

`-ln S` of eq. (10) is the Poisson mean of the lethal tally
`U_0 - phi R_L - psi R_Q`: every lesion not correctly self-repaired and not a viable
quadratic misrepair counts, including those still unrepaired at `t`. The code
evaluates exactly that (`RMRModel.log_kill`), which is eq. (10) term by term.

The low-dose series of eq. (10) at `T = 1` gives `alpha = delta (1 - phi)` (independent
of `psi`: "the viable misrepairs do not change the initial slope") and
`beta = (phi - psi) delta^2 / (2 eps)`. `RMRModel.alpha_beta()` returns these and raises
for `psi > phi`, where the `D^2` coefficient is negative.

## Parameters

None ship. The paper prints two fitted sets only in figure captions:

- Fig. 3 (EAT cells, Iliakis data, X rays): `delta = 1.6 Gy^-1`,
  `lambda = 0.022 min^-1`, `Phi = 0.89`, `kappa = 0.00079 min^-1`, `mu = 25`.
  Internally consistent: `phi lambda/kappa = 24.8`, which rounds to the printed 25
  (golden test).
- Fig. 4 (C3H10T1/2, T. Yang, private communication): `delta = 2.058 Gy^-1`,
  `lambda = 0.01 min^-1`, `kappa = 0.00045 min^-1`, `Phi = 0.95`, `psi = 0.25`.

Both are fits to digitized data from other papers, so they are not offered as
presets.

## Known limits / failure modes

- **No radiation quality.** For `sigma` in eq. 1 the paper says only: "The cross
  section depends on linear energy transfer, L, the detailed geometrical
  distribution of energy transfer events (track structure), and the physical state
  and the chemical composition of the cell medium"; no form is given. `RMRModel` is therefore not a `BiophysicalModel`
  (`capabilities`: no ion route, no mixed field, not LQ-exact).
- **Acute dose only.** Eq. (2) is solved for a single dose at `t = 0`. The paper
  refers to RMR survival "for the case when radiation is delivered continuously"
  (its ref. 28) but does not print it.
- At high dose `-ln S` becomes linear with slope `delta (1 - psi)` (derived from
  eq. 10; tested), unlike the LQ model; Tobias notes the RMR "continues to decline,
  albeit not as rapidly as the linear-quadratic models".

## Golden values for tests

- Fig. 3 caption: `mu = phi lambda/kappa` rounds to the printed `25`
  (`tests/models/test_rmr.py::TestLinearQuadratic::test_fig3_caption_eurepair_ratio`).
- Everything else is tested structurally: eq. (3) and (4) against numerical
  integration of eq. (2), eqs. (7), (8), (10) verbatim, eq. (10) against the lethal
  tally of the integrated eq. (2), eq. (9) against a numerical derivative, Table I
  against a fit of `-ln S` at small dose.

## Implementation notes / gotchas

- **Printed defect 1, eq. (4):** `R_Q(t) = int lambda U^2 dt` is printed; eq. (5) only
  balances with `kappa`. Tested.
- **Printed defect 2, Table I:** the `beta` and `gamma` entries of the RMR column carry
  `epsilon`, but the series of eq. (8) gives `delta^2 phi^2/(2 mu)` and
  `delta^3 phi^3/(3 mu^2)`, i.e. `epsilon` must be read as the eurepair ratio
  `mu = phi epsilon` (equivalently `beta = phi delta^2/(2 epsilon)`). The table is
  correct only for `phi = 1`. Tested in both directions.
- **Printed defect 3, eqs. (12a)-(12b):** the linear terms carry `+lambda U_i`; the sum
  only reproduces eq. (12c) with `-lambda U_i`. Not implemented, recorded only.
- **Relation to RMF.** Carlson et al. 2008 (doi:10.1667/RR1046.1) state that RMF
  reduces to RMR for `lambda_F = 0`, `f_R = 1` and negligible intratrack binary
  misrepair. The dictionary is `delta = Sigma`, `lambda = lambda_R`, `kappa = eta`,
  `1 - phi = theta = (1 - a) phi_Carlson`, `psi = 1 - gamma`. With it, RMF's eqs.
  (9)-(10) give Table I's `alpha` and `beta`, and RMF's exact acute solution is eq.
  (10) at `T = 1`; `tests/models/test_rmf_limits.py` checks both and the kinetics.
  Carlson's limit statement does not require `gamma = 1`: Tobias's `psi` is
  Carlson's `1 - gamma`.
- Notation clash: Tobias's `kappa` is a rate; Carlson's `kappa` is the lumped
  `(eta/lambda)(gamma - theta)`. Tobias's `gamma` (Table I) is a cubic coefficient,
  Carlson's `gamma` a lethal-exchange fraction.
