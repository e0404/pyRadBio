# LEM IV: open and ambiguous model choices

A register of every place where pyRadBio's LEM IV (`pyradbio/models/lem/lem4.py`)
had to *choose* something the source papers do not pin down, plus the scientific
residuals that are still open. It says plainly which defaults are principled,
which are conventions and which are fudges.

Companion documents: `LEM_IV_Elsasser2010.md` (primary paper, Fig. 4
reconstruction), `LEM_IV_Friedrich2012.md` (Figs. 3-4, the `beta_I` record, the
registration defect).

## How to read this

Each entry says what the choice is, what the papers say, what we do, and what
would settle it.

- **[FREE]** a number with no paper basis. We picked it; it changes results.
- **[FORK]** two or more defensible readings of one published prescription that
  give measurably different answers.
- **[DEFECT]** a known-wrong implementation detail deliberately left unfixed, with
  the reason.
- **[FIXED]** / **[RETIRED]** a former defect or free parameter that is closed; the
  entry keeps its number and records the evidence.

**Several entries interact, and some of the agreement in the shipped
reconstructions comes from compensating errors.** Do not tune one in isolation
and read the RBE as confirmation (see "Why RMS cannot pick the engine").

---

## 1. Free parameters (no paper basis)

### 1.1 [DELETED] The 0.95 cluster-index cap -- formerly `legacy_trip98_cluster_index_cap`

**Papers:** Elsasser 2010, Friedrich 2012 and Pfuhl all state `choose D_eq such
that C_gamma(D_eq) = C_I`, unbounded. No cap appears anywhere.

**Was:** a clip of the mean-field `C_I` at 0.95, by its own code comment "the
highest cap that removes the artefact for the TRiP98 carbon curves" -- tuned on
the data it was then scored against. Its stated rationale (the inversion is
ill-conditioned near `C_I -> 1`) does not survive measurement:
`d(log D_eq)/d(log(1 - C_I))` is 0.27 at the cap and *falls* to 0.03 deep in
overkill. The three published-figure goldens (Friedrich Fig. 3, Elsasser Fig. 4a
and 4b), the validation script and one example pinned it, because uncapped the
centred lattice of entry 3.1 grew a spurious local RBE maximum at ~430-440 keV/um.

**Now:** deleted. With the lattice phase marginalised (entry 3.1) the
unclustered fraction never collapses, the bump is gone, and the same goldens hold
at their unchanged tolerances on the uncapped default (numbers in entry 3.1). The
cap stood in for the phase average: over 1-2.3 MeV/u carbon (V79) the capped
centred `RBE_alpha` and the uncapped marginalised one differ by -4% to +4%.

**Deleted, not kept as an opt-in:** the field and `pyradbio table
--cluster-index-cap` are gone, so tables computed under the cap are reproducible
only with a release that still has it (0.1.1 or earlier).
`lattice_registration="centred"` stays, uncapped, to show the artefact. Marginalised,
the cap would have bound only below ~1 MeV/u carbon (`C_I` 0.953 at 1 MeV/u) and had
no justification there either.

### 1.2 [FREE] The LQ fit window -- `_LOCALDOSE_DOSE_FRACTIONS`

**Papers:** neither Friedrich 2012 nor TRiP98 states the dose range of the fit
that turns a simulated survival curve into `alpha_I`/`beta_I`. Marked
`# UNVERIFIED` in the source.

**Us:** 0.05-0.85 x `D_t` (12 fractions). The previous absolute window
(0.4-3.0 Gy) had no basis either: it misread a Friedrich 2012 sentence about the
single-particle approximation as a fit protocol, and its "insensitive to the
window" check was made at LET 70, where `beta` has already collapsed.

**Choice of ceiling.** Refitting the *same* simulated points per window, RMS of
`ln(ours/paper)` over LET 34-67: 0.312 (0.05-0.32 `D_t`), 0.161 (0.05-0.63),
**0.096** (0.05-0.85), 0.099 (0.10-0.85), 0.109 (0.20-0.63). Over the wider LET
13-70 under `mean effect` (entry 2.1, the convention that reproduces the panel):

| ceiling / `D_t` | 0.70 | 0.75 | 0.80 | **0.85** | 0.90 | 0.95 | 1.00 | 1.10 |
|---|---|---|---|---|---|---|---|---|
| RMS `ln(beta)` LET 13-50 | 0.080 | 0.062 | 0.044 | **0.025** | **0.007** | 0.015 | 0.035 | 0.074 |
| RMS `ln(beta)` LET 13-70 | 0.123 | 0.106 | 0.090 | **0.076** | 0.065 | **0.060** | 0.062 | 0.082 |

The wide-range optimum is ~0.90-0.95; **the default stays 0.85** (re-tuning a
free parameter on its own target, for a residual bounded at +0.6% of `RBE_10`,
buys nothing). The neighbourhood is flat, and the ceiling that reproduces the
paper's `beta` exactly, 8.15-8.77 Gy (0.86-0.92 `D_t`) over LET 17.5-55, brackets
0.85.

**What the window is worth** (Fig. 4 cell):

| | old (0.4-3.0 Gy) | this (0.05-0.85 `D_t`) |
|---|---|---|
| `beta` ratio to Fig. 4, LET 40 / 50 / 55 | 1.23 / 1.52 / 1.44 | 1.04 / 1.03 / 1.02 |
| our `beta_I` peak | LET 45 @ 0.0585 | LET 27.5 @ 0.0524 (paper: LET 24 @ 0.0522) |
| worst `RBE_10` cost of the `beta` residual | +5.4% | +0.61% |
| discrete engine, RMS `beta` (both conventions) | ~0.006-0.007 | ~0.0021 |

The old "roll-off starts late from a 12% higher maximum" defect was largely this
window. **The agreement is partly by construction** (the window was chosen on the
`beta_I` it is judged against), so any claim that our `beta_I` reproduces the
paper must state the window. **It also inverted a ranking:** under the old window
the discrete engine's `stochastic` survival improved `beta` and worsened `alpha`;
under this one, the reverse. At deep overkill the fitted `beta` is meaningless
under *any* window (12C 1 MeV/u: the response is concave then convex); `alpha` is
the robust half.

#### Survival-bounded window (Fig. 4 legend `S>0.01`): implemented, not adopted

Friedrich 2012 Fig. 4's legend reads "Full Simulation, S>0.01" in both panels
(caption silent). Read as a fit protocol, the ceiling is the dose where simulated
survival reaches 1%, i.e. LET-dependent. Opt-in as `LEM4.fit_survival_bound`
(`survival_bounded_ceiling_Gy` thresholds the simulated `S = e^{-E}`, not the
fit; node shape and lower bound unchanged). Same simulated response, Fig. 4 cell:

| LET | 30 | 40 | 50 | 55 |
|---|---|---|---|---|
| `S>0.01` ceiling [Gy] | 6.01 | 5.30 | 4.68 | 4.41 |
| `beta` / paper, `S>0.01` | 1.046 | **1.194** | **1.312** | **1.288** |
| `beta` / paper, 0.05-0.85 `D_t` | 1.014 | 1.038 | 1.033 | 1.021 |

A lower ceiling reads a higher `beta`, so `S>0.01` had to read high. If the paper
did fit over `S>0.01`, our simulated survival curve differs from theirs and the
fixed window's agreement is compensation. Why the fixed window is kept anyway:

1. **The paper's curve fits no constant survival bound.** The ceiling that
   reproduces its `beta` is a near-constant *dose* (8.15-8.77 Gy over LET 17.5-55,
   7% spread) while the survival there spans 1.7e-3 to 7.8e-5, a factor 21.
   (LET 13-15 excluded: `beta` is window-independent to 0.7% there. Above LET 60
   the required ceiling runs away -- the known high-LET tail.)
2. **Family against family, both tuned, fixed wins.** The best survival threshold
   (`S>1e-4`) scores RMS `ln(beta)` 0.089 over LET 13-70, worse than every fixed
   ceiling from 0.85 to 1.10 `D_t` (0.060-0.082).
3. **Robust to the escapes.** Under the exact `<e^{-E}>` convention (entry 2.1) on
   a paired explicit-track MC, LET 45/50/55/65 give 1.12/1.11/1.28/1.07 bounded
   against 0.95/0.93/1.00/0.97 fixed. Four lower-bound/node-spacing protocols at
   LET 50 give 1.22-1.35. `alpha` moves <2% either way.
4. **Unbounded on radioresistant cells.** On a chordoma cell
   (`D_t` = 30 Gy, Krämer & Scholz 2006) the `S>0.01` ceiling runs 5.0-29.5 Gy over 0.5-3 MeV/u and
   reaches 36.7 Gy by 20 MeV/u, past `D_t`: a quadratic fitted across the photon
   curve's linear tail.

`alpha` does not decide it: on `full_simulation` chordoma points (H-C, 0.5-3 MeV/u,
ceiling changing up to 5x) the bounded and fixed windows agree equally well with the
TRiP98 tables, and `alpha` moves only a few per cent per point.

**Not settled:** whether the legend is a fit protocol at all (it may mark the
simulation's statistical validity range, since an MC cannot resolve survival much
below 1/N), and if so where our simulated response departs from theirs. Needs a
second reference `beta_I` from a different cell, which the corpus lacks.

### 1.3 [FREE] The MC impact cut

`max(8 r_eff, 0.15 r_sim)` (`_MC_IMPACT_CUT_FACTOR`,
`_MC_IMPACT_CUT_MIN_DOMAIN_FRACTION`). Beyond the cut, tracks are replaced by
their analytic mean. Both numbers are convergence choices. The domain fraction
exists because `8 r_eff` alone was *biased low* at LET 15 by 0.0004 in `beta`, the
size of the intertrack enhancement it was built to measure, while passing two
validations that never varied the controlling quantity.

### 1.4 [FREE] `GLOBLE_N_LOOPS` = 2000

Friedrich, Durante & Scholz 2012 (doi:10.1667/RR2964.1) Fig. 5B: `N_L` ≈ 2000 is
the best fit to the photon ensemble. It is a fit, not independent of
`SUBVOLUME_SIDE_NM` and `NUCLEUS_VOLUME_UM3`; 3000 (the paper's illustrative
geometric value) gave a +31% V79 peak overshoot.

GLOBLE lethalities (`_globle_lethalities`, eqs. 8-9): `eps_i = alpha_x/a_DSB`,
`eps_c = 2(N_L beta_x + a_DSB alpha_x)/a_DSB^2`, `a_DSB = 30 /Gy`. This reproduces
the photon LQ only when DSBs are spread over exactly `N_L` loops. Inverting the
paper's XRS/CHO/V79 sets (`eps_i` = 0.06 / 0.0072 / 0.0036, `N_L` = 3000) recovers
its stated `eps_c = 0.18` for all three. **Two loop counts, on purpose:** the
single-particle path uses the empirical 2000; the intertrack MC calibrates `eps_c`
against the geometric grid `MC_GRID_N_LOOPS = V/l^3 = 3175` it actually bins into
(pinned by `test_lem4_globle_n_loops_is_configurable` and
`test_intertrack_mc_eps_c_calibrated_to_grid_recovers_photon_beta`).

### 1.5 [FREE] Giant-loop geometry -- `SUBVOLUME_SIDE_NM` = 540, `NUCLEUS_VOLUME_UM3` = 500

Elsasser 2010's fitted generic value and reference nuclear volume. They enter
`DSB_PER_GY_PER_LOOP` together, so only the combination is constrained; the split
is ours. The genome-size lever (`LEM_II_Elsasser2007.md`) moves RBE ~2.4% per 10%
and must not be fitted -- it launders a magnitude offset through a clustering
parameter.

### 1.6 [FREE] `effective_size_factor`

Default 1.0; every benchmark sets it explicitly. The old 0.8 double-shrank nuclei
whose papers already quote an effective radius. It traces to Todd 1985 via
Elsasser's ref. (17), whose shrinkage is fluence-dependent and **vanishes as
fluence -> 0**, i.e. at every `RBE_alpha` panel. Treat any reappearance of 0.8 as
a bug.

---

## 2. Forks: two defensible readings

### 2.1 [FORK] Survival convention -- `survival_convention`, and its beta twin

`mean_survival` (default) is `S = <e^-E>`, giving `alpha_I = (1 - e^-N_1)/D_1`
(Pfuhl 2021 eq. 2.32, the standard LEM formula, bounded by `1/D_1`).
`mean_effect` is `S = e^-<E>`, giving the unsaturated `alpha_I = N_1/D_1`. The two
are identical above ~10 MeV/u.

**On alpha it is a trade.** TRiP98's LEM IV tables behave like `mean_effect`:
over H-Ne, the `mean_survival` cell-to-cell ratio misses TRiP's by exactly the
saturation factor predicted from `N_1` alone, while `e^-<E>` matches it everywhere
(`validation/trip98_lem4_rbe.py`). But `mean_effect` has no overkill ceiling, is not
the formula the papers state, and makes light ions worse (protons sub-MeV, chordoma).
It is a uniform win for Z >= 3.

**On beta it decides Friedrich 2012 Fig. 4.** Over LET 15-40 the deterministic
`exp(-<E>)` convolution reproduces the intertrack enhancement: RMS **1.9%**, rise
+3.1% against the paper's +3.5%, peak at LET 28 against 24. The exact
`<exp(-E)>` suppresses it to +1.2%; the B2 analytic overkill (entry 2.6) removes
it (monotone fall). A no-go drawn under one convention does not transfer to the
other.

**Settled by:** nothing yet; the papers do not say. **Always report which one.**

### 2.2 [FORK] Alpha extraction -- `initial_slope_model`

`cross_section` (default) takes the `D -> 0` limit. `full_simulation` fits LQ to
a simulated survival curve, TRiP98's `-iter 50000` protocol (Pfuhl 2021
ch. 2.3.2).

Elsasser 2008b's **printed** Table 1 (the corpus's only digitization-free
cross-check) settles `cross_section` for that paper, to ~2% on all six numbers.
TRiP98's alpha is *fitted*, and because overkill beta is negative the fit
*lifts* alpha; switching roughly halves the error in the TRiP98 low-energy band.
The faithful route depends on the target; the two differ below ~10 MeV/u.

**Caveat:** `full_simulation` scores the wrong object in one respect -- see
`LEM_IV_Friedrich2012.md`, "Why `full_simulation` does not track TRiP98 at
high Z".

### 2.3 [FORK] Cluster-index estimator -- `cluster_index_model`

| model | what it is | where it is right |
|---|---|---|
| `mean_field` (default) | Elsasser 2010 eq. 2 on the continuous pattern: ratio of expected loop counts, averaged over the lattice phase (entry 3.1) | reproduces the published single-particle lines; `C_I` itself sits above the Pfuhl anchors |
| `discrete` | deterministic average-of-ratios, marginalised over impact parameter and lattice phase | ~2.5 MeV/u and up, reconciled with the MC to 1-7% |
| `discrete_mc` | sampled 3-D DSB pattern | below ~2 MeV/u; the only one reproducing the Pfuhl Table 3 anchors |
| `trip98_composite` | `discrete` while the profile fits one loop (2.206 MeV/u), else `mean_field` | built for the centred lattice (the earlier TRiP98 reconstruction) |

**What the over-clustering was.** Against Pfuhl 2020 Table 3 (doi:10.1667/RR15456.1;
12C 2.5 MeV/u `C_I` 0.80, 20Ne 31 MeV/u 0.19):

| estimator | 12C 2.5 MeV/u | 20Ne 31 MeV/u |
|---|---|---|
| `mean_field`, centred lattice (before) | 0.990 | 0.312 |
| `mean_field`, phase marginalised (now) | 0.863 | 0.284 |
| `discrete` (average of ratios, `eta` in the placement) | 0.851 | 0.268 |
| `discrete_mc` (average of ratios, `eta` in the count) | 0.745 | 0.194 |

This entry used to attribute the mean field's excess to Jensen (a ratio of averages
against an average of ratios). That attribution was wrong in size: most of the
carbon excess was the lattice registration. With the phase marginalised the Jensen
gap proper is the 0.863 / 0.284 against 0.851 / 0.268 of the second and third rows,
and the single-particle `alpha_I` of `mean_field` and `discrete` agree to 0.5% (C),
6% (He) and 7% (H) at the 2.206 MeV/u seam, where the centred mean field stepped
3.4x for carbon. What remains above the anchors is the `eta` placement of entry 2.4
(third row against fourth).

A second version of the same question, also measured: averaging the *effect* over
the lattice phase (per-phase `C_I` -> `D_eq` -> `N_1`, then the mean) instead of
pooling the expected counts first changes `N_1` by under 0.8% over LET 15-200
(Fig. 4 cell, 1024 R2 phases), so above the single-loop band the two readings of
"phase average" are one. The centred phase is simply the most effective one (`N_1`
5-10% above the phase mean at LET 15-50), which is the size of what marginalising
removed. Below 2.206 MeV/u the two readings do differ (a per-phase `C_I` saturates
for the phases that hold the whole track in one loop); pooled counts are used, the
same way the mean field pools the Poisson fluctuation.

**Not closed:** routing the RBE path through `discrete_mc` (the estimator that hits
the anchors) is not validated against the figures, and the measurements under 2.4
say the published single-particle lines are not reproduced with a `C_I` at the
anchors unless something else changes with it. A good RBE still does not license a
claim about any internal quantity.

**Settled by:** entry 2.4.

### 2.4 [FORK] `eta` convention -- Variant A vs Variant B

Does the SSB->DSB enhancement `eta(D)` (Friedrich 2015) scale the DSB
**placement** (A: DSBs distributed by `eta(D) D`) or only the DSB **count** (B:
yield scaled by `<eta>`, positions by the plain `D(r)`)? The papers do not say.

**The code uses both.** `mean_field` (default) and `discrete` place by
`eta(D) D` (Variant A); `discrete_mc` places by plain dose (Variant B). Measured
with the discrete 3-D binning, only the placement density swapped (count held
fixed; seed 1, 6000 realisations), and in the marginalised mean field with the
same swap (placement by plain dose, every loop mean scaled by the dose-weighted
`<eta>` of the track):

| beam | discrete B (plain `D`) | discrete A (`eta D`) | `mean_field` A (shipped) | `mean_field` B (measured, not shipped) | Pfuhl Table 3 |
|---|---|---|---|---|---|
| 12C 2.5 MeV/u (LET 437, saturated) | 0.747 | 0.863 | 0.863 | 0.736 | 0.80 |
| 20Ne 31 MeV/u (LET 183, unsaturated) | 0.195 | 0.296 | 0.284 | 0.192 | 0.19 |

Variant B matches the anchors in both estimators; Variant A biases `C_I` up by
~0.09-0.13.

**Separable from entry 3.1, and not shippable alone.** Variant B in the marginalised
mean field was scored against the same model lines as entry 3.1 (a sub-sample of
each digitized series, so compare the columns with each other, not with the test
bounds to the last digit):

| series (test bound) | A, marginalised (shipped) | B, marginalised |
|---|---|---|
| Friedrich 2012 Fig. 3 `RBE_alpha` (< 0.2) | 0.120 / -2.4% | 0.265 / -4.9% |
| Friedrich 2012 Fig. 3 `RBE_10` (< 0.1) | 0.060 / -1.4% | 0.141 / -3.5% |
| Friedrich 2012 Fig. 4 approx. `alpha_I` (< 0.05) | 0.025 / -2.1% | 0.062 / -5.7% |
| Elsasser 2010 Fig. 4a protons, LET <= 25 (< 0.35) | 0.169 / +3.5% | 0.157 / +2.6% |
| Elsasser 2010 Fig. 4a helium (< 0.8) | 0.497 / +5.0% | 0.465 / +4.1% |
| Elsasser 2010 Fig. 4b carbon `RBE_alpha` (< 0.25) | 0.141 / -2.8% | 0.187 / -4.1% |
| Elsasser 2010 Fig. 4b carbon `RBE_10` (< 0.22) | 0.065 / -1.2% | 0.086 / -2.2% |
| Elsasser 2010 Fig. 4b helium `RBE_alpha` (< 0.25) | 0.224 / -3.5% | 0.281 / -5.2% |

Four paper goldens would fail under B (Fig. 3 both, Fig. 4 `alpha_I`, Fig. 4b helium
`RBE_alpha`), all in the same direction: the effect at intermediate LET falls
further (12C V79 `RBE_alpha` at 20 MeV/u 4.59 -> 4.21). So the registration fix did
not need B to hold the goldens, and B must not follow it blind: an intermediate
`C_I` at the anchors comes with a single-particle effect that is too low, i.e. the
compensating bias is in the effect mapping (`kappa E_gamma(D_eq)`, the
single-central-traversal slope, or the plain-dose `D_1` normalisation), not in the
cluster index.

**Settled by:** finding what in the effect mapping is low at intermediate LET with
the cluster index held at the anchors (Variant B placement in the mean field is a
few lines; the measurement above used exactly that), then re-running the full RBE
golden suite. Do not change the placement alone.

### 2.5 [FORK] `beta_model` -- which is "the paper's own method" depends on the panel

`slope_matching` (default) is the Kraemer-Scholz 2006 approximation -- a
Friedrich 2012 device, correct for its Fig. 3. Elsasser 2010 derives its
coefficients "by the method of the original LEM (13)" (Scholz 1997, the full
simulation), so `local_dose` is the faithful engine for Fig. 4b -- though on the
corrected Fig. 4b reference it *adds* RBE_10 bias (numbers in
`LEM_IV_Elsasser2010.md`), so fidelity and fit disagree. One engine for both
panels is wrong for one of them.

`intertrack_mc` and `discrete_dsb` are documented cross-checks, not production:
`discrete_dsb` was built to recover the high-LET roll-off and provably cannot.

### 2.6 [FORK] `local_dose_overkill` (the B2 correction)

Approximates `<exp(-E)>` by evaluating the mean-effect curve at `n D_1`. Against
the exact MC it **over-corrects by 1.9-5x**, yet gives the best RMS against
Fig. 4's `beta_I` of any engine -- compensation, not accuracy. Off by default.

### 2.7 [FORK] `effect_model` -- `photon_equivalent` vs `globle`

Fig. 4b was computed with `D_eq`, so GLOBLE must not be scored against it.
GLOBLE's beta is pinned at `beta_x` by dose conservation wherever per-loop
occupancy is small (measured mu <= 0.2 through LET 55), so it carries no LET
information there.

**Neither can be calibrated to the high-LET `beta_I` from photon data.** The
per-loop lethality `eps(k)` (loop with `k` DSBs) is not identifiable from the
photon response: a pure-LQ photon curve gives exactly
`eps(k) = eps_i k + b k(k-1)`, `b = beta_x N_L/a_DSB^2`, so GLOBLE eq. 2's
truncation at `k = 2` is forced. Inverting LQ + `D_t` tail for `eps(k)` is
ill-posed (weighted condition number 3.9e18; `sum_k P(k;m) k = m`, so the tail
fixes only a trend). `D_t` and clustering live in disjoint dose regimes: at
`D_t` = 9.5 Gy a loop holds 0.09 DSBs; loops cluster (`m = 1`) only near 106 Gy.
So the families bracket the paper: `photon_equivalent` extrapolates the linear
tail to ~100-250 Gy (collapses `beta`, under-produces `alpha` at high
clustering), `globle` extrapolates the LQ (`beta` ~ `beta_x`, over-produces
`alpha`). Closing the gap needs an ion-data target or an explicit shape
assumption for `eps(k > 2)`.

---

## 3. Known defects

### 3.1 [FIXED] The giant-loop lattice registration in the mean field -- `lattice_registration`

**Was:** `_damage_pattern` placed the track exactly on a subvolume centre. Every
isolated DSB -- all of `1 - C_I` -- was then the sliver of profile spilling over
the subvolume boundary, and once the support shrinks past half a side (0.270 um,
2.206 MeV/u) that sliver vanishes. `1 - C_I` collapsed six orders of magnitude
(1.5e-1 at 12C 4 MeV/u to 5.4e-8 at 1.5) and `D_eq` ran 309 -> 1730 Gy; uncapped,
`RBE_alpha(LET)` had a local maximum at ~430-450 keV/um.

**Now:** the expected loop counts are averaged over the lattice phase, which no
paper fixes (`lattice_registration="marginalised"`, the default). With the track at
the origin, the loop centred at `c` has the Poisson mean

    M(c) = (kappa_dsb / l^2) int_{square(c)} eta(D(|x|)) D(|x|) d^2x

and, because the centres `c_j + u` of all loops sweep the plane exactly once as the
phase `u` crosses the unit cell,

    N = (1/l^2) int_cell l^2 sum_j P(M(c_j + u)) d^2u = int_{R^2} P(M(c)) d^2c

for `P = P_dmg` and `P = P_cDSB`. `M` is formed at every node of the existing 3 nm
grid from a summed-area table and the integral is a midpoint sum: all
`(540/3)^2 = 32400` phases at once, no sampling. The far penumbra is linear
(`P_dmg ~ m`), so its phase average is itself and the analytic term is unchanged.
`C_I` is still a ratio of *expected* counts; only the registration is averaged.

**Convergence** (12C, V79 geometry; `u = 1 - C_I` is what `D_eq` reads, `N_1` what
`alpha_I` reads):

| E [MeV/u] | `u` at step 6 / 3 / 1.5 / 0.75 nm | `N_1` at the same steps |
|---|---|---|
| 0.126 | 1.541e-2 / 8.54e-3 / 8.88e-3 / 8.96e-3 | 2.395 / 2.681 / 2.666 / 2.663 |
| 0.5 | 1.573e-2 / 1.684e-2 / 1.695e-2 / 1.695e-2 | 2.434 / 2.404 / 2.403 / 2.404 |
| 1.5 | 8.02e-2 / 7.78e-2 / 7.77e-2 / 7.76e-2 | 1.723 / 1.743 / 1.745 / 1.745 |
| 2.5 | 0.1374 / 0.1367 / 0.1366 / 0.1366 | 1.517 / 1.524 / 1.525 / 1.525 |
| 10 | 0.6022 / 0.6016 / 0.6017 / -- | 0.5702 / 0.5713 / 0.5713 / -- |

At the shipped 3 nm, `N_1` is within 0.1% of the finest step from 0.5 MeV/u up and
0.7% at 0.126 MeV/u; `u` within 0.3% from 1.5 MeV/u up, 0.7% at 0.5 and 4.7% at
0.126 (a 34 nm track against a 3 nm grid). As an independent evaluation, explicit
R2 lattice offsets converge to the same numbers, slowly: 64 offsets (the count this
entry quoted before) scatter by up to 8% in `u` and 1.7% in `N_1` below 2.5 MeV/u;
16384 agree with the full sum to 0.3% in `u` at 0.126 MeV/u, 0.01% from 1.5 MeV/u
up, and 0.05% in `N_1`. Pinned by
`test_mean_field_pattern_is_the_average_over_explicit_lattice_offsets` (an exact
identity on an enumerable grid) and
`test_marginalised_pattern_is_converged_in_the_grid_step`.

**What moved** (12C, V79 geometry, analytic Bethe stopping power; centred ->
marginalised, both uncapped):

| E [MeV/u] | 0.5 | 1.5 | 2.3 | 2.5 | 2.8 | 4.0 | 10 | 31 | 100 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|
| `1 - C_I` centred | 0 | 5.4e-8 | 4.4e-5 | 9.8e-3 | 4.8e-2 | 0.154 | 0.566 | 0.908 | 0.978 | 0.9936 |
| `1 - C_I` marginalised | 1.7e-2 | 7.8e-2 | 0.126 | 0.137 | 0.152 | 0.213 | 0.598 | 0.919 | 0.981 | 0.9947 |
| `D_eq` [Gy] centred | 3289 | 1730 | 1166 | 639 | 458 | 309 | 110 | 20.0 | 4.7 | 1.4 |
| `D_eq` [Gy] marginalised | 580 | 398 | 337 | 325 | 311 | 263 | 100 | 17.6 | 4.0 | 1.1 |
| `RBE_alpha` centred | 3.09 | 4.23 | 5.21 | 5.05 | 4.94 | 5.56 | 6.42 | 3.34 | 1.40 | 1.09 |
| `RBE_alpha` marginalised | 2.81 | 3.49 | 4.14 | 4.30 | 4.55 | 5.46 | 6.38 | 3.13 | 1.35 | 1.07 |

The bump is the centred row's 5.21 -> 5.05 -> 4.94 -> 5.56; marginalised the curve
is monotone beyond its peak (`test_rbe_alpha_has_no_local_maximum_in_the_overkill_band`,
`test_unclustered_fraction_does_not_collapse_below_the_single_loop_energy`). The
peak barely moves (-0.5%); the entrance channel and the rise drop by 1-6%, because
a centred track maximises the core loop's Poisson mean and a marginalised one
splits it over up to four loops.

**Against the papers' model lines** (RMS of the residual in the plotted quantity /
mean relative bias; test bounds unchanged and in brackets):

| series | centred + 0.95 cap (old goldens) | centred, uncapped (old default) | marginalised (now) |
|---|---|---|---|
| Friedrich 2012 Fig. 3 `RBE_alpha` (< 0.2) | 0.117 / -0.0% | 0.223 / +3.0% | 0.114 / -2.2% |
| Friedrich 2012 Fig. 3 `RBE_10` (< 0.1) | 0.036 / +0.2% | 0.135 / +2.8% | 0.059 / -1.3% |
| Friedrich 2012 Fig. 4 approx. `alpha_I` (< 0.05) | 0.010 / +1.6% | 0.010 / +1.6% | 0.025 / -2.3% |
| Friedrich 2012 Fig. 4 approx. `beta_I` (< 0.01) | 0.0023 | 0.0023 | 0.0034 |
| Elsasser 2010 Fig. 4a protons, LET <= 25 (< 0.35) | 0.220 / +6.8% | 0.220 / +6.8% | 0.159 / +3.5% |
| Elsasser 2010 Fig. 4a helium (< 0.8) | 0.517 / +5.9% | 0.517 / +5.9% | 0.479 / +5.0% |
| Elsasser 2010 Fig. 4b carbon `RBE_alpha` (< 0.25) | 0.131 / -0.5% | 0.116 / +1.0% | 0.143 / -2.8% |
| Elsasser 2010 Fig. 4b carbon `RBE_10` (< 0.22) | 0.053 / +0.2% | 0.078 / +1.4% | 0.065 / -1.2% |
| Elsasser 2010 Fig. 4b helium `RBE_alpha` (< 0.25) | 0.185 / -0.5% | 0.185 / -0.5% | 0.224 / -3.4% |
| Elsasser 2010 Fig. 4b helium `RBE_10` (< 0.22) | 0.140 / +1.7% | 0.140 / +1.7% | 0.128 / -0.1% |

The table was measured with the models on the library default stopping power. The
goldens now build them on the `SimpleBetheStoppingPower` that inverts their LET axis
(one stopping power per model run); there the marginalised RMS reads 0.104 and 0.059
(Fig. 3 `RBE_alpha`, `RBE_10`), 0.186 and 0.481 (Fig. 4a protons, helium), 0.137 and
0.062 (Fig. 4b carbon), 0.208 and 0.136 (Fig. 4b helium). The Fig. 4 `alpha_I` /
`beta_I` rows and the two centred columns were not re-measured in full.

Every golden holds at its unchanged bound with no cap. This is not a uniform
improvement and is not claimed as one: the proton and helium Fig. 4a lines and the
Fig. 3 `RBE_alpha` line agree better, the carbon lines, Fig. 4b helium `RBE_alpha`
and Fig. 4's approximation `alpha_I` slightly worse, with a common -2 to -3%
bias where the old one was about zero. The residuals of the old configuration sat
on a registration nobody published, so its near-zero bias is not evidence for
it; nor do these figures confirm the phase average, since the same shift would
follow from any change that lowers the mid-LET `C_I` by a few per cent (the
eta placement of entry 2.4 does the same, in the same direction).

One check that does not go through a digitized figure: the fitted
`initial_slope_model="full_simulation"` samples track positions and so never had a
registration. At 12C 20 MeV/u (V79) the analytic slope differed from it by +2.8%
centred and differs by +0.6% marginalised.

**Kept:** `lattice_registration="centred"` reproduces the earlier pattern exactly,
with its single-loop `m`-matching route below 2.206 MeV/u.

### 3.2 [DEFECT] `box_averaged_profile` smears the track ~2.5x too wide

It reads a square's average as a function of radial distance alone. A 33.8 nm
12C 0.126 MeV/u track gets an 84 nm 90%-to-10% transition, over-populating
neighbouring loops at exactly the occupancy `1 - C_I` reads. This is why the
deterministic `discrete` estimator runs 3-6x above the sampled MC below
~1 MeV/u. Refining the quadrature cannot help -- the error is in the integrand.
Needs a real per-loop 2-D integral or an orientation-aware box average.

### 3.3 [DEFECT] Numerical resolutions chosen, not derived

`_CORE_HALF_SUBVOX` = 4 and `_FINE_STEP_NM` = 3.0 (reproduce a finer reference to
<1% across the therapy LET range), `_RADIAL_NODES` = 1500, `_DISCRETE_N_IMPACT` =
384, `_DISCRETE_MC_REALISATIONS` = 16000, `_INTERTRACK_REALIZATIONS` = 600, MC
field points per track = 8. Below ~1 sample per track the MC gives an unphysical
`beta` while `alpha` stays clean, so **alpha is not a convergence gate**.
Convergence in `1 - C_I` is *oscillatory*, so two node counts are never a test.

---

## 4. Open scientific residuals (not choices)

- **Single-particle `alpha_I` is 2-7% low at intermediate LET.** With the lattice
  phase marginalised, ours / paper is 0.93-0.94 at LET 30-40 on Friedrich 2012 Fig. 4's
  approximation line and the Fig. 3 / Fig. 4b lines carry a -1 to -3% mean bias; the
  centred lattice hid this by scoring the most effective phase. What is low is in the
  effect mapping, not the cluster index (entry 2.4). One slow golden was
  re-baselined on the shift:
  `test_golden_fig3_rbe10_matches_the_papers_own_single_particle_approximation`.
  Its agreement half holds unchanged (`slope_matching` relative RMS of `RBE_10` against Fig. 3's
  line 1.98%, bound 2.5%; was 1.64%). Its other half asserted that the full-simulation
  `local_dose` sits *well above* that line (relative RMS > 4.5% and > 2.5x the
  approximation's; mean excess over LET 27-72 > 7%), and with the lower `alpha_I` it
  reads 2.87% and +4.0% (was 4.92% and +8.5%): same sign and band, about half the
  size. Those lower bounds were measurements on the centred lattice, not paper
  values (the paper gives the sign and the band only). Both routes moved down
  together, and their difference over LET 27-72 barely changed (5.6 points, was
  6.1), so the test now asserts that difference (> 4 points), a positive excess
  over the line in the band, and `local_dose` RMS above `slope_matching`'s.

- **Fig. 4 `beta_I` late roll-off above LET ~70.** Ratios to the paper 1.15 / 2.1 /
  3.9 at LET 70 / 85 / 100. The enhancement band 15-40 is closed under
  `mean effect` and LET 55 agrees (0.999). Not closable by a photon-calibrated
  effect model (entry 2.7).
- **TRiP98 divergence below ~2 MeV/u.** `N_dmg` pins at 0.2916 um^2 (one 540 nm
  column), both magnitude carriers die, RBE goes pure `1/LET`. GLOBLE,
  full-sim alpha and multi-traversal were each measured and rejected as the fix.
- **Seed-scatter error model.** The Fig. 4 beta quadratic gives chi2 0.65 on 4 dof
  (p ~ 0.96) -- too good, so the seed-scatter error is probably overestimated or
  the seeds are not independent. The sign and size of the enhancement are safe;
  **the 4.3 sigma is not**, and should not be quoted until this is checked.
- **LEM I carbon alpha 10-12% under Scholz-Kraft 1997 above 50 MeV/u**; numerics,
  `r_min`, velocity core and `r_max` all eliminated (inherited, not LEM IV).
- **KS-1 high-`alpha_x` overkill outlier** in the LEM III per-cell dRBE goldens.

## 5. Choices that are *not* open (recorded so they stay settled)

- **`r_c` = 6.5 nm** velocity core -- Pfuhl eq. 1, cited, not LEM III's 40 nm.
- **Initial-slope method = `cross_section` for Elsasser 2008b** -- fixed by that
  paper's printed Table 1; core radius and `D_t` are degenerate there, so do not
  read either off it.
- **`GLOBLE_N_LOOPS` = 2000, not 3000.**
- **No cluster-index cap, and no preferred lattice phase** (entries 1.1, 3.1). The cap
  and the centred lattice are reachable only as explicit legacy options.
- **`effective_size_factor` = 1.0** by default.
- **Elsasser 2010 Fig. 4b's y axis runs 0-11, not 0-10.** The old ~-10% "HSG alpha
  deficit" was the resulting 10/9 digitization error, not the model
  (`LEM_IV_Elsasser2010.md`).
- **Low-LET `RBE_alpha -> 1` from above** on the `globle` and
  `photon_equivalent` effect models (`test_lem4_low_let_ion_is_marginally_more_effective_than_photons`).
  The single-particle default path keeps a documented low-LET dip below 1 and is
  excluded.

---

## Why RMS cannot pick the engine

- `local_dose` + `local_dose_overkill` has the best RMS against Fig. 4's `beta_I`
  while being *measured* to over-correct 1.9-5x.
- The discrete engine's `stochastic` survival improves `beta` RMS and degrades
  `alpha` RMS at the same time -- fit quality and rigour rank oppositely.
- `mean_field` on the centred lattice over-clustered badly (`C_I` 0.99 against an
  anchor of 0.80) and gave the best figure RMS, under a tuned cap. Marginalising the
  phase removed a real defect and made some panels better and others worse
  (entry 3.1); putting `C_I` on the anchors makes four of them fail (entry 2.4).

The working rule: **score against the papers' model lines, never against the
experimental points**, quote the protocol axes (survival convention, fit window,
alpha route, cluster-index estimator) with every number, and treat an RMS
improvement obtained by changing one axis as a hypothesis, not a result.
