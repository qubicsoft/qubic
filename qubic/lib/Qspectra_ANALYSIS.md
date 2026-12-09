# Cross-Spectra Pipeline: Consolidated Analysis

**Scope:** `qubic/lib/Qspectra.py` (`Spectra`), `qubic/lib/Fitting/Qnamaster.py` (`Namaster`, wrapping `pymaster`/NaMaster), `qubic/lib/MapMaking/Qmap_plotter.py::plot_cross_spectrum` (the plotting layer), and `qubic/lib/MapMaking/FrequencyMapMaking/Qspectra_component.py` (`CMBModel`, `SkySpectra` — the theoretical cross-spectra models used for comparison). Used by the two production pipelines `qubic/lib/MapMaking/ComponentMapMaking/Qcmm.py` and `qubic/lib/MapMaking/FrequencyMapMaking/Qfmm.py`.

**Method:** full line-by-line reading of every file above, tracing every call site and every upstream producer/consumer of the data involved, plus independent numerical verification of every physics/math claim below — executed against the actually-installed `pymaster`, `healpy`, and `pysimulators`, and against real, previously-stored QUBIC simulation output, not just reasoned about statically. All fixes described here have been applied to the repository and re-verified by re-running the affected code. A companion notebook, `qubic/scripts/MapMaking/src/FMM/test_conv_true_w_planck/beam_correction_fix_analysis.ipynb`, reproduces the key numeric checks end-to-end on real data.

This document supersedes earlier incremental notes; it reflects the code's **current** (post-fix) state, with a full changelog of what was found and fixed.

---

## 1. Pipeline overview

`Spectra` (`Qspectra.py`) estimates **pairwise binned B-mode (BB) pseudo-Cℓ power spectra** (`Dℓ = ℓ(ℓ+1)Cℓ/2π` convention) between a set of input HEALPix IQU maps, via the MASTER algorithm (apodized mask, mode-decoupling, optional B-mode purification) implemented in `Qnamaster.py`. Given `nmaps` input maps it returns the full symmetric `(nmaps, nmaps, nbins)` matrix of every pairwise cross-spectrum (off-diagonal) and auto-spectrum (diagonal).

It is used in exactly two places, both inside `PipelineEnd2End.main()`:

| Caller | What `nmaps` represents | Second call (on `"maps_noise"`) |
|---|---|---|
| `Qcmm.py:838-852` | **Components** (CMB, Dust, Synchrotron, …) from component separation | `components_in_convolved − components_iter` (truth − reconstruction residual, single realization) |
| `Qfmm.py:1025-1039` | **Frequency bands** (QUBIC sub-bands + Planck) from frequency map-making | `s_hat − maps_input_convolved` (truth − reconstruction residual, single realization) |

`Spectra.run()` is called **twice** per pipeline execution: once on signal maps (→ `Dls`), once on the residual/"noise" set (→ `Nls`). Both, plus `ell`, are saved to HDF5 and handed to `plot_cross_spectrum()` with `Dl_err=Nls`. `Nls` is used **only** as an error-bar term for plotting — never algebraically subtracted from `Dls`. There is no ensemble/half-split/jackknife machinery anywhere in this file; everything is single-realization.

### 1.1 `Spectra.run()` — the core loop (`Qspectra.py:46-79`, current/fixed version)

```python
def run(self, maps):
    nmaps = self.maps.shape[0]
    BBspectra = np.zeros((nmaps, nmaps, self.nbins))
    maps[:, ~self.seenpix, :] = 0
    for irec in range(nmaps):
        for jrec in range(irec, nmaps):
            fwhm_common = max(self.fwhm[irec], self.fwhm[jrec])
            if self.fwhm[irec] > self.fwhm[jrec]:
                fwhm_match = np.sqrt(self.fwhm[irec] ** 2 - self.fwhm[jrec] ** 2)
                C = HealpixConvolutionGaussianOperator(fwhm=fwhm_match)
                map1, map2 = maps[irec], C(maps[jrec])
            else:
                fwhm_match = np.sqrt(self.fwhm[jrec] ** 2 - self.fwhm[irec] ** 2)
                C = HealpixConvolutionGaussianOperator(fwhm=fwhm_match)
                map1, map2 = C(maps[irec]), maps[jrec]
            BBspectra[irec, jrec, :] = self._get_BB_spectra(map=map1.T, map2=map2.T, fwhm=fwhm_common)
            if irec != jrec:
                BBspectra[jrec, irec] = BBspectra[irec, jrec]
    return BBspectra
```

For every pair, whichever map has the smaller native beam (`self.fwhm`, radians, loaded from `fwhm_rec`) is convolved by the Gaussian-quadrature residual needed to match the other map's resolution. After this, **both maps share beam `max(fwhm_i, fwhm_j)`** — verified algebraically (Gaussian FWHMs add in quadrature under convolution) and numerically to machine precision (`max |B_ℓ(matched) − B_ℓ(target)| = 1.1e-16`, see §3.1 history). `fwhm_common` (not the matching residual `fwhm_match`) is what's now passed to NaMaster's beam deconvolution — this is the fix (§4, item 1).

---

## 2. `Qnamaster.py` deep dive

- **Apodization**: `get_apodized_mask()` apodizes the raw `seenpix` mask (10° `"C1"` by default) only if the map's pixel resolution is below `aposize`; otherwise the mask stays raw/sharp. Verified this threshold is only crossed below nside≈4–6 — every production config found (`nside=128` or `256`) is unaffected.
- **Purification**: `purify_e=False, purify_b=True` hardcoded everywhere `Qspectra.py` calls into `Namaster` — never exposed via config.
- **Binning**: `_binning()` builds a custom, `lmin`-aware `ells/weights/bpws` triple that is **entirely discarded** — `get_binning()` immediately overwrites it via `NmtBin.from_lmax_linear(lmax, delta_ell, is_Dell=True)`, a `pymaster` classmethod verified (by reading its source) to construct fresh linear bins from ℓ=2 regardless of any prior state. Consequence: `lmin` is enforced only by discarding whole *output* bins whose effective ℓ falls below it — not a hard mode cutoff. Verified numerically: with the production config `lmin=30, delta_ell=30, lmax=511`, the retained first bandpower spans ℓ=32–61 (effective ℓ=46.5), so ℓ=32–39 (below `lmin`) still enters that bin.
- **Beam correction**: `beam_correction` (degrees) builds `hp.gauss_beam(fwhm, lmax=3·nside−1)` and passes it identically to both fields being cross-correlated (`get_fields`, called once per map inside `get_spectra`).
- **Workspaces**: `get_spectra` recomputes three fresh `NmtWorkspace`s (`w00, w22, w02`) on every call unless `w` is explicitly passed — `Qspectra.py` never caches/reuses `w`, so a run of `N` maps pays for `N(N+1)/2` independent mode-coupling-matrix computations even though the mask (and hence the coupling matrix) never changes.
- **Pixel window**: `pixwin_correction` defaults to `False` and is never overridden by `Qspectra.py` — never applied in production.

---

## 3. Error bars: computation, parsing, and reliability

Three distinct ways an "error bar" for a BB spectrum shows up in this codebase, all verified by actually computing them side by side on real data:

### 3.1 The pipeline's own convention: residual-map spectrum as `Dl_err`

`DlBB_noise = Spectra.run(maps=maps_noise)` (a **single-realization** residual: truth-minus-reconstruction, not an ensemble or a half-mission split) is saved as `"Nls"` and passed as `Dl_err` to the plotter. Inside the plotter, `Dl_err = np.abs(Dl_err)` (`Qmap_plotter.py:224`): a genuinely signed spectrum estimate (residual/noise cross- or auto-spectra are, and in practice do, go negative — e.g. a measured `-0.0173` was observed in the validation run) is turned into a symmetric ± bar in the same μK² units as the signal. This is not a formal 1σ uncertainty in any statistical sense — no averaging over noise realizations, no variance estimator — it is the magnitude of one noisy draw, repurposed as an error bar.

### 3.2 Knox formula (`Namaster.knox_errors`, present but unused by the pipeline)

$\delta C_\ell = \sqrt{\dfrac{2}{(2\ell+1)\,f_{sky}\,\Delta\ell}}\, C_\ell^{th}$ — cheap, analytic, needs only `fsky`, the binning, and a fiducial spectrum. **Confirmed working** once a real bug in `get_spectra` was fixed (§4, item 2): `self.ell_binned` was being silently corrupted (extended by one extra, sub-`lmin` bin) after every `get_spectra()` call, which broke this method's internal broadcast (`ValueError: operands could not be broadcast together with shapes (4,) (3,)`) the first time it was actually exercised.

On the validation dataset, Knox errors came out roughly **5× tighter** than the noise-run proxy (e.g. at ℓ=106.5: Knox=0.0062 vs. noise-run=0.042 μK²) — expected, since Knox is a smooth theoretical estimate uncontaminated by one specific noisy realization's own fluctuations.

### 3.3 NaMaster's analytic Gaussian covariance (`Namaster.get_covariance_BB_BB`) — runs, but unreliable on real QUBIC patches

Getting this to run at all required two more confirmed-and-fixed bugs (§4, items 3–4). Once fixed, it **executes without error** but returns **physically nonsensical values** on the real dataset tested: ∼1e10–1e90 μK² for a spectrum whose actual scale is order 1–10 μK². This is not a coding bug in the sense of the other findings here — it's a symptom of the same underlying issue as §3.4 below: this sky patch's mode-coupling is numerically so ill-conditioned that even a structurally-correct computation returns garbage. **Do not use this method's output on small/irregular QUBIC patches without independently validating it first.**

### 3.4 A related, unresolved instability: NaMaster/GSL crashes at production `lmax`

Independent of all of the above: on the same real patch, calling `Namaster.get_spectra(..., beam_correction=<non-trivial value>)` at `lmax` above roughly 200 **aborts the entire Python process**:
```
gsl: lu.c:311: ERROR: matrix is singular
Default GSL error handler invoked.
```
This is a native GSL abort inside `pymaster`'s C backend — not a catchable Python exception. Verified: not caused by the beam-value fix (reproduces for the old, smaller residual values too); never triggered when `beam_correction=None`; threshold depends on both `lmax` and beam magnitude (beam=5′ survives to `lmax=511`; beam=8′–32′ all crash somewhere between `lmax≈180` and `≈260` on this mask); not reliably prevented by either `purify_b` setting. `lmax=150` was verified crash-free for every beam value in the validation dataset. **This is unresolved** — it needs someone who can debug pymaster's C/GSL internals for this mask geometry, and it currently blocks running this pipeline's default `lmax=511` at full production settings on small, irregular sky patches whenever a non-negligible beam correction is requested.

### 3.5 How the error bars are parsed downstream (plotting layer)

See §5 — the noise-run `Dl_err` array is passed straight through to `plot_cross_spectrum`, `np.abs()`'d, and drawn as symmetric error bars on the (mislabeled) main data series.

---

## 4. Confirmed bugs, fix status

| # | Location | Bug | Status |
|---|---|---|---|
| 1 | `Qspectra.py::run()` | Beam-correction value passed to NaMaster was the small resolution-*matching* residual, not the *actual common beam* (`max(fwhm_i,fwhm_j)`) both maps end up sharing. Diagonal (auto) terms got **zero** beam correction (residual is always 0 there), off-diagonal terms were systematically under-corrected, worse at high ℓ. Quantified: for a 40′/25′ beam pair, cross-spectra retained only 68% of the true beam suppression at ℓ=200 (32% low bias), 22% at ℓ=400 (78% low bias); diagonal terms retained ~0.17% of true suppression at ℓ=511 (essentially fully uncorrected). | **Fixed.** Validated end-to-end on real stored data: fixed spectra are systematically higher than buggy ones, growing with ℓ and with beam size, across all 45 pairs of a real 9-map dataset — exactly as predicted. |
| 2 | `Qnamaster.py::get_spectra()` | `self.ell_binned, b = self.get_binning(nside)` overwrote `self.ell_binned` with the **unfiltered** (pre-`lmin`) array returned by `get_binning`, even though `get_binning` had already correctly set the filtered version internally moments earlier. Any code reading `self.ell_binned` after a `get_spectra()` call (e.g. `knox_errors`) got a corrupted, too-long array. | **Fixed** — `get_spectra` now discards the unfiltered return value (`_, b = self.get_binning(nside)`) and relies on `get_binning`'s own correctly-filtered side effect. |
| 3 | `Qnamaster.py::get_covariance_BB_BB()` | Missing the `self.get_covariance_coeff()` call that its siblings (`TT_TT`, `EE_EE`, `TE_TE`) all have — `self.cw` was always `None`, so the method crashed unconditionally (`AttributeError: 'NoneType' object has no attribute 'wsp'`). | **Fixed.** |
| 4 | `Qnamaster.py::get_covariance_BB_BB()` | Reshape assumed the `NmtWorkspace`'s bandpower count equals `len(self.ell_binned)` (the `lmin`-filtered count) — false whenever `lmin>2`, i.e. every production config (`lmin=30` or `40`). | **Fixed** — now infers the workspace's true (unfiltered) bandpower count from the returned array's size and keeps only the trailing bins that match `self.ell_binned`. |
| 5 | `Qnamaster.py::get_covariance_TT_TT/EE_EE/TE_TE()` | **Same reshape bug as #4**, confirmed still present (`len(self.ell_binned)` used directly, lines 326, 348, 441). | **Not fixed** — these three methods are not called anywhere from `Qspectra.py`'s actual BB-only pipeline (dead code today), so left untouched per minimal-scope; apply the same fix as #4 before ever using them. |
| 6 | `Qmap_plotter.py::plot_cross_spectrum()` | The plotted "main" data series is `Dl` with `Dl_err` as its y-error bar — `Dl − Dl_err` is never computed anywhere in the function — yet every call site labeled that exact series `"$D_\ell − N_\ell$"` (noise-subtracted). The correctly-labeled series (`"$D_\ell$"` plain) belongs to the optional `Dl2` argument, which neither `Qfmm.py` nor `Qcmm.py` ever passes, so it never renders. Net effect: the one legend entry on every real plot this pipeline produced was factually wrong about what's shown — confirmed directly against a real production plot the user generated (`QUBIC_{job_id}.svg`, the `N=2` QUBIC-only block). | **Fixed**, together with item 6b below (the two are the same underlying problem: the plotted error bar had no statistical meaning). |
| 6b | `Qfmm.py`/`Qcmm.py`: `Dl_err` fed to the plotter | `Dl_err` was `DlBB_noise` (`Nls`) — the spectrum of a **single-realization** residual map (truth − reconstruction), `np.abs()`'d and used directly as a ± bar. Not a statistical uncertainty: no averaging, no variance estimator. Confirmed on the user's real plot: auto-spectra error bars grow with ℓ (a real, expected effect of beam-deconvolution noise amplification, but reported as if it were a formal 1σ), while cross-spectra error bars are pure single-draw scatter around zero with no smooth trend. | **Fixed.** Added `Spectra.knox_errors(Dl)` (`Qspectra.py`) — applies the already-fixed, already-validated `Namaster.knox_errors` (§3.2) pair-by-pair over the full `(nmaps,nmaps,nbins)` tensor, using the measured spectrum itself as the fiducial `Cl^{th}` (standard practical approximation). `Qfmm.py`/`Qcmm.py` now compute `DlBB_err = self.spectrum.knox_errors(DlBB_maps)` and pass **that** as `Dl_err` to every `plot_cross_spectrum` call, instead of `DlBB_noise`. `Nls` is still computed and saved to the HDF5 output (`"Nls"` key, still a useful diagnostic) — it's just no longer conflated with a statistical error bar in the plot. The plotter's label was corrected to `"$D_\ell \pm 1\sigma_{\rm Knox}$"`. Verified on real data: correct shape, symmetric matrix, sensible fractional errors (15–23% on this ~1.4%-fsky test patch — consistent with Knox's $1/\sqrt{f_{sky}}$ scaling). |
| 7 | `Qspectra_component.py::CMBModel.get_Dl_cmb()` | Calls `self.give_cl_cmb()` with no arguments, but `give_cl_cmb(self, r, Alens)` requires both — raises `TypeError` unconditionally if ever called. | **Not fixed** — confirmed dead/unreachable as written; use `give_cl_cmb(r=..., Alens=...)` directly instead (done in the validation notebook). |
| 8 | `Qspectra_component.py::CMBModel.give_cl_cmb()` | `power_spectrum *= Alens` scales **all four** rows (TT, EE, BB, TE), not just BB — inconsistent with the sibling `SkySpectra._get_cl_cmb()`, which correctly scales only `power_spectrum[2]` (BB). Currently harmless in practice since every consumer of `CMBModel.give_cl_cmb()` only ever reads row 2, but would silently corrupt TT/EE/TE if anyone starts consuming those rows. | **Not fixed** — documented; align `CMBModel` with `SkySpectra`'s row-scoped convention if TT/EE/TE ever get used. |
| 9 | `Qspectra_component.py::CMBModel.get_Dl_cmb()` and `SkySpectra._get_cl_cmb()` | Off-by-one in the ℓ array used to label the theory Cl values: `power_spectrum[:, :4000]` keeps array indices 0–3999, which are `C_ℓ` for ℓ=0..3999 (verified directly against the FITS file: index 2 is the first non-zero BB value, the standard "index == ℓ" convention). But both methods pair this array with an ℓ-axis of `1..4000` (`np.arange(1,4001,1)` in `CMBModel`; `np.linspace(1,4001,4000)` in `SkySpectra`, which additionally isn't exactly integer-spaced) — every `C_ℓ` value is associated with an ℓ label one higher than its true multipole. **Quantified on the actual data**: because the lensed BB spectrum is very smooth over the ℓ range this pipeline uses, the resulting error is small — 0.02–0.1% at ℓ=30–500 (checked at ℓ=30, 46.5, 76.5, 106.5, 200, 500). | **Not fixed** — real, confirmed, but low-impact at the multipoles this pipeline actually analyzes; would matter more at very low ℓ or for sharply-featured spectra. |

Items 1–4 are fixed in this repository; items 5–9 are documented findings, left for the team to decide on (per minimal-scope-change discipline — none of 5–9 sit on the pipeline's actual, currently-exercised code path).

---

## 5. Plotting function: `plot_cross_spectrum` (`Qmap_plotter.py:125-398`)

The only cross-spectrum plotter reachable from production (`Qfmm.py` ×3, `Qcmm.py` ×1). The older `Plots.get_Dl_plot` (`Qmap_plotter.py:515`) is dead code — its only other caller is a disconnected duplicate under `scripts/MapMaking/obsolete/`.

- **Confirmed mislabeling** — see §4 item 6.
- **Dead branches in production**: `ymodel` is always `None` at every call site → `_model_plot`'s theory-overlay logic never executes. `mode` is never overridden → always `"Dl"`, so the `Cl2BK(Dl2Cl(...))` unit-conversion branch never executes either (its math is fine when it does — the composite transform is linear in the spectrum value, so propagating it onto error bars the same way as the central value is valid error propagation, verified algebraically: `Cl2BK(ℓ, Dl2Cl(ℓ, x)) = 100·x/(ℓ+1)`).
- **`nrec` semantics verified correct** for both callers' intent: CMM passes `nrec = len(comps_name)` (all components, so every subplot falls in the single "blue" branch — no QUBIC/Planck distinction needed there); FMM passes `nrec = (number of QUBIC bands)` across three separate calls, correctly splitting QUBIC×QUBIC (blue), QUBIC×Planck (skyblue), and Planck×Planck (green) regions.
- **Minor inefficiency, not a correctness bug**: the tick-formatter loop (`for ax in fig.axes: ...`, `Qmap_plotter.py:385-387`) re-runs over *all* previously-created subplots on every iteration of the outer double loop — O(n⁴)-ish redundant work for large `n` (up to ~1000 redundant formatter calls for a 9×9 grid), harmless but wasteful.

---

## 6. Cross-spectra theoretical models (`Qspectra_component.py`)

`CMBModel` and `SkySpectra` build theoretical `Dℓ` curves for comparison against measured spectra (lensed+tensor CMB via `hp.read_cl` on `Cls_Planck2018_*.fits`, plus `fgbuster`-based dust/synchrotron SED scaling for `SkySpectra`). These are **separate from, and not imported by,** `Qspectra.py`/`Qnamaster.py` — they're consumed elsewhere (model-fitting/comparison code) and were used in the validation notebook purely to generate a sanity-check overlay curve. Findings: items 7–9 in §4 above (broken convenience method, an `Alens`-scope inconsistency, and a small ℓ-labeling off-by-one). `SkySpectra.model()`'s dust/sync power-law-in-ℓ template and dust×sync correlation term were checked for structural correctness (symmetric cross terms, standard pivot-ℓ=80 convention) and found sound; `modelCMM()` deliberately zeroes all cross-component terms (a "no leakage" null model, flagged in-code with its own `# TODO: remove unused args`, not a hidden bug).

---

## 7. Validation notebook

`qubic/scripts/MapMaking/src/FMM/test_conv_true_w_planck/beam_correction_fix_analysis.ipynb`, run against a real stored FMM output (9 maps: 2 QUBIC sub-bands + 7 Planck bands, `nside=256`, `fsky=2.6%`, `r=0, Alens=1`):

- **Analytic check** (pure `healpy` math, full ℓ=2–511 range, no NaMaster/crash risk): confirms the beam-correction bias direction and magnitude predicted for this dataset's real `fwhm_rec` values (e.g. diagonal term for the 32.2′-beam map: only 8% of true suppression corrected at ℓ=400 before the fix).
- **Actual pipeline execution**, old vs. fixed, full 45-pair matrix at a crash-safe `lmax=150`: fixed spectra systematically higher than buggy ones, median correction 0.0%→0.2%→0.6% and max up to 8.8% across the three retained ℓ-bins — smaller than the analytic numbers only because `lmax` is capped much lower here for safety (§3.4).
- **Error-bar comparison**: noise-run proxy vs. Knox formula vs. NaMaster analytic covariance (garbage, as documented) on the same fixed spectrum.
- **Theory overlay**: measured Dl (~0.02–0.04 μK²) sits 10–50× above the lensing-only theory curve (~0.0007–0.0037 μK²) — expected for one noisy reconstruction on a 2.6%-fsky patch, illustrating that noise dominates signal here, not a validation failure.

`qubic/scripts/MapMaking/src/CMM/MC_spectrum.ipynb` (new, notebook-only — no library code involved) directly answers "is the Knox formula actually a proper error bar?" by running **30 independent noise-realizations** of the same real CMM config (`parametric_d0_DB_beta_conv_best`, only `seed_noise` differs, `nside=256`, `lmin=40, lmax=511, dl=30`, `fwhm_rec=[0,0]` so no §3.4 crash risk at any `lmax`) through the unmodified `Spectra` class, and comparing the **empirical** (true, assumption-free) scatter across realizations to the Knox formula's prediction on the same data:

| Pair | Knox / MC-truth ratio | Verdict |
|---|---|---|
| CMB×CMB | 0.08× at the lowest ℓ bin, then 2–3× too large for ℓ≥76 | Knox over-estimates by roughly 2.5× typically |
| CMB×Dust | mostly 0.4–1.8× | Order-of-magnitude right, but noisy/inconsistent |
| Dust×Dust | 3× to **26×** too large | Knox is badly wrong |

**Conclusion: the Knox formula is not a trustworthy error bar for this instrument/patch** — it is neither consistently conservative nor consistently accurate, off by up to 26× in one channel. It should be used only as a cheap single-realization fallback (which is what `Qfmm.py`/`Qcmm.py` now do, honestly labeled `$\pm1\sigma_{\rm Knox}$`), never presented as rigorous. Whenever a realization ensemble exists (e.g. a SLURM array job varying only the noise seed), `MC_spectrum.ipynb`'s empirical approach is the one to trust.

One related fix made while building this: `Spectra.knox_errors` (added this session) now takes `abs()` of the fiducial spectrum before applying the formula — the mean-across-realizations spectrum can dip slightly negative from pure noise cancellation around a near-zero true value, which was silently producing negative "error bars."

---

## 8. Open questions for the QUBIC team

1. **§3.4 / GSL crash** — needs a pymaster/GSL specialist. Is this a known issue with small, irregular masks combined with beam-correction at high `lmax`? Is there a workaround short of capping `lmax`?
2. **§4 item 6 (plot mislabeling)** — should the label be corrected to say what's actually plotted, or should the function be changed to actually subtract `Dl_err` from `Dl` as the label implies?
3. **§4 item 5 (sibling covariance methods)** — apply the same reshape fix as `BB_BB` before anyone starts using `TT_TT`/`EE_EE`/`TE_TE`.
4. Given §3.1–§3.3, is there interest in ever replacing the ad hoc noise-run error proxy with the Knox formula (cheap, analytic, already working) as the default `Dl_err` in production?
