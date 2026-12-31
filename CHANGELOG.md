# Changelog

## 1.9.3

Fixes found by a review of the whole code, with simulations and runs with K2 (`tests/test_fixes_1_9_3.py`).

### Fixed: results (abundances and errors can change)

* `NORM = 2`: the continuum between the windows is a straight line fitted to the windows within 4 A (at least two on each
  side), weighted with their distance and number of pixels. Before, a cubic through all the windows, which followed their
  noise and amplified it in the gaps. In simulations at S/N = 100 with the windows of real stars, the error of the continuum
  at the lines is 0.1-0.2% (median; before 0.3-0.5%) and at most 0.4% (before 6%). A warning when the nearest window is
  more than 10 A from the line.
* `NORM = 2` with a shift of the spectrum (`NPIX_RV`, or `wa` in interactive mode): the spectrum is normalized again
  after the shift. Before, the windows were on the pixels of the spectrum before the shift.
* `NORM = 1`: the observed spectrum is set to the level of the synthetic at its continuum points, not to 1. It matters
  when the window has no real continuum.
* `NORM = 0` and `1`: the SNR is measured on the pixels without lines in the synthetic, or on the residuals if there are
  few. Before, the lines counted as noise: SNR 0.1-0.9 of the true one, and errors too large. At R ~ 7000 it is
  uncertain by 30-50%, and at R ~ 3000 the window has too few pixels: there the SNR is as before (0.2-0.8 of the true one).
* `ISOR`: the ratios below 1 are measured (6Li/7Li, 151Eu/153Eu); before, the search stopped at 1. The first synthetics are
  the starting ratio and its neighbours in a fixed list that is about even in the fraction of the isotopes. Ratios below 10
  have 2 decimals (3 below 0.1); before, integers. An upper limit (flag -8) now means that the lighter isotope is not detected.
  A starting ratio of 0 is an error (K2 ignored it).
* Search of the chi2 minimum: from its position, not from the slope of the chi2 at the ends of the synthetics. With an
  irregular chi2 (molecular bands, blends) lines with a good minimum were rejected as out of limit.
* The interpolated flux of the synthetics is at least 0.001: in very strong bands it was negative, with a false minimum.
* Sigma-clipping: the dispersion is at least half of the scatter of the Fe I lines. With 3-5 lines the MAD is often much
  smaller than their scatter by chance, and good lines were rejected.
* A line for which K2 gives no equivalent width (not in the linelists: wrong wavelength or element) is rejected with flag
  -3 and a message. Before, the abundance of whatever is in the fit region was used.
* `AUTO_RES`: the resolution estimated from the line is kept only if the fit improves.
* `ROTAT`: the error of v sin i is at least `ROT_STEP`/sqrt(12) (it was 0 with a coarse step).
* The same wavelength twice in the linelist for `ABU2` or `ROTAT`: the columns of the first row, not of the last.

### Fixed: interactive mode

* `y` with the chi2 minimum at the edge of the synthetics: a warning; a second `y` accepts it.
* `aw` with a window already present, or without pixels, stopped the line with an error. `aw` and `dw` keep the factor of `c`.

### Input

* FITS spectra: any extension of the name (recognized from the content, also `.fits.gz`), image extensions, tables
  with wavelength and flux columns (ESO products), units nm and micron, logarithmic wavelengths. Of an image with
  several rows only the first is used, with a warning (before, all the rows were joined). A warning if the wavelengths do not seem in A.
* `input.salvador`: warnings for rows without `=`, keywords given twice and `ROT_NMC` < 2; `nan` is an error.

### Tests and data

* The synthetics needed by the new results were computed with K2 and added to the test cases, which now include the
  parameter errors of `ABU2` with logg + 0.10. `tutorial/expected` updated.

## 1.9.2

* Fixed: with the SciPy versions for Python 3.10 and 3.11, a line with fewer than 4 pixels in the region of the fit stopped
  with an error and was skipped. The width of such a line is now not measured, as already with the newer SciPy. The
  results of the other lines do not change.

## 1.9.1

Fixes found by reading the whole code and testing it on wrong or unusual input (`tests/test_fixes_1_9_1.py`).

### Fixed: results

* `AUTO_RES` did nothing, without a message, when line/R > 1 A (R = 3000; R = 7000 above 7000 A, or above 5600 A
  with an input R 20% too low): the first guess of the width was outside the limits of the fit. The limit is now
  the larger of 1 A and 2 line/R. When the width cannot be measured, a message says that the input value is kept.
* `AUTO_RES`: the errors due to Teff, logg and vt are computed with the resolution found for the line. Before, it was
  estimated again in each of these fits, and its change hid a part of the error.
* The equivalent width (EW, EWR, COG slope) did not include the abundance variations of the star (its file in
  `lista.stars`): they are now the same as in the synthetic spectra. The abundances from the fit do not change; the
  selection of the lines by EWR and SLOPE can.
* `linelist.xkur` with relative names and `NPROC` > 1: the parallel processes did not find the linelists, and the
  synthetic spectra had no lines. **Delete `synth_out/` if you used relative names in parallel.**
* `NORM = 2`: after the sigma clipping of the continuum windows, the groups of 1 or 2 pixels are not used (unless
  the window has no larger group). They could move the continuum at the line by several per cent.
* `NORM = 2` with fewer than 2 continuum windows within 50 A of the line, or with a file that cannot be read: the
  line was measured on the spectrum without normalization. In automatic mode it is now skipped, with the reason.
* Window of the synthetic spectra (`line_analysis.fit_window`): with asymmetric edges, one of them could be outside
  the synthetics. The margin is now at least 3 sigma of the instrumental profile (it was always 1 A).
* The search of the abundance reaches `LIMIT_ABU` on both sides, also when the first synthetics are on the wrong side.
* ROTAT: with `ROT_MIN` > 0, a best fit at `ROT_MIN` is an upper limit; a warning when the abundance is at the edge of
  `ROT_ABU_SPAN`.
* Names of the synthetics: `ABS` abundances of opposite sign (0.50 and -0.50) had the same name.
* `salvador-merge --flags recalc` rejected the MOLEC and ABU2 lines by their fit quality, which salvador does not do.

### Fixed: files

* A spectrum named `<star>.fit` was overwritten by the results. The star is now skipped, with a message.
* The results of a star with `_cl_` in its name (or starting with `guess`) were deleted at the end of the run.
* The star `00123` was written as `123` in `abundance_final.txt`.
* Spectra with repeated or decreasing wavelengths: sorted, and the repeated pixels averaged, with a warning.
* FITS spectra with both `CD1_1` and `CDELT1`: `CD1_1` is used.
* Comments at the end of a row of `lista.stars` and of the linelist were counted as columns (no parameter errors, ABU2
  lines skipped); a comment in the file of the continuum windows stopped the run.
* A linelist without lines, or a resolution written as 18000.0, stopped the run.
* After a run interrupted while K2 was writing a synthetic spectrum, the next run stopped with an error: the files left in
  the folder are now deleted and the spectrum is computed again.
* A spectrum in two rows of `lista.stars`: each row has its own parameter errors, and there is a warning.

### Added

* Checks of the values of WINDOW, SCLIP, LIMIT_ABU, AUTO_RES, NPIX_RV, EP_MIN, EP_MAX, ROT_MIN, ROT_MAX, ROT_ABU_SPAN and
  ROT_NMC, and a warning for `AUTO_RES` with `PATH_SYN` (not used).
* A line in a gap of the spectrum is skipped with a message (before, 99.99 without the reason).

## 1.9.0

### Changed

* ISOR, error of the fraction of the minor isotope x = 1/(ratio + 1) (`fitting.isor_sensitivity`): the largest
  of the error from the noise of the pixels (the only one before) and the scatter of the fractions found by
  moving the line profile of the minor isotope along the residuals of the best fit in the window, outside the
  fit region. It includes the residuals correlated between pixels (blends, lines missing in the synthesis,
  continuum). On the 33 stars of Spite et al. (2006) it is 2.8 times larger (median). x is measured from the
  best fit instead of from the synthetic without the minor isotope.
* ISOR, ratio of a star (`summary.isor_star_ratio`): from the weighted mean of x of all its lines, also those that
  alone give a limit, with an error enlarged when the lines disagree. Before, the mean ratio of the lines
  with a detection, or the largest lower limit. The minor isotope is detected when x >= ISOR_NSIG times its error.
* `ISOR_NSIG`: default 2 (before 3, with the smaller errors).
* `<star>_isor.fit`: new columns X and eX; eMC is now eISOR (from eX); the parameter errors are changes of x
  (dX_Teff, dX_logg, dX_vt), also for the limits, with two K2 synthetics each. `abundance_final_isor.txt`: new
  columns X and E_X. In grid mode the files and the mean ratio are as before.
* Error of a species with two or three lines (`summary._clip_and_average`): the scatter of the lines is not
  taken smaller than that of the Fe I lines of the star (with at least 10 of them); otherwise the error is not
  smaller than the Monte Carlo errors combined. With two lines, sigma/sqrt(N) covers the true error in 50% of the
  cases instead of 68%, and it can be 0.

### Fixed

* ISOR: the synthetics are interpolated linearly in x, to which the depth of the lines of the minor isotope is
  proportional, and no longer in the ratio. With synthetics 10 apart, a ratio of 12 was measured as 13.
* A species with 10 or more lines in the linelist and only one line kept had an error of 99.99 (no Monte Carlo
  for these species): now the error from the noise of the profile, SIGFIT max(1, QFIT) (`summary.line_errors`).

## 1.8.0

### Added

* ISOR: lower and upper limits of the isotopic ratio. Before, the ratio of the chi2 minimum was
  always given as a measurement, also when the lines of the minor isotope were below the noise (the
  ratio then followed the noise) and when the observed feature was stronger than all the synthetics
  (the ratio was 1, where the search stops). For the final fit of each ISOR line salvador now
  computes two more K2 synthetics, without the minor isotope (ratio 10000) and at the ratio 4, and
  fits the fraction of the minor isotope x = 1/(ratio + 1) by least squares, with the profile linear
  in x (`fitting.isor_sensitivity`); its error is 1/(SNR sqrt(sum D^2)), as `sigma_fit`, times the
  fit quality Q when Q > 1. With the new keyword `ISOR_NSIG` (default 3; 0 = not used, as before):
  * x < ISOR_NSIG sigma: the minor isotope is not detected and the ratio is a lower limit,
    1/(max(x, 0) + ISOR_NSIG sigma) - 1 (flag -7 in `<star>_isor.fit`); a lower limit below 1 does
    not constrain the ratio and the line is rejected (flag -3);
  * detected with the chi2 minimum at the ratio 1: an upper limit, 1/(x - ISOR_NSIG sigma) - 1, at
    least 1 (flag -8);
  * a line whose chi2 still decreased towards higher ratios after the iterations (before: rejected,
    'Out of limit of calculation') is a lower limit when the minor isotope is not detected.
  Limits have no Monte Carlo error (99.99) and no parameter errors, and are not used in the mean
  ratio. `abundance_final_isor.txt` has the new column LIM: D (mean of the measured lines), LL (no
  measured line: the largest lower limit), UL (the smallest upper limit) or - (no line). The plot of
  a limit shows `ISOR (X) > value` or `< value` (`fitting.isor_limit`, `summary.isor_star_limit`,
  `line_analysis.classify_isor`). Not in grid mode (no K2), nor in the parameter-error reruns.
  On the UVES spectra of the extremely metal-poor giants of Spite et al. (2006) (13CH at 4230.30,
  4231.45, 4236.55 A; 33 stars, 99 features), the ratio of each feature with the minor isotope
  detected does not change (41 features); 25 features measured before (ratios 1-113, mostly in stars
  without CH lines or with weak ones) are now limits, as are 25 features rejected before, and the
  mean ratio of a star changes when some of its features become limits.

### Fixed

* `abundance_final_isor.txt`: a species without measured lines had the ratio written as 100 (99.99
  with 0 decimals); now 99.99, as in `<star>_isor.fit`.

## 1.7.2

### Fixed

* Sigma-clipping of the line abundances (`SCLIP`): one pass. It was repeated up to five times (the
  default of astropy's `sigma_clip`, never set). With the median and the MAD, which the outliers do
  not affect, each further pass computes the MAD without the tails removed by the previous one, so
  the cut narrows and good lines are discarded, and the error of the mean is too small. With
  `SCLIP = 2`, of 60 lines with Gaussian errors about 5 were discarded instead of 3; in the 7 NGC
  6749 giants (PEPSI, 51-58 Fe I lines) 3-16 lines instead of 3-9, with [Fe/H] changing by up to
  0.03 dex. With `SCLIP = 3` (as in the tutorial) the results do not change. The number of passes
  is `SCLIP_PASSES` in `summary.py`; the clipping is still done only from 3 lines.

## 1.7.1

### Fixed

* Abundances too low because of the sampling of the synthetic spectra. The broadened synthetic
  spectra were interpolated at the centres of the observed pixels, while a detector integrates the
  flux over each pixel: when the pixel is not much smaller than the resolution element the observed
  lines are shallower than the synthetic line with the same abundance. The synthetic spectra are now
  averaged over each pixel (new function `to_pixels`: the exact mean of their linear interpolation
  between the edges of the pixel, halfway to the adjacent pixels; `pixel_edges`), in the chi2, in
  `sigma_fit`, `Q`, the Monte Carlo error, the best-fit file (`bestfit_*.txt`) and the chi2 plot.
  `docs/FUNCTION_MAP.txt` lists the two new functions.
  On noiseless simulated spectra of a metal-poor giant (Teff 4500 K, logg 0.7, [M/H] = -1.5; 46 Fe
  lines, 5000-6000 A), at R = 140000 with 4 pixels per resolution element (ESPRESSO) the mean
  difference from the true abundance goes from -0.010/-0.014 to -0.001/-0.002 dex (Fe I) and from
  -0.015 to -0.005 (Fe II, 8 lines); with 8.7 pixels per resolution element (R = 45000) the effect
  was already below 0.001 dex.
* Abundances too low between the synthetic spectra of the fit. The fine grid (steps of 0.01 dex)
  interpolated the flux linearly between synthetic spectra 0.2 dex apart; on the linear part of the
  curve of growth the depth grows as 10^A, so between two synthetic spectra the interpolated lines
  were slightly too deep and the abundances up to 0.005 dex too low (0 when the abundance is that of
  a synthetic spectrum). Now ln(depth) of each pixel is interpolated quadratically through the three
  synthetic spectra of the fit (`interp_in_abundance` with `kind = 'cog'`, constant `ABU_INTERP`),
  exact on the linear part of the curve of growth; pixels with a depth below 1e-4 (continuum) stay
  linear in the flux. The Monte Carlo uses the same interpolation inside the range of the synthetic
  spectra (outside, ln(depth) was already extrapolated linearly, so the two now join). The
  isotopic ratios (`ISOR`) and `ROTAT` keep the linear interpolation, and `ROTAT` the sampling at the
  pixel centres. Same simulated spectra, R = 45000: from -0.004/-0.006 to 0.000 dex at the
  abundances between the synthetic spectra.

Both together, on the same simulated spectra: the bias of the mean Fe I abundance is at most
0.002 dex at R = 45000 and 140000 (1.7.0: -0.005 and -0.012). The time of the analysis does not
change. Tutorial (`tutorial/expected/` updated): [Fe/H] unchanged (-1.58; three Fe I lines change by
0.01 dex), A(Al) +0.01 dex; A(Ti) +0.01 dex, so Ti I 7767.4 A goes from EWR -6.01 to -6.00 and is now
used (3 Ti lines instead of 2, [Ti/Fe] from 0.39 to 0.43); `Q` changes by up to 0.04. Test cases:
A(Ti) +0.01 dex in the tutorial subset, A(Fe) and A(Mg) -0.01 dex in the `ABU2` case.

### Tests

* New `tests/test_sampling_and_interpolation.py`: pixel edges (also across the gap between the
  two regions of `ABU2`), pixel means against the exact mean of a Gaussian line, pixels in any order,
  interpolation exact on the linear curve of growth.
* Expected files of the tutorial subset and of the cases `ABU2` and `MOLEC` updated. The synthetic
  spectra of the new abundances were computed with K2 and added to the caches (`synth_out.tar.gz`)
  of the tutorial subset (Ti 7489.6 A: the best fit and +-0.2 dex) and of `ABU2` (Mg 8806.8 A: the
  model and the models with Teff + 100 K and vt + 0.1 km/s, as for 1.7.0); the case `ABU2` no longer
  uses synthetic spectra interpolated by the stand-in for K2 (`FAKE_K2_INTERPOLATE`).

## 1.7.0

### Fixed

* Monte Carlo error of a line (eMC, used as internal error of the species with fewer than 10
  lines). The simulated observations (best fit + noise 1/SNR) are now sampled as the observed
  spectrum, and the whole distribution of the results is used. Before: (1) the noise was added on
  the points of the synthetic spectrum, often finer than the observed pixels (5.7 points per pixel
  for PEPSI at 8800 A, 3.9 for GIRAFFE HR18), i.e. a simulated spectrum with a SNR higher by the
  square root of that factor; (2) only the first region of `ABU2`; (3) the abundances only
  between the two synthetics next to the best one (+-0.1-0.2 dex), so the error of the weak lines
  was capped at ~0.1 dex; (4) the error was the standard deviation of the 90% central results,
  0.79 times the error for Gaussian errors. Now: the observed pixels of all the chi2 regions; the
  abundances within abu_fin +- 5 sigma_fit (at least 0.2 dex), doubled up to +-2 dex while more
  than 1% of the results are at the edges, with the synthetics extrapolated outside their range
  (the depth exponentially: exact on the linear part of the curve of growth); the error is half
  the 16-84% range of the results, with a warning when one of them is at an edge (lower limit,
  e.g. a line not detected). With the photon noise alone eMC agrees with sigma_fit (median ratio
  1.00, 16-84% 0.91-1.10, in the 445 lines of the M3 giant 769 and the 429 of the NGC 6749
  giants), and is larger for the very weak lines, whose error is asymmetric. It was 0.86 sigma_fit
  for the M3 giant (UVES, 1.1 synthetic points per pixel), 0.45 for M54 (GIRAFFE) and 0.34 for
  NGC 6749 (PEPSI), and at most 0.12 dex: e.g. for Si I 7742.7 in the NGC 6749 giants it goes
  from 0.05-0.12 to 0.23-0.51 dex. The Monte Carlo of the isotopic ratios uses the observed pixels
  and the ratios of the fit.
* Monte Carlo error: two errors besides the photon noise. (1) The noise of each pixel is
  multiplied by max(1, Q) (QFIT, 1.6.0): residuals of the fit larger than the noise (model
  mismatch, noise correlated between pixels) are simulated as noise. (2) The error of the
  continuum level: each simulated spectrum is divided by 1 + e, e drawn with the error of the
  continuum at the line due to the noise of the pixels used by the normalization (new function
  `continuum_sigma`): `NORM = 2`, exact, from the pixels of each continuum window and the
  interpolation between the windows; `NORM = 1`, the median of the continuum points; `NORM = 0`,
  not known (0). Test on the 81 lines measured in both UVES spectra of the omega Cen giant 43241:
  the differences between the two spectra divided by the predicted error have a standard
  deviation of 2.00 with the photon noise alone and 1.07 with both errors. eMC / sigma_fit,
  median (16-84%): 2.67 (1.43-6.17) for the M3 giant 769 (median Q 2.7, continuum error 0.001),
  1.37 (1.14-2.02) for the NGC 6749 giants (median Q 1.1, continuum error 0.005). sigma_fit
  (selection `SIGMA_FIT_MAX`) is not changed. The time of the analysis does not change (12-25 ms
  for each Monte Carlo). In the test cases eMC goes from 0.01-0.02 to 0.03-0.05 (M54 HR18 and the
  `ABU2` case) and from 0.01 to 0.14 (C of the CH band at 4323 A, GIRAFFE LR2).
* `SOLAR_REF` changed the absolute abundances, not the ratios. The chosen column of
  `solar_abu.txt` was used also for the abundance of the element in the model atmosphere, so with
  `SOLAR_REF` = 3-5 A(X) moved by A_ref(X) - A_CL(X) for the same fit (with 5, Asplund et al.
  2009: K -0.08, Fe -0.02, Ti +0.02 dex) and [Fe/H], [X/Fe] did not change. Now A(X) (`ABU` of the
  `.fit` files, `A_ABS` of `abundance_final.txt`) are always on the solar scale of the model
  atmospheres and of the synthetics of K2 (Caffau & Lodders, its only chemical mixture), and
  `SOLAR_REF` is the reference of the ratios, as in `salvador-merge`. Without Fe I lines, [Fe/H] is
  the Fe of the model, A(Fe) = 7.52 + [M/H], on the `SOLAR_REF` scale ([M/H] + 0.02 with 5).
  Nothing changes with the default `SOLAR_REF = 2`.
* `ISOR`: a line starting at the ratio 7 stopped with an error (IndexError) when the observed line
  was between the synthetics of 7 and 5: the first grid had the ratio 7 twice (now 7, 6, 5). The
  reruns for the errors on the parameters start at the ratio found, so they could fail in the same
  way (errors 99.99). In automatic mode, and with the command `f`, a synthetic below the ratio 1
  was computed with the ratio 1 again (two synthetics with the same ratio: division by zero in
  the interpolation): now no synthetic is added and the ratio 1 is the result, as when the first
  fit gives 1.
* With K2 (no `PATH_SYN`), a run without `linelist.xkur` computed synthetic spectra without lines
  (K2 skips the missing linelists without errors): every line was 'Out of limit', and these
  synthetics, kept in `synth_out/`, were used again after `linelist.xkur` was added. The run now
  stops at the start if `linelist.xkur` is missing or lists no linelist, and a warning names the
  files it lists that do not exist or are empty.
* `input.salvador`: `SOLAR_REF` (2-5), `PLOT_TYPE` (0-2), `VERBOSE` (0, 1) and `NPROC` (1 or more)
  are checked. Before, `SOLAR_REF` 1 or 6 and `PLOT_TYPE` 3 stopped every line with an error,
  `VERBOSE = 2` was taken as 0 and `NPROC = 0` as 1. A missing `OBS` file stops the run with a
  message (before: a Python traceback).
* `tutorial/expected/`: the results of this version for the tutorial as it is distributed
  (`lista.stars` with 12 columns, no errors on the parameters). They were those of 1.4.0 with the
  errors on the parameters, so since 1.5.0 the comparison of the README (`salvador-regression`)
  gave differences instead of ALL RESULTS IDENTICAL.
* `docs/FUNCTION_MAP.txt`: the functions added since 1.4.0 (16) and the updated descriptions.

## 1.6.0

### Added

* Quality of the fit of each line: Q = rms(observed - best fit) x SNR on the pixels of the chi2
  region (the best fit is the K2 synthetic at the final abundance, or with `CALC_BEST = n` the
  synthetics of the fit interpolated at it). Q ~ 1: the best fit reproduces the profile within
  the noise; Q >> 1: it does not (a blend, bad pixels or emission spikes, a failed normalization,
  a wavelength shift, or a profile that the synthetic cannot reproduce), and sigma_fit, which
  assumes residuals = noise, is too small. Not computed for `ISOR`.
* `.fit` files: new column `QFIT` (Q, 99.99 when not available) after `SIGFIT`, the flag -6 (REJ.
  FIT QUALITY) and the line in the header. The files of the previous versions are still read and
  merged (QFIT 99.99).
* Keyword `Q_MAX` (default 5; 0 = not used): a line with Q > `Q_MAX` is not used for the
  abundances (flag -6). It is checked after the EWR and before `SIGMA_FIT_MAX` and
  `COG_SLOPE_MIN`, for the lines of `ABU`, `ABU_GF`, and `ABUF`. Unlike the saturated lines (flag
  -4), the lines with flag -6 are not used also when they are the only ones of their species: a
  note is printed for such a species. A warning is printed for the lines used with Q > 5 (when
  `Q_MAX` is larger, or 0).
* `salvador-merge`: `--q-max` (default 5, 0 = not used) for `--flags recalc`.

Tested on the giant of M54 (GIRAFFE HR18), the 7 PEPSI giants of NGC 6749 and two UVES spectra of
the Omega Cen giant 43241: the median Q of the usable lines is 0.9-1.3 for PEPSI and M54 and 2.2-2.7
for UVES (1.6-2.1 with `NPIX_RV = 2`: the lines are shifted by a few tenths of km/s), and Q grows
with the strength of the line (median ~3 for EW > 150 mA). With `Q_MAX = 5` no line is rejected in
M54, 5 of ~400 in NGC 6749 (e.g. emission spikes in the fit region of 7r Fe I 8598.8, used before;
a failed normalization at 7r 7723.2) and 18 of 276 in the UVES spectra (e.g. a failed
normalization at 4647.4, A(Fe) = 8.0; lines with Q > 5 in both spectra, probably blends). [Fe/H]
changes by 0.01 dex at most. Q is relative to the noise: at SNR ~ 200, Q = 5 is an rms of 2.5%, so
in high-SNR spectra also small mismatches reject a line (K I 7699 of the UVES spectrum, Q = 6.6, an
asymmetric blue wing: no K abundance, with a note); use a larger `Q_MAX` if needed.

### Fixed

* Plots: the tick labels of the wavelength axis of the zoom panel overlapped in the narrow fit
  regions of the weak lines (e.g. 4642.20, 4642.25 and 4642.30 in the 0.25 A region of Sm II
  4642.2), and the ticks coincided below 0.2 A. The step of the ticks (0.01-2 A) is now chosen so
  that the labels, centred on them, do not overlap and stay inside the panel (one tick if no step
  gives two).
* Errors due to the atmospheric parameters of a line with an initial variation of the abundance in
  the linelist: the fits with the changed parameters started from the model abundance + (A - abu0),
  i.e. without the initial variation (e.g. for Li of a Li-rich giant, +3 dex in the linelist,
  A(Li) = 3.09: from A(Li) = 0.09), and needed many steps or went out of limit (error 99.99). They
  start from the final abundance again (in that star: d_Teff = 0.26, d_logg = 0.03 instead of 99.99).
  The lines without an initial variation are not affected.
* A synthetic spectrum of `synth_out/` that cannot be used is deleted and computed again, with a
  warning: before, a file left empty or truncated by an interrupted run (e.g. stopped during the
  synthesis of the whole spectrum for `NORM = 2`) was reused by every later run, and the lines that
  needed it stopped with an error (e.g. `ValueError: not enough values to unpack`). The file must
  have two numeric columns, increasing wavelengths, and cover its spectral range (the K2 synthetics
  cover it within 0.015 A). A synthetic just computed by K2 that cannot be used stops the line with
  an error message.

## 1.5.0

### Added

* Selection of the lines by the sensitivity of their profile to the abundance: keyword
  `SIGMA_FIT_MAX` (default 0.20 dex; 0 = not used). For each line salvador computes the error of the
  abundance due to the noise of the profile, sigma_fit = (1/SNR) / sqrt(sum_i (dF_i/dA)^2), from the
  synthetics at the best abundance +- 0.2 dex (K2, with `CALC_BEST = y`; otherwise those of the fit,
  interpolated in abundance) on the pixels of the chi2 region, and the SNR measured near the line. A
  line with sigma_fit > `SIGMA_FIT_MAX` is not used for the abundances (new flag -5, REJ. PROFILE
  SENSITIVITY): its profile hardly changes with the abundance. It works also with a grid of
  synthetics. It is applied to the lines of `ABU`, `ABU_GF`, and `ABUF`, as the other selections.
* `.fit` files: new column `SIGFIT` (sigma_fit, 99.999 when not available) after `SLOPE`, the flag
  -5 and the selection in the header. The files of the previous versions are still read and merged.
* For Fe I, salvador prints the mean abundance of the saturated lines (COG slope < 0.35) minus that
  of the other usable lines, with its error, and a warning when they differ by more than twice the
  error: the saturated lines are more sensitive to the microturbulence and to the damping.
* `salvador-merge`: `--sigma-fit-max` (default 0.20, 0 = not used) for `--flags recalc`;
  `--slope-min 0` (or 0 as the answer) does not use the COG slope.

### Changed

* `COG_SLOPE_MIN` is optional, without default (before: 0.35): the saturated lines whose profile
  still changes with the abundance are used. In a giant of M54 (Teff 4248 K, logg 0.77, [M/H]
  -1.54, R = 18000, HR18) the six Fe I lines rejected by the slope in 1.4.0 (S = 0.20-0.30) have
  sigma_fit = 0.012-0.017 dex, as the unsaturated ones: their core still changes by ~0.05 (about 10
  times the noise) for +-0.2 dex. They give an abundance lower by 0.16 +- 0.07 dex than the other lines
  (a sign of a slightly too high vt, or of the damping): the new check prints it. With
  `COG_SLOPE_MIN = 0.35` the selection of 1.4.0 is obtained (plus `SIGMA_FIT_MAX`).

### Fixed

* SNR near a line (used by the Monte Carlo errors and by sigma_fit): DER_SNR (Stoehr et al. 2008),
  the median flux divided by the noise from the median of |2 f_i - f_(i-2) - f_(i+2)|, within each
  continuum window with `NORM = 2`, and on the flux within +-20 A with the other normalizations (or
  when no window is within +-20 A); the mean/std of the 3-sigma-clipped pixels only with fewer than
  10 differences. Before: the mean/std of the pixels, so a bad pixel or a structure in a window (a
  weak line, a wave of the normalization), or the lines within +-20 A with the other
  normalizations, gave a much lower SNR, hence larger Monte Carlo errors and sigma_fit. The
  abundances do not change. In the M54 giant the SNR goes from 110-160 to 175-250 (from 23 to 150
  at 7852-7855 A: Monte Carlo error of Ti I 7852 from 0.09 to 0.01 dex). In the PEPSI giant 1r of
  NGC 6749 the window 8779.7-8789.8 A holds a structure (flux 0.70-1.15) and the SNR of Fe I 8793
  goes from 9.5 to 79 (sigma_fit from 0.26 to 0.03 dex: the line is used). In the test cases ISOR
  (CS 29497-034, `NORM = 2`) and ABU2 (`NORM = 1`) the SNR goes from 4 to 50 and from 33 to 146.
  The noise is assumed uncorrelated beyond 2 pixels: in strongly oversampled spectra the SNR is
  overestimated.

## 1.4.0

Needs the version of K2 of November 2026 (or later): its `eqw` writes in `info_ew.txt` the slope
of the curve of growth of the line, S = d log(EW/lambda) / d A(X), computed with A(X) +- 0.1 dex
(5 columns: wavelength, EW, EP, log gf, S). With an older K2 the run stops with the message
"salvador needs EW file with the COG slope".

### Added

* Selection of the strong lines by the slope of the curve of growth: keyword `COG_SLOPE_MIN`
  (default 0.35). A line with S < `COG_SLOPE_MIN` is not used for the abundances (new flag -4, REJ.
  COG SLOPE), unless its species has no other usable line (see below). The default comes from the
  curves of growth of 954 Fe I lines of a metal-poor giant computed with K2 (Teff 4500 K, logg
  0.70, [M/H] -1.5, vt 2.0 km/s): a line leaves the linear part
  between S ~ 0.9 and 0.35 (largest curvature at S ~ 0.67); S = 0.35 corresponds to log(EW/lambda)
  ~ -4.79 (~80 mA at 5000 A, 0.39 dex below the linear curve of growth), with a dependence on the
  wavelength that a fixed EWR limit does not follow. Lines with hyperfine or isotopic splitting are
  less saturated than single lines of the same EW, and keep a larger S.
* `EWR_MAX` is now optional, without default: if it is given in `input.salvador`, the lines are
  selected by `EWR_MIN` and `EWR_MAX` and the slope is not used (as in the previous versions).
  Without `EWR_MAX`, the selection is `EWR_MIN` and `COG_SLOPE_MIN`, plus a fixed limit EWR <= -4.4
  against the very strong lines, whose slope rises again in the damping part (S = 0.4-0.5 at EW ~
  450-700 mA). That limit is `EWR_MAX_DEFAULT` in `src/salvador/config.py`. With a grid of
  synthetics (`PATH_SYN`, no slope), `EWR_MAX` (default -4.4) is used. A line without slope (K2
  could not compute it) is selected by its EWR only, with a note.
* `.fit` files: new columns `EWR` = log(EW/lambda) and `SLOPE` after `EW` (99.99/99.999 when not
  available), the flag -4 and a header line with the selection used. The selection is also printed
  at the start of the run.
* Saturated lines of the species without other lines: when all the lines of a species that have an
  abundance are flagged -4 (no line with flag 0), they are used anyway (e.g. K I 7699, the Ba II
  lines of a cool giant), with a note in the output; for a species with unsaturated lines the
  saturated ones stay rejected. The same in `salvador-merge --flags recalc`.
* The parameter errors (`d_Teff`, `d_logg`, `d_vt`) are computed also for the lines with flag -4:
  for the saturated lines used as above they give the larger uncertainty of the abundance (e.g. K I
  7699 in the tutorial star, S = 0.18: Teff +-100 K -> +-0.18 dex, vt +-0.2 km/s -> +-0.13 dex);
  for the others they show how sensitive they are.
* Plots: the main panel has a legend with the resolution used for the line (with `AUTO_RES`, the
  measured one).

### Changed

* `salvador-merge` reads the `.fit` files by the names of their columns, so files of any version
  (with or without `EWR` and `SLOPE`) can be merged; the merged file has the columns of 1.4.0 (EWR
  computed from EW for the old files, SLOPE 99.999). With `--flags recalc` the selection is the
  same as in salvador: new options `--ewr-min` and `--slope-min`, or `--ewr MIN MAX` for the EWR
  limits only; when asked, the choice between the two.
* `salvador-regression` compares the columns with the same name when the columns of a file changed
  (e.g. a reference made with 1.3.0), and lists the columns present in only one of the two files.
* `salvador-check-k2` also compares the slopes.
* Local RV correction (`NPIX_RV`): the shift is now measured by fitting the broadened synthetic
  spectrum of the starting abundance to the observed line, c + a (T(lambda - d) - 1), with the
  continuum level c and the depth scale a free, d scanned in steps of 0.02 pixels and refined with
  a parabola (error from the curvature of the chi2). The template contains the blends and the
  hyperfine/isotopic structure, so blended, weak and asymmetric lines no longer bias the shift. The
  shift is applied only if it is within `NPIX_RV` pixels, the minimum is not at the edge of the scan
  and the line is detected (depth > 3 times the noise); otherwise a message says why it was not
  applied (printed also without `VERBOSE`). Before, the centre of the observed line (Gaussian fit
  and half depth) was compared with the laboratory wavelength, and the shift was applied whenever
  it was within `NPIX_RV`. Not used for `ABU2` lines (their fit regions exclude the core).
* Plots: in the main panel, windows wider than ~20 A (up to 50 A) have a label every 5 or 10 A (at
  most 10 labels, at multiples of the step) and minor ticks every 1 A: before, the labels overlapped.
  Smaller windows are as before. In the zoom panel the first and last labels are aligned inside the
  panel.
* The shortcut `K2_FAST_MODEL_CHECK` (check of the existing model atmosphere before the ODF
  interpolation, done by wrapping a K2 method) was removed: K2 now does it itself.
* A line without EW (99.99, e.g. K2 failed) is not judged by the EW limits (before: its EWR was
  computed from 99.99 mA).

### Fixed

* When all the Fe I lines of a star were rejected (e.g. by the EW limits), [Fe/H] was 99.99 and
  entered the [X/Fe] (e.g. [Mg/Fe] = -100.51): now the [M/H] of the model is used, as for a star
  without Fe I lines (salvador-merge: [X/Fe] not available).
* The trimmed linelists ignore, as K2 does, the comment lines of `linelist.xkur` (lines starting
  with `#` that are not section markers) and recognise the markers in lower case (before, the
  comments were taken as file names).

### Tests

* The stand-in for K2 writes the slope (from the median curve of growth of the Fe I lines, or
  `FAKE_K2_SLOPE`), can write the old 4-column file (`FAKE_K2_EW_COLUMNS = 4`), and with
  `FAKE_K2_INTERPOLATE = 1` interpolates in the abundance a synthetic missing from the cache.
* Case ABU2: `EWR_MAX = -4.4` in its `input.salvador` (selection of the previous versions); with the
  new RV correction the Fe line is found 0.04 pixels to the blue (before: 0.13 pixels to the red):
  A(Fe) +0.01 dex, d_Teff and d_vt -0.01 dex (expected files updated; the fits at the new
  abundances use interpolated synthetics). In the cases ISOR and MOLEC the template fit gives
  shifts larger than `NPIX_RV`, so no correction is applied: results unchanged.

## 1.3.0

### Added

* `ROTAT`: macroturbulence (radial-tangential profile), keyword `ROT_VMAC` in `input.salvador`,
  **mandatory when the linelist has `ROTAT` lines** (the run stops before any K2 call otherwise):
  a value in km/s, or a relation evaluated for each star from its Teff and logg: `VF05` (Valenti &
  Fischer 2005, dwarfs and subgiants), `D14` (Doyle et al. 2014, eq. 8, dwarfs), `B16` (Brewer et
  al. 2016, eq. 2, dwarfs and subgiants; 4 km/s for logg < 3), `C08` (Carney et al. 2008, eq. 5, red
  giants, also metal-poor; not RHB stars). A warning is printed outside the calibration of the
  relation. Before, no macroturbulence: the v sin i also contained it (`ROT_VMAC = 0` gives the same).
* `ROTAT`: optional keyword `ROT_VMAC_ERR` (km/s; default: the scatter of the relation, 0.8 km/s
  for `C08` and 0.73 km/s for `D14`, otherwise 0, with a printed note). The fit is repeated with
  vmac -/+ its error, and the resulting error of v sin i is in the new column `eROTv` of
  `<spectrum>_rot.fit`; it is added in quadrature to the Monte Carlo error to decide the upper
  limits. At R <= 40000 v sin i and vmac cannot be separated: below ~10-15 km/s the v sin i depends
  on the vmac assumed (simulations of a metal-poor giant with the Mg b lines: with vmac too small by
  5 km/s, a star without rotation gives v sin i = 6-7 km/s).
* `ROTAT`: the macroturbulence used for each star is printed at the start of its analysis.
* `ROTAT`: keyword `ROT_LD` for the linear limb-darkening coefficient (default 0.6, as before).
* `ROTAT`: upper and lower limits. A v sin i smaller than its error, or than `ROT_UL_FWHM` (default
  0.5) times the instrumental FWHM, is an upper limit; a v sin i at `ROT_MAX` is a lower limit. New
  columns in `<spectrum>_rot.fit`: `eROTv` (above), `VMAC` (the macroturbulence used) and `LIM`
  (`D`, `UL`, `LL`).
* `ROTAT`: a warning when the fitted v sin i is larger than the half-width of the fit region, and a
  note when the best fit is at v sin i = 0 (resolution or macroturbulence possibly too large).

### Changed

* **Action needed**: an `input.salvador` used with `ROTAT` lines must now contain `ROT_VMAC`
  (`ROT_VMAC = 0` reproduces the treatment of the previous versions, without macroturbulence).
* `ROTAT`: the broadening (instrumental, macroturbulence, rotation) is computed on a fine grid uniform
  in velocity (0.25 km/s), with the kernels integrated over the pixels, for every v sin i of the grid
  (`ROT_STEP`, now 1 km/s by default): no interpolation in v sin i. The model is compared with the
  observed pixels. Before, the rotation was applied on the observed pixels (kernel sampled at a few
  points for small v sin i) every 10 km/s and interpolated: in simulations at R = 40000 a v sin i of
  4-6 km/s was underestimated by about 2 km/s. The best-fit spectrum of the plot is computed from the
  same models (one K2 call less per line).

### Fixed

* The tests could not be collected with pytest 9.2 (it reads private attributes of the objects
  of `conftest.py`, and the settings tried to read `input.salvador`): the settings are now read
  only for public names.

## 1.2.0

### Changed

* The error due to logg (d_logg) is computed for every line, also for the neutral species (before:
  only for ionized species and for `MOLEC`, `ABU2` and `ISOR` lines; 0.00 for the others). The
  errors of [Fe/H] and [X/Fe] due to the atmospheric parameters change, and a run with the
  parameter errors needs one more fit for each line of a neutral species.

## 1.1.0

### Fixed

* Errors due to the atmospheric parameters:
  * they keep their sign (result with the parameter increased − nominal result). The errors of
    [X/Fe] take into account species that change in the opposite way to Fe I (e.g. ionized
    species); before, with absolute values, they were underestimated for those species. The
    d_Teff, d_logg and d_vt columns of the `.fit` files can now be negative.
  * a changed fit that could not be measured (99.99) no longer enters the mean of the species
    (one line in four gave an error of 25 dex); the errors that depend on a missing value are 99.99.
  * a line rejected in the interactive mode (`r`) has the three error columns (99.99), so all the
    rows of the `.fit` file have the same columns.
* Grid of synthetic spectra (`PATH_SYN`):
  * the parameter errors were always 0.00 (the nominal synthetics were used again). The synthetics
    with Teff + ΔT, logg + Δlogg, vt + Δvt are taken from the grid; without them the error is 99.99
    with a message.
  * only the synthetics with the [M/H] and the alpha-enhancement of the star are used (before,
    spectra of different model atmospheres were mixed); if a line is in more than one wavelength
    range of the grid, one range is used.
* Names of the synthetic spectra in `synth_out/`: a change of log gf (`ABU_GF`, `GF`) and a change of
  abundance had the same name, and the ISOR (and ISOF) rows of the abundance-variation file were not
  in the name, so synthetics computed with another isotopic ratio were reused. The names of the
  synthetics with only DELTA and ABS rows are unchanged (they are still reused).
* `ISOR`: a rejected line was written as 100 and entered the mean ratio; it is now 99.99 with flag −3.
* Pixels with NaN or infinite values in the observed spectrum are not used (before, the run
  stopped, or the abundance was searched in the wrong direction).
* Spectra given with a folder or with dots in the name (`./star.fits`, `../data/star.v2.fits`): the
  results are named after the spectrum (`star.fit`, `star.v2.fit`) in the working folder; before,
  `.fit` and `.pdf` (empty name) or a crash with K2.
* An unexpected error in a line skips that line with a message (before, the whole run stopped); the
  run stops after 3 lines in a row stopped by an error.
* Interactive mode: `i` restores the spectrum of the first fit, with the local RV correction; `dw`
  accepts only the number of a window and keeps at least 2 windows; `aw`, `res` and `c` accept only
  valid values; the χ² panel of MOLEC lines has its labels.
* `salvador-merge`: with an external [Fe/H] and parameter errors, all the errors of [X/Fe] were 99.99:
  the error of the external [Fe/H] is now used (third column of the list file, or asked); without
  Fe I lines and without an external [Fe/H], [X/Fe] is 99.99 (before, meaningless values); `.fit`
  files with and without parameter errors can be merged; the EW limits are not applied to lines
  without an EW (molecules).

### Changed

* The error due to logg is computed also for `MOLEC` and `ABU2` lines (not only for ionized species).
* The lines are analysed in order of wavelength: the rows of the `.fit` files and the pages of the PDF
  are in order of wavelength (before: in the order of the linelist and of the file names).
* `salvador-merge` uses the same functions as `salvador` for the abundances, the errors and the Fe
  plot (before, a copy of them): the two programs give the same numbers. The settings can be given on
  the command line (`--solar`, `--flags`, `--sclip`, `--ep`, `--ewr`); the missing ones are asked, and
  wrong choices are refused.
* Warnings: when the linelists changed since the synthetic spectra of `synth_out/` were computed (they
  would be reused), and when all the continuum windows near a line (`NORM = 2`) are on one side of it.

## 1.0.1

### Fixed

* Grid of synthetic spectra (`PATH_SYN`): the EW of a line, measured on the best-fit synthetic,
  used as continuum the flux at the two edges of the fit region, so it was underestimated and could
  be negative (edges in the wings of the line or on nearby lines). The synthetic spectra are
  normalized: the continuum is now 1. On the tutorial the EWs agree with those of K2 within a few
  per cent.
* `salvador-merge`: the Fe plot was not created, with the error "Axis limits cannot be NaN or Inf",
  when the excitation potentials were not available (results of a grid run); lines with a negative
  or null EW are left out of the reduced-EW panel.
* The Fe plot of `salvador` no longer stops the run if no excitation potential is available.

### Changed

* Grid of synthetic spectra, automatic mode: a line whose χ² minimum is at the first or the last
  abundance of the grid is rejected (abundance 99.99, flag −3), because the real minimum may be
  outside the grid, as the lines "out of limit" in the automatic mode with K2.

## 1.0.0

First public release: the scripts `salvador.py`, `utilities_salvador.py` and `salvador_lib/` become
the installable package `salvador` (`pip install salvador-spec`). The analysis is unchanged: on the
tutorial the results are identical to those of the previous version.

### Changed

* Installation with `pip`; the `Makefile` and `requirements.txt` are removed and nothing is added
  to the shell configuration files.
* Commands: `salvador` (was `salvador.py`), `salvador-merge` (`merge_fit.py`),
  `salvador-regression` (`regression_check.py`), `salvador-check-k2` (`check_k2_speedup.py`),
  `salvador --check` (`make check`), `salvador --version`. `salvador` accepts the name of the input
  file (default `input.salvador`).
* `from salvador.utilities import *` replaces `from utilities_salvador import *`.
* `solar_abu.txt` is installed with the package.
* Importing salvador has no side effects: `input.salvador` is read at the first use of a setting,
  and the warnings policy and the matplotlib backend are set by the `salvador` command.
* Python ≥ 3.10 is required (specutils ≥ 2.0).
* `ROTAT`: the error of the rotational velocity (eROT in `<spectrum>_rot.fit`, on the terminal and
  in the plots) is an integer in km/s, like the velocity itself (rounded half up).
* `cows.py` is no longer part of salvador: continuum windows can be selected with `bob cows` of
  [bobspec](https://github.com/DeimerAlvarez/bobspec).

### Fixed

* The Monte Carlo error was 0.00 when no continuum window (`NORM = 2`) was within ±20 Å of the
  line (undefined SNR). The SNR is now estimated from the flux around the line, and the error is
  99.99 if the SNR cannot be estimated.
* Grid mode (`PATH_SYN`): the synthetic spectra are selected by exact match of T<sub>eff</sub>,
  log g, v<sub>t</sub> and element in their names (before, by substring: for instance a C line also
  used the Ca spectra, and log g 1.10 matched v<sub>t</sub> 1.10).
* Grid mode with `NPROC > 1`: every line was rejected when `PATH_SYN` was a relative path.
* Grid mode with `NPROC > 1` no longer needs K2.
* Lines with an unknown keyword, an element missing from `solar_abu.txt`, `ABU2` without the
  second pair of edges, or `ROTAT` in grid mode are skipped with a message (before, the run
  stopped with an error); rows with the same wavelength as an earlier row are reported.
* The errors due to the atmospheric parameters were also appended to the last row of the other
  `.fit` file (`.fit` / `_isor.fit`) in some interactive sessions.
* The clean-up at the end of a run deletes only the temporary files written during the run
  (before, also files of the user named like `guess*` or `*_cl_*`).
* `salvador` stops at once with a clear message if `k2.py` is not in the `PATH` (and no grid is used).
* Stars with an alpha code outside 1–5 are skipped with a message; errors on T<sub>eff</sub>
  written as `50.0` are accepted.
* The Fe diagnostic figure of each star is closed after saving.
* `salvador-merge`: when the flags are recalculated, lines rejected with the previous EWR/EP limits
  are considered again; a species without valid lines no longer stops the analysis of the star.
