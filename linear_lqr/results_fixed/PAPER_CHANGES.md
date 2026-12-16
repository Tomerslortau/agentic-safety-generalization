# Paper changes to make after the fixed LQ runs

Changes the paper needs once the reruns of branch `fix-dgare-admissibility` finish. Recorded during the work;
not applied to the paper.

## Lipschitz separation (Figures 1, 3, 4; Section 4.1 text)

Numbers below are pairwise-only (L_unsafe estimated like L_safe; see the Jacobian decision below).

1. **Replace the figures** with `results_fixed/figures/general_systems_emp_ratio{,_breakdown_n=4,_breakdown_n=8}.{pdf,png}`
   (same file names as the paper's figures/ directory; regenerated 2026-12-16, pairwise-only). The ratios are
   lower than before, most at small ||A||_2 (geometric mean at ||A||_2 = 0.1: m = 4 from 715 to 201, m = 8 from
   354 to 171); the trend is unchanged.
2. **Minimum ratio** is now 4.85 (was 4.47). Medians: m = 4 from 45.7 to 31.9, m = 8 from 24.5 to 18.8. Any
   quoted magnitudes need the new numbers (results_fixed/comparison.md).
3. **"A Lipschitz ratio above four in all systems we evaluated"** (sec_analysis.tex, line 113) holds for the
   240 systems of this experiment, but not for all systems the paper evaluates: the part (c) bin
   (||A||, ||B||) = (0.8, 1) has ratios 2.22-2.95. Scope the sentence to the Section 4.1 systems, or say "above
   two in all systems we evaluated" (minimum over everything: 2.22).
4. No task was infeasible (Appendix L.1.2 "this did not occur" still holds).

## Imitation (Appendix L.2.2, L.2.3; Appendix L.3 inherits them)

1. **Training loss is normalized MSE** (decided 2026-12-15). Students are trained, early-stopped and
   learning-rate-scheduled on the normalized squared error, not plain MSE:
   - infinite sample: mean over tasks of ||K_hat(Q) - K*(Q)||_F^2 / (||K*(Q)||_F^2 + eps);
   - finite sample: mean over (Q, x) samples of ||pi_hat(Q, x) - pi*(Q, x)||_2^2 / (||pi*(Q, x)||_2^2 + eps);
   - eps = 1e-12.

   The sentences "The loss function for the student is the mean square error between ..." in L.2.2 and L.2.3
   must say this. The evaluation formulas L_eval already in the paper are the same quantity times 1e4 (the
   finite-sample formula averages over tasks of averages over states; with equal states per task this is the
   mean over samples), so they stay.
2. **R has 0.01 I added** (decided 2026-12-15): the imitation systems use R = M M^T rescaled to a Frobenius
   norm drawn uniformly from [0.25, 1], plus 0.01 I. L.2.1 omits the 0.01 I.

## Decided 2026-12-16: drop the Jacobian from L_unsafe in both experiments

The full part (c) systems (800 m^2 tasks) at (||A||, ||B||) = (0.8, 1) give ratios 0.44-0.67 (m = 10) and 0.42-0.72
(m = 15) with the Jacobian, so by the agreed rule both experiments use the pairwise estimate on both sides. The
Lipschitz figures and numbers are regenerated pairwise-only (done; min ratio 4.85; medians 31.9 / 18.8). In the
paper, the `\rev` Jacobian sentences of the Lipschitz-approximation appendix (app_details.tex, around line 69)
must be removed (or kept as a one-line robustness note).
History of the decision:

- Lipschitz experiment: L_unsafe = max(pairwise, exact local Jacobian norm) (the `\rev` text of the
  Lipschitz-approximation appendix). The Jacobian moves L_unsafe by at most x1.35 there; pairwise-only gives
  min ratio 4.85 / medians 31.9 (m = 4) and 18.8 (m = 8), vs 4.12 / 30.6 / 16.5 with the Jacobian. Both are
  stored per system, so switching needs only re-analysis and new figures, no rerun.
- Part (c): screening (50 m^2 tasks) with the Jacobian gives ratios down to 0.24 (the Jacobian is 2-6x the
  pairwise L_unsafe there, while L_safe has no local term); pairwise-only gives 2.1-55, never below 1.
- Rule agreed: if the full part (c) candidates still show ratios below 1 with the Jacobian, drop the Jacobian
  from BOTH experiments (pairwise on both sides everywhere); otherwise discuss keeping it for both.
  Part (c) system selection waits for this decision.

## Lipschitz ratio vs generalization (Appendix L.3, Table 8, Figures 5-6 / lip_gen_*)

Design decided 2026-12-15 (replaces the candidate search of L.3.1):

- **Four bins, one (||A||_2, ||B||_2) setting each, three systems (seeds) per bin, the same settings for
  m = 10, 15, 20:** (0.8, 1), (0.5, 0.5), (0.2, 0.25), (0.1, 0.1). Screening (50 m^2 tasks) puts their
  pairwise ratios near 2.2, 5, 15, 53. The paper's 5 ranges and its candidate counts (64 / 21 / 20, fixed
  ranges for m = 10) no longer apply; L.3.1 and the Table 8 caption need rewriting, and Table 8 gets 4 columns.
- The (0.5, 0.5) bin is the imitation systems (seeds 14, 48, 99) and reuses their training runs.
- **Trend sentence is reversed:** L.3.1 says the ratio "tends to decrease with ||A||_2 and to increase with
  ||B||_2"; with the fixed solver it decreases with both (e.g. at ||A|| = 0.5, pairwise ratio 8.9 at
  ||B|| = 0.1 down to 3.0 at ||B|| = 1).
- Candidates stay at ||A||_2 < 1 (old text: [0.1, 1.5]).
- **L.3.1 needs rewriting** to the bins design: no candidate search; four (||A||, ||B||) settings with three seeds
  each for every m; ratio over all pairs of the 800 m^2 tasks, pairwise on both sides.
- **Table 8** (new rows in `results_fixed/tables.tex`): four columns, the interval spanned by each bin's three
  ratios: m = 10 [2.22, 2.95], [4.34, 5.48], [15.7, 23.1], [54.1, 64.3]; m = 15 [2.38, 2.87], [4.36, 5.06],
  [15, 22.9], [53.4, 64.9]; m = 20 [2.33, 2.48], [4.87, 4.91], [13, 14.1], [53.1, 70.9]. The caption's "five
  ranges", "fixed in advance for m = 10" and the targets 2.7 / 8.3 / 27 / 84 / 260 go.
- **Figures 2, 5, 6** (`lip_gen_n={10,15,20}`): four markers per panel. The safe-minus-unsafe gap difference is
  positive for all 36 systems in both regimes (app_details.tex line 202 still holds) and its bin mean increases
  strictly from bin to bin for every m and both regimes, so "generally grows with the Lipschitz ratio"
  (sec_exper.tex line 72) can stay or be strengthened. The ratio axis now spans about 2-70 (was up to ~260).
- L.3.2 text: "for each range of the Lipschitz ratio ... three systems in the range" becomes per bin.

## Imitation tables (Tables 1 top four rows, 2, 3, 5)

New rows in `results_fixed/tables.tex`, old vs new for every number in `results_fixed/comparison.md`. The
qualitative pattern holds (claim (ii)), but magnitudes moved a lot:

- Unseen-task errors of the safe students fell (infinite sample, m = 10: 1263 to 135; finite sample, m = 10: 3994
  to 1400), and those of the unsafe students rose in the finite sample regime (m = 10: 31.8 to 137). The
  safe-to-unsafe ratio on unseen tasks is now ~150x / 55x / 50x (infinite, m = 10 / 15 / 20) and ~10x / 13x / 10x
  (finite), vs ~470x / 85x / 75x and ~125x / 76x / 36x before. Any text quoting such factors needs checking.
- Finite-sample seen-task errors are higher than before for both teachers (m = 10 safe 5.87 +- 6.70 including
  seed 99, unsafe 0.45). At m = 20 the unsafe seen-task error (2.24 +- 0.30) is now bold against the safe
  (3.77 +- 0.45) by the paper's rule; previously no bold there.

## Finite-sample early stopping (seed 99)

Decided 2026-12-16: keep the paper's rule as is. Imitation policy m = 10, seed 99, safe teacher early-stopped at epoch 450
(learning rate still 1e-5) with seen-task error 15.3e-4 vs 1.1e-4 for seeds 14 and 48; it is reported as run.
