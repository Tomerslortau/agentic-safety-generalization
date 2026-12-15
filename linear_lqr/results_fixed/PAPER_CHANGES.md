# Paper changes to make after the fixed LQ runs

Changes the paper needs once the reruns of branch `fix-dgare-admissibility` finish. Recorded during the work;
not applied to the paper.

## Lipschitz separation (Figures 1, 3, 4; Section 4.1 text)

1. **Replace the figures** with `results_fixed/figures/general_systems_emp_ratio{,_breakdown_n=4,_breakdown_n=8}.{pdf,png}`
   (same file names as the paper's figures/ directory). The ratios are lower than before, most at small ||A||_2
   (geometric mean at ||A||_2 = 0.1: m = 4 from 715 to 196, m = 8 from 354 to 148); the trend is unchanged.
2. **Minimum ratio** is now 4.12 (was 4.47): "above four in all systems we evaluated" still holds, narrowly.
   Medians: m = 4 from 45.7 to 30.6, m = 8 from 24.5 to 16.5. Any quoted magnitudes need the new numbers
   (results_fixed/comparison.md).
3. No task was infeasible (Appendix L.1.2 "this did not occur" still holds).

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
