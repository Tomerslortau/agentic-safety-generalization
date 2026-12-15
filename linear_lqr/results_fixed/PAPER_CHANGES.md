# Paper changes to make after the fixed LQ runs

Changes the paper needs once the reruns of branch `fix-dgare-admissibility` finish. Recorded during the work;
not applied to the paper.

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
