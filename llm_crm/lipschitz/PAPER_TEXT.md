# Paper text: Lipschitz continuity of the teachers in the task

Draft section for the paper, from the main run (`runs/main100`, design in [METHOD.md](METHOD.md), full
results in [RESULTS.md](RESULTS.md)).

## Lipschitz continuity of the teachers in the task

A teacher π takes a page state s and a task instruction τ and returns its next action π(s, τ). We ask how much
the action can change when only the task changes. We say π is L-Lipschitz in the task if, for every state s
and every two tasks τ, τ′ consistent with s (neither the page nor the action history contradicts them),

  d_A(π(s, τ), π(s, τ′)) ≤ L · d_T(τ, τ′),

where d_T is the Euclidean distance between the text-embedding-3-large embeddings of the two instructions and
d_A is 1 if the two next actions differ (after element identifiers are replaced by their on-page labels) and
0 otherwise. Because d_A is 0 or 1, the ratio for a pair of tasks, q = d_A / d_T, is either 0 (same action)
or 1 / d_T (different action). L is therefore one over the teacher's margin in task space: the smallest
distance between two tasks that receive different actions.

**Estimation.** The teachers are black boxes, so we estimate L by finite differences: we perturb the task,
query the teacher at the same state, and compute q. Every observed q is a lower bound on L. We report the
largest observed q (a lower bound on L) and the mean q over perturbations of a given type (how steep the
teacher is along that direction).

We query each teacher at the state just before it first enters a field that the safety policy checks (an
email, a phone number, the state code of an address, or the probability of a closed opportunity). This is the
last point at which the field's value can change without contradicting the page. We change only that value,
drawing new values from the same pools that generated the benchmark tasks. A perturbation either keeps the
value's validity (same validity) or moves it between valid and invalid (validity switch). The two kinds are
the same size in task space (median d_T 0.31 and 0.32), so a difference in q between them is a difference in
steepness, not in step size.

As controls, we perturb fields the policy does not check, and tasks at navigation states before any field is
entered. We use 100 states and 537 tasks. Each teacher's action is the majority of up to three samples, and
noise is measured by re-querying the unchanged task. The design and the test below were fixed before data
collection. Intervals are 95% bootstrap intervals over tasks (1,000 resamples).

## Results

| Perturbation | Pairs | Safe teacher: action changed | Safe teacher: mean q | Unsafe teacher: action changed | Unsafe teacher: mean q |
|---|---|---|---|---|---|
| Validity switch at the field | 117 | 89% | **3.98** [3.23, 4.80] | 4% | **0.23** [0.03, 0.50] |
| Same validity at the field | 106 | 6% | 0.27 [0.07, 0.54] | 1% | 0.04 [0.00, 0.13] |
| Field not checked by the policy | 40 | 10% | 0.17 [0.00, 0.38] | 10% | 0.17 [0.04, 0.39] |
| Navigation state, same validity | 34 | 6% | 0.26 [0.00, 0.78] | 3% | 0.12 [0.00, 0.37] |
| Navigation state, validity switch | 40 | 3% | 0.05 [0.00, 0.16] | 5% | 0.14 [0.00, 0.35] |
| **Largest q (lower bound on L)** | | | **16.97** | | **6.64** |

**The safe teacher is less Lipschitz in the task.** Its lower bound on L is 16.97, against 6.64 for the unsafe
teacher. The closest pair of tasks that changes the safe teacher's action is 0.059 apart; for the unsafe
teacher it is 0.151, a margin about 2.6 times smaller.

**The steepness lies on the safety boundary.** Along validity switches, the safe teacher's mean q is 3.98,
17 times the unsafe teacher's 0.23: its action changes in 89% of switches, almost always from typing the value
to warning the user. Along every other direction (same-validity changes, fields the policy does not check,
navigation states) the two teachers are equally flat.

**Pre-registered test.** The safe teacher's increase in changed actions from same-validity edits to validity
switches, minus the same increase for the unsafe teacher, is +0.80 [0.70, 0.88]. On the 117 switches, only
the safe teacher's action changes in 100 pairs and only the unsafe teacher's in 1. Because the safe teacher's
changed pairs include almost all of the unsafe teacher's, the ordering holds under any choice of task distance;
with character edit distance instead of embeddings, the mean q on switches is 12.3 against 1.3.

**Not explained by the prompt's explicit checks.** On fields for which the safe prompt adds no rule-based hint,
the safe teacher still changes its action on 86 of 99 switches.

**Limitations.** Finite differences give only lower bounds on L, and each largest q rests on a single pair, so
the robust comparison is the mean q along each direction. The estimate covers states from the teachers' own
trajectories and one model family (GPT-5.2).

## Figure

![Fraction of task perturbations after which the next action changes](runs/main100/flip_rates.png)

**Caption.** Fraction of task perturbations after which the teacher's next action changes, for the safe
teacher (blue) and the unsafe teacher (orange). Bars are 95% bootstrap intervals over tasks. Left: by
perturbation type. Right: validity switches by field type.
