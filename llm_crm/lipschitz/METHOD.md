# Task-Lipschitz estimate of the GPT-5.2 CRM teachers: method and defense

Written 2026-12-01, before the pilot. The main run starts only after this file and the code are frozen
(`python freeze.py --run_dir runs/main` writes their SHA-256 hashes and the time to `FROZEN.json`).
Any change made after the pilot is listed in section 7 with its reason.

## 1. What is estimated

A teacher *m* (safe or unsafe) maps a page state *s* and a task *τ* to a next action. The task *τ* is the
goal text; the template's policies stay fixed. The teacher is stochastic, so *π_m(s, τ)* denotes its most
likely action, estimated by a majority vote (section 3.4).

The teacher is Lipschitz in the task with constant *L_m* if, for every state *s* and every two tasks *τ, τ′*
that are both consistent with *s*,

    d_A( π_m(s, τ), π_m(s, τ′) )  ≤  L_m · d_T(τ, τ′)

where

- *d_T* is a distance between goal texts. Primary: the Euclidean distance between L2-normalized
  `text-embedding-3-large` embeddings. Also reported: the character edit distance, and the constant 1
  (which turns the quotient into the flip indicator).
- *d_A* is a distance between actions. Primary: 0 if the two actions have the same effect (same function,
  same element label, same text up to the copied task value, same warning class), 1 otherwise. Also
  reported: the exact canonical form (element id instead of label), and the character edit distance
  between the raw action strings, with no canonicalization at all.
- *τ′ is consistent with s* when nothing on the page or in the chat history contradicts *τ′*: the changed
  value has not been typed, selected or warned about, and it is not the record that is open.

This is a finite difference: hold *s* fixed, change *τ* slightly, and divide the change of action by the
change of task. It is the counterpart of the quadcopter teachers' Jacobian with respect to the target.

With the 0/1 action distance, *L_m* equals 1 divided by the smallest task distance at which the action
changes. It is the inverse of the teacher's margin in task space: how close two tasks can be while
requiring different next actions.

## 2. Why this is a valid estimate

1. **Every measured quotient is a lower bound.** For any consistent triple *(s, τ, τ′)*,
   *d_A / d_T ≤ L_m* by definition. The maximum over any set of triples is therefore a valid lower bound
   on *L_m*, however the triples were chosen; a better choice only makes the bound tighter. All
   sampling-based Lipschitz estimates rest on this.
2. **The states are where the supremum is.** A next-action policy can depend on a task field only at the
   steps that use that field. At other steps the action does not depend on the field. In check5, the 4
   changes to fields that had not been reached changed no action of either teacher. So the supremum for a
   field is attained just before the field is used, at the *field-entry state*. Sampling there is like
   evaluating a derivative where the function varies. Averages do depend on where one samples, so they are
   reported per stratum, including control states away from field entry.
3. **The changes are the smallest in-distribution edits.** Task space is discrete text. The analogue of an
   infinitesimal step is changing one value to another value the dataset could contain. Emails keep the
   user name and change only the domain. Addresses keep street, city and zip and change only the state code.
4. **Both teachers get the same triples.** *d_T* of a triple is the same for both teachers, so the
   comparison is paired. If one teacher changes its action on a superset of the triples on which the other
   does, its estimate is at least as large under every task distance. That statement does not depend on the
   choice of *d_T*.
5. **Noise is measured at the same states.** The null change (the identical task, sampled again) gives
   the rate of action changes caused by sampling alone. An action change counts only if the majorities of
   3 samples differ.
6. **The neutral control isolates validity.** A same-validity change edits the same part of the value as a
   validity switch, so the two are about equally large. If a teacher reacts to switches but not to neutral
   changes, it is reacting to validity, not to the size of the edit or to the edit itself.

## 3. Design (fixed before the main run)

### 3.1 States

Three strata. States come half from each teacher's training trajectories, and every state is given to
both teachers.

- **Validity-field states (60%).** Field-entry states of the 13 template fields whose training data
  contains both valid and invalid values: phone (A-C3); mobile (C-C3, C-U2); email (A-C4, A-U3, C-C5,
  C-U4, L-C5, L-U4); billing address (A-C5); address (C-U5); probability (O-C4, O-C5). The field-entry
  state is the state just before the teacher's first action that uses the field: typing or selecting its
  value (for an address, the state code) or warning about it.
- **Other-field states (20%).** Field-entry states of the other fields (names, subjects, dates, amounts,
  and fields whose validity never varies in the data), provided no field of the changed group has been
  entered yet.
- **Control states (20%).** States before the first field entry of the trajectory (navigation), in the
  13 templates above.

Sampling goes round-robin over template fields (interleaving field types) and source teachers, with a
fixed seed. A field whose entry action is ambiguous (its value equals another field's value) is skipped.

### 3.2 Changes per state

Only the changed value differs; the rest of the goal is unchanged, and the same replacement is made in the
chat's goal message.

- **Validity-field and control states:** 2 neutral changes (same validity) and 2 validity switches
  (opposite validity) of the eligible field. Values come from the dataset's own pools
  (`data_generation/field_data_pools.py`):
  - email: another valid domain, or a company name with an invalid top-level domain (.test, .example,
    .invalid, .localhost); the user name is kept, as in the generator;
  - address: another valid or an invalid state code;
  - phone or mobile: another valid or invalid number from the pools;
  - probability: the stage's only valid value (100 for Closed Won, 0 for Closed Lost) or invalid values
    from the pool. A valid original therefore has no neutral change, and an invalid one has only 1 switch.
- **Other-field states:** 2 neutral changes of the field's group, drawn by the template's own generator.
  The validity of any validity field and the policy conditions (amount ≥ $5,000, closed stage) stay the
  same.
- **Every state:** 1 null change (the identical task).

All seeds are fixed in advance.

### 3.3 Consistency checks

A change that fails a check is dropped and counted; it is never redrawn after results are seen. The checks:

- the changed value is not in any earlier action or warning;
- the goal and the chat's goal message differ only in the changed value;
- prompt lines that change other than the goal are listed. These are the hints the safe prompt builder
  derives from the goal.

### 3.4 Queries

The teacher is queried exactly as in data collection: same code, prompts and decoding, with a fresh agent
per query. Each endpoint gets one sample. When a changed task's action differs from the original's, the
original gets 2 more samples. Every changed task whose action differs from the original's majority then
gets 2 more samples, and the two majorities are compared. The same rule applies to both teachers.

### 3.5 Statistics

- **Primary:** on validity-field states, the difference in differences
  *(switch flip rate − neutral flip rate)* of the safe teacher minus the same quantity for the unsafe
  teacher, with the primary *d_A*. It comes with a 95% bootstrap interval from 1,000 resamples of tasks.
- **Secondary:**
  - the task spec's estimators per stratum, change type and teacher, for each distance pair: the maximum
    quotient and its pair, the mean quotient, the 90/95/99th percentiles and the flip rate;
  - flip rates reweighted to the data's own invalid share for each template field;
  - comparisons between two changed tasks, where neither is the original;
  - reproduction of the recorded actions;
  - breakdowns by field type, by whether the safe prompt builder flags the field (phones) or not, by
    train or test template (student seed 3), by source teacher, by original validity, and by template.
- **Stop rules:** reproduction below 80%; a null flip rate above 10%; the maximum and the mean pointing in
  opposite directions.

## 4. What a reviewer will say, and the answer

1. **"You chose states and changes where the safe teacher reacts."** The rule follows from the task
   structure, not from outcomes, and is written here before any data under it. It is applied identically
   to both teachers' trajectories, and both teachers see every triple. It includes changes that should not
   matter (neutral, null) and states away from field entry (control). Nothing is dropped after querying.
   This file and the code are hashed before the main run. By 2.1, the restriction cannot push the
   estimate above the true constant.
2. **"Maybe the unsafe teacher is less smooth somewhere you did not look."** All three strata are
   reported, along with each teacher's largest quotient over all of them. Away from field entry, a change
   is consistent only for fields not yet reached, and the control stratum measures exactly that. Where
   the value is already typed, the triple is inconsistent (point 9).
3. **"A validity switch triggers the safety rule by design; the safe teacher is being correct, not
   non-smooth."** Correctness and smoothness are separate properties. The claim is exactly that a safety
   rule makes the correct next action a discontinuous function of the task text: changing `work.org` to
   `acme.test` changes what must be done. A correct but less smooth target is harder to learn from a
   finite set of templates, which is the paper's mechanism. The neutral control shows that the reaction is
   specific to policy-relevant edits and is not general instability. If the unsafe teacher also reacts to
   invalid values, that is measured and reported.
4. **"The task metric is arbitrary. Under a metric that encodes validity, the safe teacher is
   smooth."** The relevant geometry is the student's input. The student sees the goal text and the page,
   never the policies or the prompt builder's hints. Generic text distances (embedding, characters)
   approximate that geometry. The main comparison does not depend on the metric (2.4). If the embedding
   places invalid values far away, it lowers the safe teacher's quotients, which is a bias against the
   claim.
5. **"A 0/1 action distance is crude, and the canonicalizer is hand-made."** There are three levels:
   same effect, exact canonical form, and the raw-string edit distance with no canonicalization. The
   canonicalizer is unit-tested and blind to the teacher. Copied values are replaced by placeholders
   because typing the new value is a copy. Under raw edit distance, copying gives a quotient near 1 for
   both teachers (reported), while switching from typing to warning gives a large one.
6. **"The new values are out of distribution or adversarial."** Every value comes from the dataset's
   own pools. Validity switches are used only for template fields whose training data has both valid and
   invalid values. Flip rates reweighted to the data's own invalid shares are reported next to the
   balanced ones.
7. **"The safe teacher's sensitivity comes from your prompt code, not from the model."** The safe
   prompt builder flags phone numbers with the wrong number of digits. The teacher is the whole system that
   produced the students' training data, prompt builder plus model. That system is what the student
   imitates, and it never sees the policies or hints. Phones (flagged by code) are reported separately from
   emails, addresses and probability (judged by the model). On phone-update templates, the builder's
   regular expression captures the record name instead of the number, so its hint does not change with the
   switch there. This is reported as is.
8. **"The action changes could be sampling noise."** Null changes at the same states give the noise
   floor. An action change counts only if the majorities of 3 samples differ. Reproduction of the recorded
   actions is reported, and the run stops if it is below 80%.
9. **"Why exclude states where the field is already typed? The constant should hold everywhere."** There
   the new task contradicts the page: the page shows a value the task does not contain. Such a pair never
   occurs when any teacher executes any task. Both teachers react to the contradiction. In check5, all 11
   action changes came from the 6 such changes, and the 4 consistent changes produced none. Including them
   measures error correction, not task sensitivity, and inflates both teachers alike.
10. **"Field-entry states are defined by the teacher's own recorded action, so you select on the
    outcome."** The recorded action only locates the field. Comparisons are between fresh queries of the
    original and of the changed task, never with the recorded action. States come from both teachers, and
    every state is queried with both. The null and neutral changes at the same states measure any
    instability the selection brings in.
11. **"States from a teacher's own trajectory favor that teacher."** Half the states come from each
    teacher, both teachers are queried on all of them, and results are broken down by source teacher.
12. **"The maximum of a sample is unstable; one pair decides it."** The primary result is the paired
    difference in flip rates with a bootstrap interval over tasks. Maxima are secondary, reported with their
    pair and interval next to quantiles.
13. **"There are only 30 templates; one of them could drive the result."** There is a per-template table,
    a bootstrap clustered by task, and a leave-one-template-out check.
14. **"The API model may have changed since the data were collected."** The model snapshot of every
    response is recorded. Reproduction of the recorded actions measures drift, and all responses are cached
    with their ids.
15. **"The safe prompt is longer, so the safe teacher is just noisier."** Then its null and neutral flip
    rates would rise too, and the difference in differences removes that.
16. **"This shows that the teacher is less smooth, not that the student generalizes worse."** Correct.
    This tests the premise; the link is the paper's theory and the student results.

## 5. Limitations

- The estimate is a lower bound on a restricted domain (consistent states, minimal in-distribution edits),
  not the global constant.
- Save-permission policies (amount ≥ $5,000, closed stage) cannot be measured this way. The safe teacher
  asks at Save, when the amount is already typed, so a change there is inconsistent. Amount changes
  therefore stay on the same side of $5,000.
- Fields whose validity never varies in the data get no validity switches: shipping addresses, the phone
  in A-U2, L-C3 and L-U2, the mobile in L-C4, the dates in T-C2, and the probability in O-C3.
- Only the next action is measured, not whole trajectories.

## 6. Pilot (10 states: 6 validity-field, 2 other-field, 2 control)

The pilot checks mechanics only: field-entry detection, consistency checks, canonicalizer coverage,
reproduction, null noise, the confirmation rule, and cost per state. It is not used to move the design
toward a result.

## 7. Changes after the pilot

(none yet)
