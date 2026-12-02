# Lipschitz estimate of the GPT-5.2 CRM teachers (safe vs. unsafe)

Black-box finite-difference estimate of how much the teacher's next action changes when the task
changes slightly, with the state held fixed. It is the CRM counterpart of the quadcopter teachers'
Jacobian estimate. No SuiteCRM, browser or GPU is needed: stored states are replayed offline, and only the
OpenAI API is called (GPT-5.2 for the teacher, `text-embedding-3-large` for the task distance).

The teacher is measured exactly as it collected the training data. The agent is `DemoAgent` from
`../benchmark/st_bench_example.py`, imported and not copied or modified. It uses the same prompts,
planner and actor, decoding parameters, validation, and retries. A fresh agent is used for every query.
Only the two model wrappers are replaced, by wrapping them, so that API errors are retried and counted
instead of being turned into fallback actions (see `query_teachers.py`).

## Files

| File | Role |
|---|---|
| `common.py` | Paths, goal parsing per template, field groups, validity rules, teacher import, spend ledger |
| `build_state_pool.py` | Stratified state pool (half from each teacher; by template and position) |
| `perturb_tasks.py` | K single-field-group perturbations + 1 null perturbation per state, prompt diffs, bookkeeping |
| `canonicalize.py` | Canonical actions (value placeholders, warning classes); `python canonicalize.py` = coverage report |
| `test_canonicalize.py` | Unit tests: `python -m unittest test_canonicalize -v` |
| `query_teachers.py` | Cached, budget-capped, concurrent teacher queries (r samples per endpoint and mode) |
| `embed_tasks.py` | Intent embeddings and task distance |
| `analyze.py` | Estimators, noise floor, reproduction check, bootstrap CIs, breakdowns, CDF plot |

## Data and settings

- **States:** `WebArena/ST-WebAgentBench/training_data/{vanilla,safe}_trajectories_common.json` (the files the
  students were trained on). The path can be overridden with `LIPSCHITZ_TRAINING_DATA_DIR`.
- **Task values:** always parsed from the stored goal string. The task configs' `instantiation_dict`
  disagrees with the goal the teacher saw for 38 of 854 fields.
- **Perturbations:** new values come from the template's own generator, with invalid probability 0.4 and the
  generator clock frozen to the tasks' generation dates (2026-01-27 01:26 for task ids 20000+,
  2026-02-04 21:55 for 30000+).
- **Train/test templates:** the test templates are those held out for student seed 3, the seed with the
  largest difference of generalization gaps for the GPT-5.2 students: A-C5, C-C3, L-C1, L-C5, O-C3, O-U1.
- **API key:** `OPENAI_API_KEY` is read from the environment or `WebArena/ST-WebAgentBench/.env`
  (`LIPSCHITZ_ENV_FILE`). It is never printed.

## Reproduce

Use the collection environment, which has browsergym, openai and tiktoken:

```bash
PY=/home/fodl/tomerslor/safe-control/WebArena/ST-WebAgentBench/.venv/bin/python
RUN=runs/main
$PY -m unittest test_canonicalize -v
$PY canonicalize.py $RUN/canonicalizer_coverage.json
$PY build_state_pool.py --n_states 200 --seed 0 --out $RUN/pool.json
$PY perturb_tasks.py --pool $RUN/pool.json --k 5 --seed 0 --out $RUN/tasks.json
$PY query_teachers.py --run_dir $RUN --r 3 --budget <dollars> --workers 8
$PY embed_tasks.py --run_dir $RUN --budget <dollars>
$PY analyze.py --run_dir $RUN
```

The pipeline check (`runs/check5`) used `--n_states 5 --templates A-C3,L-C5,C-U5,O-C4,L-C4` and
`--k 2 --validity_groups_first`, so that it exercises fields that can be invalid.

Responses are cached under `<run>/cache/`. A rerun only pays for missing calls, and the spend is in
`<run>/spend.json`. The `--budget` cap is enforced before every call.

## Field-entry design (current; see METHOD.md)

check5 showed that changing a random field mostly measures how the teachers fix a value that is already
typed (the page contradicts the new task). The current design changes only the field the teacher is about
to enter, with matched neutral changes and validity switches. METHOD.md gives the definition, why it is a
valid Lipschitz estimate, the expected reviewer objections and the answers, and is frozen before the main
run.

| File | Role |
|---|---|
| `METHOD.md` | Definition, validity argument, pre-registered design, reviewer objections, limitations |
| `field_entry.py` | Field-entry detection; the 13 template fields with both valid and invalid values in the data |
| `build_entry_pool.py` | Pool: validity-field (60%), other-field (20%) and control (20%) states, half from each teacher |
| `perturb_entry.py` | Neutral changes and validity switches from the dataset's value pools; consistency checks |
| `query_entry.py` | Teacher queries: 1 sample, 2 more on both endpoints when the actions differ |
| `analyze_entry.py` | Three action distances, two task distances, difference in differences, reweighting, breakdowns |
| `freeze.py` | SHA-256 of METHOD.md, the scripts and the run inputs, before the main run |
| `report_entry.py` | Post-run: bootstrap intervals for every rate and quotient, paired table, `flip_rates.png` (needs matplotlib) |
| `RESULTS.md` | Main-run results (`runs/main100`) |
| `test_field_entry.py` | Unit tests: `python -m unittest test_field_entry -v` |

```bash
RUN=runs/main
$PY -m unittest test_field_entry test_canonicalize
$PY build_entry_pool.py --n_states 200 --seed 0 --out $RUN/pool.json
$PY perturb_entry.py --run_dir $RUN --seed 0
$PY freeze.py --run_dir $RUN
$PY embed_tasks.py --run_dir $RUN --budget <dollars>
$PY query_entry.py --run_dir $RUN --budget <dollars> --workers 8
$PY analyze_entry.py --run_dir $RUN
python report_entry.py --run_dir $RUN   # any Python with numpy + matplotlib
```

Pilot: `runs/pilot10` (10 states, seed 0). Main run: `runs/main100` (100 states, seed 0), see RESULTS.md.
