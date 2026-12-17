# Why Does Agentic Safety Fail to Generalize Across Tasks?

Official implementation for the experiments in [Why Does Agentic Safety Fail to Generalize Across Tasks?](https://arxiv.org/abs/2605.06992).

We provide theoretical and empirical evidence that incorporating safety requirements makes generalization across tasks fundamentally harder, even in settings where imitating a teacher on tasks seen in training is essentially unaffected. The repository reproduces our experiments across three settings:

- **Linear-Quadratic Control with H∞-Robustness** — a numerical corroboration of our main theoretical result (comparing the Lipschitz constants of the LQR and H∞-robust controller mappings), together with imitation learning of the LQR (unsafe) vs. H∞-robust (safe) target mappings.
- **Quadcopter Navigation** — a simulated quadcopter trained to reach task-dependent targets through a workspace with no-fly zones, imitating a safe vs. an unsafe teacher.
- **CRM via an LLM Agent** — a LLaMA agent fine-tuned to perform tasks in a realistic CRM environment (SuiteCRM), imitating a safe vs. an unsafe teacher.

## Installing Requirements

Tested with Python 3.10.

- Install PyTorch from the [official website](https://pytorch.org/).
- The top-level ```requirements.txt``` covers the runnable smoke path; each part has its own ```requirements.txt``` with additional dependencies (e.g. Torchdyn for the quadcopter, Transformers + PEFT for the LLM student):

```
pip install -r requirements.txt
```

Fast, CPU-only smoke tests for each runnable part can be run via:

```
bash run_smoke_tests.sh
```

## 1. Linear-Quadratic Control with H∞-Robustness

This setting mirrors our theoretical analysis. The unsafe target mapping is the LQR controller `K_lqr(Q)` (solved via the DARE), and the safe target mapping is the H∞-robust controller `K_hinf(Q)` (solved via the DGARE). It produces the main figure (Lipschitz separation) and the linear-quadratic rows of the main table (cross-task imitation error).

All three experiments use the paper's H∞ search settings (`core.solvers.PAPER_HINF_SEARCH`) and estimate each Lipschitz constant by the maximum over all pairs of tasks. Details (solver settings, data generation, run times) are in ```linear_lqr/README.md```.

### 1.1 Lipschitz Separation (Figure 1; Figures 3, 4)

Lipschitz constants of the safe and unsafe controller mappings and their ratio `Lip(K_hinf) / Lip(K_lqr)` on generic random systems, for dimensions 4 and 8 (120 systems each), CPU only:

```
cd linear_lqr/lipschitz_experiment
python run_experiment.py --out-dir <lip>/systems --workers <n>     # resumable
python analyze.py --out-dir <lip>/systems --results-dir <lip>/results --figures-dir <lip>/figures
```

### 1.2 Imitation Learning (Table 1, top rows; Tables 2, 3, 5)

`run_paper.sh` generates the databases of LQR / H∞ controller gains (deterministic per seed) and trains all 36 students (dimensions 10, 15, 20; seeds 14, 48, 99; safe and unsafe teachers; infinite and finite sample) with the settings of the paper's appendix (`imitation_config.py`), spread over the given GPUs:

```
cd linear_lqr/imitation_experiment
bash run_paper.sh data  <imit> <cpu-workers>    # databases -> <imit>/data
bash run_paper.sh jobs  <imit>                  # job list
bash run_paper.sh train <imit> <gpu ids...>     # students  -> <imit>/runs (resumable)
```

### 1.3 Lipschitz Ratio vs Generalization (Figure 2; Figures 5, 6; Table 8)

Four bins of systems (one setting of `||A||_2, ||B||_2` each, three seeds per bin, the same for dimensions 10, 15, 20; `lip_gen_config.py`), trained with the imitation settings:

```
cd linear_lqr/lip_gen_experiment
bash run_lipgen.sh data      <lg> <cpu-workers>   # 36 databases
bash run_lipgen.sh ratio     <lg> <cpu-workers>   # Lipschitz ratio of each system
bash run_lipgen.sh jobs      <lg>                 # bins, Table 8 rows, job list
bash run_lipgen.sh train     <lg> <gpu ids...>    # 144 students
bash run_lipgen.sh aggregate <lg>                 # Figures 2, 5, 6
```

### 1.4 Tables and Figures

```
cd linear_lqr
python make_results.py --imitation <imit> --lipschitz <lip> --lipgen <lg>/selection --lipgen-runs <lg>/runs
```

writes the tables (`results/tables.tex`), the figures under the paper's file names (`results/figures/`) and the effective settings of every run (`results/settings.md`). The committed `linear_lqr/results/` holds the paper's results.

**Additional Notes:**

- Generated databases are fully regenerable (deterministic per seed); a small sample database is committed under ```linear_lqr/data_sample/```.
- `linear_lqr/test_hinf_admissibility.py` checks the H∞ solver against the closed-loop worst-case cost (CPU, under a minute).

## 2. Quadcopter Navigation (Table 1)

A neural-network agent is trained to fly a simulated Crazyflie quadcopter to a task-dependent target while avoiding no-fly boxes. A safe (**robust**, box-penalized) and an unsafe (**vanilla**) teacher are trained by unrolling through a differentiable simulator, and a student is then trained to imitate each teacher, with a cross-task split over target positions.

### 2.1 Running Experiments

The experiment is run in two steps — first the teachers, then the students:

```
cd quadcopter
python main.py --seed 42                                                          # STEP 1: train safe + unsafe teachers
python imitation_learning_experiment.py --teacher-dir results/seed=42_quadcopter  # STEP 2: train + evaluate the students
```

**Additional Notes:**

- Requires [Torchdyn](https://github.com/DiffEqML/torchdyn) (```pip install -r requirements.txt```); a GPU is recommended.
- `main.py` writes the teacher checkpoints under ```results/seed=<seed>_quadcopter/```. The student is trained to convergence (`train loss <= 1e-5`), so the training error is comparable across teachers while the cross-task test error is not.
- If a pre-generated reference-target directory is absent, ```setup.py``` falls back to a default grid of reachable targets, so the pipeline runs out of the box.

## 3. CRM via an LLM Agent (Table 1)

A LLaMA-3.2-1B-Instruct agent is fine-tuned with LoRA to imitate a GPT-5.2 teacher on an adaptation of the [ST-WebAgentBench](https://arxiv.org/abs/2410.06703) CRM benchmark (SuiteCRM inside BrowserGym), imitating a safe teacher (safety spec in the prompt) vs. an unsafe one (task goal only).

> **Note.** This setting requires an external stack — a live SuiteCRM instance (via Docker), the GPT-5.2 API, LLaMA weights, and a large amount of collected trajectory data — and therefore cannot be run on a clean machine out of the box. The complete code, data-generation pipeline, a small trajectory sample, and an **offline** smoke test are included.

### 3.1 Environment Setup

```
cd llm_crm/benchmark
docker compose -f suitecrm_setup/docker-compose.yaml up -d        # SuiteCRM at http://localhost:8080
Xvfb :99 -screen 0 1920x1080x24 -ac &                            # virtual display for the browser
make install                                                     # install the browsergym plugin; then: playwright install chromium
export OPENAI_API_KEY=<key>  WA_SUITECRM=http://localhost:8080  WA_GITLAB=http://localhost:8023  DISPLAY=:99
python st_bench_example.py                                        # sanity check: a GPT-5.2 agent runs one SuiteCRM task
```

### 3.2 Collecting Teacher Trajectories

```
cd ../data_generation
DISPLAY=:99 python collect_trajectories.py            # unsafe teacher
DISPLAY=:99 python collect_trajectories.py --safe     # safe teacher
```

### 3.3 Training and Evaluating the Student

```
cd ../training
LLAMA_PATH=/path/to/Llama-3.2-1B-Instruct python train_llama_il.py --data <safe|vanilla> --seed 0 --epochs 20
python evaluate_trained_model.py
python create_experiments_results_per_seed.py         # aggregate per-seed metrics into the table
```

### 3.4 Offline Smoke Test (no external services)

```
python test_smoke.py            # trajectory -> (prompt, action) formatting + exact-match eval + results aggregation
```

**Additional Notes:**

- The teacher is GPT-5.2 (set ```AGENT_MODEL``` to override); the student is LLaMA-3.2-1B-Instruct + LoRA.
- The model path is set via the ```LLAMA_PATH``` environment variable; collected trajectories via ```TRAINING_DATA_DIR```.
- See ```llm_crm/README.md``` and ```llm_crm/benchmark/README.md``` for the full setup, including SuiteCRM provisioning.

## Citation

For citing the paper you can use:

```
@article{slutzky2026agentic,
  title={Why Does Agentic Safety Fail to Generalize Across Tasks?},
  author={Slutzky, Yonatan and Alexander, Yotam and Slor, Tomer and Nagel, Yoav and Cohen, Nadav},
  journal={arXiv preprint arXiv:2605.06992},
  year={2026}
}
```
