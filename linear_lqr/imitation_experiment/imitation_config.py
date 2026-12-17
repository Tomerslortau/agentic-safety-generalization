"""Configuration of the imitation experiments (Appendix L.2); part (c) (Appendix L.3) trains with the same settings."""

# Systems and data (generate_database.py)
SEEDS = (14, 48, 99)
DIMS = (10, 15, 20)
SYSTEMS_PER_N2 = 800          # tasks per system: 800 m^2
A_NORM = 0.5                  # ||A||_2
B_NORM = 0.5                  # ||B||_2

# Student network and optimizer (both regimes)
MODEL = dict(hidden_dim=2048, num_layers=3, activation="gelu", use_layernorm=True)
OPT = dict(lr=1e-5, min_lr=1e-9, patience=5, rel_tol=0.01)

# Infinite-sample limit (L.2.2): batch size and epoch cap per m
VALUE = {10: dict(batch_size=256, max_epochs=10000),
         15: dict(batch_size=1024, max_epochs=6000),
         20: dict(batch_size=1024, max_epochs=4000)}

# Finite-sample regime (L.2.3): batch size and epoch cap per m; 10 m^2 tasks, 4 m^2 training
# states per task, m held-out states per training task
POLICY = {10: dict(batch_size=256, max_epochs=2000),
          15: dict(batch_size=1024, max_epochs=500),
          20: dict(batch_size=1024, max_epochs=500)}


def finite_sample_counts(m):
    return dict(num_tasks=10 * m * m, train_states=4 * m * m, test_states=m)


# Queue order: longest runs first (by the cap on optimizer steps), so the queue ends evenly.
ORDER = (("value", 10), ("policy", 20), ("policy", 10), ("value", 20), ("value", 15), ("policy", 15))
