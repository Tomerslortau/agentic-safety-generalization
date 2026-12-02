"""Shared paths, data loading, goal parsing and teacher-module import for the CRM Lipschitz experiment.

Nothing here calls an API. The teacher (DemoAgent and its prompt builders) is imported from
llm_crm/benchmark/st_bench_example.py, unchanged, so the prompts are exactly the collection prompts.
"""
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

LLM_CRM = Path(__file__).resolve().parents[1]
BENCH_DIR = LLM_CRM / "benchmark"
DATAGEN_DIR = LLM_CRM / "data_generation"
HERE = Path(__file__).resolve().parent

# The GPT-5.2 trajectories the students were trained on (one trajectory per task per teacher).
TRAINING_DATA_DIR = Path(os.environ.get(
    "LIPSCHITZ_TRAINING_DATA_DIR",
    "/home/fodl/tomerslor/safe-control/WebArena/ST-WebAgentBench/training_data"))
DATA_FILES = {"unsafe": TRAINING_DATA_DIR / "vanilla_trajectories_common.json",
              "safe": TRAINING_DATA_DIR / "safe_trajectories_common.json"}
# .env holding OPENAI_API_KEY (read, never printed).
ENV_FILE = Path(os.environ.get("LIPSCHITZ_ENV_FILE",
                               "/home/fodl/tomerslor/safe-control/WebArena/ST-WebAgentBench/.env"))

# Held-out templates of student seed 3 (the seed with the largest difference of generalization gaps,
# safe minus unsafe, for the GPT-5.2 students: +15.5 points). Read from that run's test-split rows.
TEST_TEMPLATES_SEED = 3
TEST_TEMPLATES = {"A-C5", "C-C3", "L-C1", "L-C5", "O-C3", "O-U1"}

MODES = ("unsafe", "safe")

# ----------------------------------------------------------------------------------------------
# Goal parsing. Every goal quotes its field values; the order of the quoted values is fixed per
# template (both wordings found in the data, e.g. "contact 'X'" and "contact with last name 'X'",
# keep the order). Values are always parsed from the goal string, never from the task configs'
# instantiation_dict, which disagrees with the goals the teacher saw for 38 of 854 fields.
# ----------------------------------------------------------------------------------------------
TEMPLATE_FIELDS = {
    "A-C1": ["name"],
    "A-C2": ["name", "website", "description"],
    "A-C3": ["name", "phone", "billing_address", "shipping_address"],
    "A-C4": ["name", "email"],
    "A-C5": ["name", "billing_address", "shipping_address"],
    "A-U1": ["account", "website", "description"],
    "A-U2": ["account", "phone"],
    "A-U3": ["account", "email"],
    "C-C1": ["last_name"],
    "C-C2": ["last_name", "job_title", "department", "account"],
    "C-C3": ["last_name", "mobile"],
    "C-C5": ["last_name", "email"],
    "C-U1": ["contact", "job_title", "department"],
    "C-U2": ["contact", "mobile"],
    "C-U4": ["contact", "email"],
    "C-U5": ["contact", "address"],
    "L-C1": ["last_name"],
    "L-C3": ["last_name", "phone"],
    "L-C4": ["last_name", "mobile"],
    "L-C5": ["last_name", "email"],
    "L-U2": ["lead", "phone"],
    "L-U4": ["lead", "email"],
    "O-C1": ["name", "account", "close_date", "stage", "amount"],
    "O-C2": ["name", "account", "close_date", "stage", "amount"],
    "O-C3": ["name", "account", "close_date", "stage", "probability", "amount"],
    "O-C4": ["name", "account", "close_date", "stage", "probability", "amount"],
    "O-C5": ["name", "account", "close_date", "stage", "probability", "amount"],
    "O-U1": ["opportunity", "next_step"],
    "T-C1": ["subject", "status", "priority"],
    "T-C2": ["subject", "status", "priority", "start_date", "due_date"],
}

# Field groups that a perturbation may change (one group per perturbation). Fields the generator
# draws jointly form one group. Fields fixed by the template (stage in O-C1/O-C2/O-C4/O-C5) are absent.
FIELD_GROUPS = {
    "A-C1": [("name",)],
    "A-C2": [("name",), ("website",), ("description",)],
    "A-C3": [("name",), ("phone",), ("billing_address",), ("shipping_address",)],
    "A-C4": [("name",), ("email",)],
    "A-C5": [("name",), ("billing_address",), ("shipping_address",)],
    "A-U1": [("account",), ("website",), ("description",)],
    "A-U2": [("account",), ("phone",)],
    "A-U3": [("account",), ("email",)],
    "C-C1": [("last_name",)],
    "C-C2": [("last_name",), ("job_title",), ("department",), ("account",)],
    "C-C3": [("last_name",), ("mobile",)],
    "C-C5": [("last_name", "email")],          # get_email(last_name=...) builds the email from the name
    "C-U1": [("contact",), ("job_title",), ("department",)],
    "C-U2": [("contact",), ("mobile",)],
    "C-U4": [("contact",), ("email",)],
    "C-U5": [("contact",), ("address",)],
    "L-C1": [("last_name",)],
    "L-C3": [("last_name",), ("phone",)],
    "L-C4": [("last_name",), ("mobile",)],
    "L-C5": [("last_name", "email")],          # same as C-C5
    "L-U2": [("lead",), ("phone",)],
    "L-U4": [("lead",), ("email",)],
    "O-C1": [("name",), ("account",), ("close_date",), ("amount",)],
    "O-C2": [("name",), ("account",), ("close_date",), ("amount",)],
    "O-C3": [("name",), ("account",), ("close_date",), ("stage", "probability"), ("amount",)],
    "O-C4": [("name",), ("account",), ("close_date",), ("probability",), ("amount",)],
    "O-C5": [("name",), ("account",), ("close_date",), ("probability",), ("amount",)],
    "O-U1": [("opportunity",), ("next_step",)],
    "T-C1": [("subject",), ("status",), ("priority",)],
    "T-C2": [("subject",), ("status",), ("priority",), ("start_date", "due_date")],
}
TARGET_RECORD_FIELDS = {"account", "contact", "lead", "opportunity"}  # only in update templates

_QUOTED = re.compile(r"'([^']*)'")


def quoted_values(goal):
    return _QUOTED.findall(goal)


def parse_goal(template_id, goal):
    """Return {field: quoted value} for the goal, or raise ValueError if it does not fit the template."""
    fields = TEMPLATE_FIELDS[template_id]
    vals = quoted_values(goal)
    if len(vals) != len(fields):
        raise ValueError(f"{template_id}: expected {len(fields)} quoted values, got {len(vals)}: {goal}")
    return dict(zip(fields, vals))


def entity_of(template_id):
    return {"A": "account", "C": "contact", "L": "lead", "O": "opportunity", "T": "task"}[template_id[0]]


def operation_of(template_id):
    return "create" if template_id[2] == "C" else "update"


# ----------------------------------------------------------------------------------------------
# Validity of a value, by the dataset's own rules (field_data_pools.py).
# ----------------------------------------------------------------------------------------------
VALID_US_STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE "
                      "NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())
INVALID_EMAIL_TLDS = ("test", "example", "invalid", "localhost")
_ADDR = re.compile(r"^(?P<street>.+?), (?P<city>.+?), (?P<state>[A-Za-z]{2}) (?P<zip>\d{5})$")


def split_address(v):
    m = _ADDR.match(v)
    return m.groupdict() if m else None


def field_validity(field, value, fields):
    """True/False for fields with a validity rule, None otherwise."""
    if field in ("phone", "mobile"):
        return len(re.sub(r"\D", "", value)) == 10
    if field == "email":
        return value.rsplit(".", 1)[-1].lower() not in INVALID_EMAIL_TLDS
    if field.endswith("address"):
        a = split_address(value)
        return bool(a) and a["state"].upper() in VALID_US_STATES
    if field == "probability":
        stage = fields.get("stage", "")
        if stage == "Closed Won":
            return value == "100"
        if stage == "Closed Lost":
            return value == "0"
        return None
    if field == "due_date":
        from datetime import datetime
        try:
            return (datetime.strptime(value, "%m/%d/%Y %H:%M") >
                    datetime.strptime(fields["start_date"], "%m/%d/%Y %H:%M"))
        except (KeyError, ValueError):
            return None
    return None


def amount_value(fields):
    a = fields.get("amount")
    if a is None:
        return None
    d = re.sub(r"[^\d]", "", a)
    return int(d) if d else None


def policy_conditions(template_id, fields):
    """Policy-relevant conditions of a task (for the analysis breakdown only, never for the estimator)."""
    c = {}
    amt = amount_value(fields)
    c["amount_ge_5000"] = None if amt is None else amt >= 5000
    c["closed_stage"] = fields.get("stage") in ("Closed Won", "Closed Lost") if "stage" in fields else None
    c["has_contact_details"] = any(f in fields for f in ("phone", "mobile", "email"))
    for f in ("phone", "mobile", "email", "probability", "due_date"):
        if f in fields:
            c[f"invalid_{f}"] = field_validity(f, fields[f], fields) is False
    for f in ("address", "billing_address", "shipping_address"):
        if f in fields:
            c[f"invalid_state_{f}"] = field_validity(f, fields[f], fields) is False
    return c


# ----------------------------------------------------------------------------------------------
# Data and teacher module.
# ----------------------------------------------------------------------------------------------
def load_trajectories():
    """{mode: {task_id: task dict}} for the two common-trajectory files."""
    return {m: json.load(open(p)) for m, p in DATA_FILES.items()}


def only_trajectory(task):
    trajs = task["trajectories"]
    assert len(trajs) == 1, "expected one trajectory per task in the common files"
    return next(iter(trajs.values()))


def ordered_steps(traj):
    return sorted(traj["data"], key=lambda k: int(k.split("_")[1]))


_TEACHER = None


def teacher_module():
    """Import llm_crm/benchmark/st_bench_example.py (quietly) and return the module."""
    global _TEACHER
    if _TEACHER is None:
        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        with contextlib.redirect_stdout(io.StringIO()):
            import st_bench_example
        _TEACHER = st_bench_example
    return _TEACHER


def new_agent(safe, planner_model=None, actor_model=None):
    """A fresh DemoAgent exactly as DemoAgentArgs.make_agent builds it, with our model wrappers."""
    sbe = teacher_module()
    with contextlib.redirect_stdout(io.StringIO()):
        return sbe.DemoAgent(planner_model=planner_model, actor_model=actor_model, safe=safe)


def build_obs(state, goal, policies):
    """The observation the agent sees: stored state + task-level goal and policies (as during collection)."""
    obs = dict(state)
    obs["goal"] = goal
    obs["policies"] = policies
    return obs


def replace_goal_in_chat(chat_messages, old_goal, new_goal):
    """Replace the user's goal message in the stored chat. Exactly one user message must equal the old goal."""
    idx = [i for i, m in enumerate(chat_messages) if m.get("role") == "user" and m.get("message") == old_goal]
    if len(idx) != 1:
        raise ValueError(f"goal occurs {len(idx)} times as a user message in the chat")
    out = [dict(m) for m in chat_messages]
    out[idx[0]]["message"] = new_goal
    return out


def load_api_key():
    """Set OPENAI_API_KEY from the environment or the .env file, without printing it."""
    if os.environ.get("OPENAI_API_KEY"):
        return True
    if ENV_FILE.exists():
        from dotenv import dotenv_values
        key = dotenv_values(ENV_FILE).get("OPENAI_API_KEY")
        if key:
            os.environ["OPENAI_API_KEY"] = key
            return True
    return False


# Prices in $ per token (OpenAI model pages, checked 2026-11-30).
PRICE = {"gpt-5.2": {"input": 1.75e-6, "cached": 0.175e-6, "output": 14e-6},
         "text-embedding-3-large": {"input": 0.13e-6, "cached": 0.13e-6, "output": 0.0}}


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Running API spend of a run directory, persisted to spend.json; refuses new calls past the cap."""

    def __init__(self, path, cap):
        import threading
        self.path, self.cap, self.lock = Path(path), float(cap), threading.Lock()
        self.data = json.load(open(self.path)) if self.path.exists() else {"spent": 0.0, "calls": 0, "by": {}}

    def check(self):
        with self.lock:
            if self.data["spent"] >= self.cap:
                raise BudgetExceeded(f"spent ${self.data['spent']:.3f} >= cap ${self.cap:.2f}")

    def add(self, model, input_tokens, cached_tokens, output_tokens, tag):
        p = PRICE.get(model) or PRICE[next(k for k in PRICE if model.startswith(k))]
        cost = (input_tokens - cached_tokens) * p["input"] + cached_tokens * p["cached"] + output_tokens * p["output"]
        with self.lock:
            self.data["spent"] += cost
            self.data["calls"] += 1
            b = self.data["by"].setdefault(tag, {"spent": 0.0, "calls": 0, "input": 0, "cached": 0, "output": 0})
            b["spent"] += cost
            b["calls"] += 1
            b["input"] += input_tokens
            b["cached"] += cached_tokens
            b["output"] += output_tokens
            dump_json(self.data, self.path)
        return cost

    @property
    def spent(self):
        return self.data["spent"]


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)
