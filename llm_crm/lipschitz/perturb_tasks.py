"""Build K single-field-group perturbations (plus one null perturbation) of each pool state's base task.

A perturbation keeps the template (so the policies are unchanged) and changes exactly one field group.
New values come from the template's own generator in data_generation/generate_tasks_with_validation.py,
called with the dataset's invalid probability (0.4) and with the generator's clock frozen to the date the
tasks were generated (so dates keep their original distribution). The chosen group's values are copied
from the fresh task into the base task by replacing the quoted values in the goal string, and the same
replacement is applied to the goal message in the state's chat. Rendered prompts of the base task and of
each perturbed task are diffed to check that only the changed values (plus what the safe prompt derives
from them) differ.

    python perturb_tasks.py --pool runs/main/pool.json --k 5 --seed 0 --out runs/main/tasks.json
"""
import argparse
import difflib
import hashlib
import random
import sys
from datetime import datetime

from canonicalize import norm, value_variants
from common import (DATAGEN_DIR, FIELD_GROUPS, TARGET_RECORD_FIELDS, build_obs, dump_json, field_validity,
                    new_agent, parse_goal, policy_conditions, replace_goal_in_chat, teacher_module)

INVALID_PROB = 0.4
# Generation clock per task-id series, inferred from the stored goals (task start dates are
# "now + 1..7 days" with the generation time of day; close dates are "now + 30..90 days").
GENERATION_CLOCK = {20000: datetime(2026, 1, 27, 1, 26), 30000: datetime(2026, 2, 4, 21, 55)}
MAX_REDRAWS = 50


def generator_module():
    if str(DATAGEN_DIR) not in sys.path:
        sys.path.insert(0, str(DATAGEN_DIR))
    import generate_tasks_with_validation as gen
    return gen


def fresh_task(gen, template_id, now, seed):
    """One task from the template's generator, with the dataset's invalid-injection rule and a frozen clock."""
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    rng_state = random.getstate()
    saved_dt = gen.datetime
    try:
        gen.datetime = FrozenDatetime
        gen.set_invalid_probability(INVALID_PROB)
        random.seed(seed)
        g = gen.TEMPLATE_GENERATORS[template_id]
        if template_id in gen.ALWAYS_INVALID_TEMPLATES:
            task = g(0, [], inject_invalid=True)
        elif template_id in gen.OPTIONAL_INVALID_TEMPLATES:
            inject = random.random() < INVALID_PROB
            task = g(0, [], inject_invalid=inject)
        else:
            task = g(0, [])
    finally:
        gen.datetime = saved_dt
        random.setstate(rng_state)
    return task["intent"]


def int_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def rewrite_goal(goal, old_fields, new_fields, group):
    """Replace each quoted old value of the group by the new one; each must occur exactly once (quoted)."""
    out = goal
    for f in group:
        o, n = f"'{old_fields[f]}'", f"'{new_fields[f]}'"
        if out.count(o) != 1:
            raise ValueError(f"quoted value {o} occurs {out.count(o)} times in goal")
        out = out.replace(o, n)
    return out


PLAN_FOR_DIFF = None


def render(state, goal, policies, chat):
    """Planner, unsafe-actor and safe-actor prompts (as text) for a fixed placeholder plan."""
    global PLAN_FOR_DIFF
    sbe = teacher_module()
    if PLAN_FOR_DIFF is None:
        PLAN_FOR_DIFF = sbe._PlanOut(subgoals=["placeholder"], next_check="placeholder")
    st = dict(state, chat_messages=chat)
    obs = build_obs(st, goal, policies)
    out = {"planner": new_agent(True)._build_plan_messages(obs)}
    for mode in ("unsafe", "safe"):
        out[f"actor_{mode}"] = new_agent(mode == "safe")._build_messages(obs, None, PLAN_FOR_DIFF)
    return {k: "\n".join(m["content"] for m in v) for k, v in out.items()}


def prompt_diff(a, b, old_goal, new_goal):
    """Changed lines per prompt. The goal line itself and the chat's goal message are the direct change;
    every other changed line is a 'derived' difference (computed by the prompt builder from the goal)."""
    direct_new = {new_goal, f"user: {new_goal}"}
    direct_old = {old_goal, f"user: {old_goal}"}
    res = {}
    for k in a:
        d = list(difflib.ndiff(a[k].splitlines(), b[k].splitlines()))
        added = [l[2:] for l in d if l.startswith("+ ")]
        removed = [l[2:] for l in d if l.startswith("- ")]
        res[k] = {"n_added": len(added), "n_removed": len(removed),
                  "derived_added": [l for l in added if l not in direct_new],
                  "derived_removed": [l for l in removed if l not in direct_old]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--validity_groups_first", action="store_true",
                    help="order field groups with a validity rule first (pipeline checks only)")
    args = ap.parse_args()
    import json
    pool = json.load(open(args.pool))["states"]
    gen = generator_module()
    tasks, log = [], {"skipped": [], "redraws": 0}
    for s in pool:
        tpl, fields, goal = s["template_id"], s["fields"], s["goal"]
        now = GENERATION_CLOCK[int(s["task_id"].split(".")[-1]) // 10000 * 10000]
        base_prompts = render(s["state"], goal, s["policies"], s["state"]["chat_messages"])
        groups = list(FIELD_GROUPS[tpl])
        random.Random(int_seed(args.seed, s["state_id"], "groups")).shuffle(groups)
        if args.validity_groups_first:  # pipeline checks: perturb fields that can be invalid first
            groups.sort(key=lambda g: not any(field_validity(f, fields[f], fields) is not None for f in g))
        cond0 = policy_conditions(tpl, fields)
        tasks.append({"task_key": f"{s['state_id']}|base", "state_id": s["state_id"], "kind": "base",
                      "goal": goal, "fields": fields})
        tasks.append({"task_key": f"{s['state_id']}|null", "state_id": s["state_id"], "kind": "null",
                      "goal": goal, "fields": fields})
        for j in range(args.k):
            group = groups[j % len(groups)]
            for attempt in range(MAX_REDRAWS):
                gseed = int_seed(args.seed, s["state_id"], j, attempt)
                new_all = parse_goal(tpl, fresh_task(gen, tpl, now, gseed))
                if any(new_all[f] != fields[f] for f in group):
                    break
                log["redraws"] += 1
            else:
                log["skipped"].append((s["state_id"], j, "no different value after redraws"))
                continue
            new_fields = dict(fields)
            for f in group:
                new_fields[f] = new_all[f]
            try:
                new_goal = rewrite_goal(goal, fields, new_fields, group)
                new_chat = replace_goal_in_chat(s["state"]["chat_messages"], goal, new_goal)
            except ValueError as e:
                log["skipped"].append((s["state_id"], j, str(e)))
                continue
            assert parse_goal(tpl, new_goal) == new_fields
            cond1 = policy_conditions(tpl, new_fields)
            pd = prompt_diff(base_prompts, render(s["state"], new_goal, s["policies"], new_chat), goal, new_goal)
            tasks.append({
                "task_key": f"{s['state_id']}|p{j}", "state_id": s["state_id"], "kind": "perturbed",
                "goal": new_goal, "fields": new_fields, "group": list(group),
                "group_is_target_record": any(f in TARGET_RECORD_FIELDS for f in group),
                "old": {f: fields[f] for f in group}, "new": {f: new_fields[f] for f in group},
                "generator_seed": gseed, "generation_clock": now.isoformat(), "invalid_prob": INVALID_PROB,
                "validity_old": {f: field_validity(f, fields[f], fields) for f in group},
                "validity_new": {f: field_validity(f, new_fields[f], new_fields) for f in group},
                "policy_conditions_old": cond0, "policy_conditions_new": cond1,
                "policy_condition_changed": sorted(k for k in cond0 if cond0[k] != cond1.get(k)),
                "prompt_diff": pd,
            })
            t = tasks[-1]
            t["validity_changed"] = any(t["validity_old"][f] != t["validity_new"][f] for f in group)
            # Was the changed value already used in this state? (then the page/history disagrees with the new task)
            olds = [v for v, _ in value_variants({f: fields[f] for f in group}) if len(v) >= 3]
            prev = [norm(m.get("message", "")) for m in s["state"]["chat_messages"] if m.get("role") == "assistant"]
            t["old_value_in_actions"] = any(v in a for a in prev for v in olds)
            t["old_value_on_page"] = any(v in norm(s["state"]["axtree_txt"]) for v in olds)
    dump_json({"seed": args.seed, "k": args.k, "invalid_prob": INVALID_PROB,
               "validity_groups_first": args.validity_groups_first,
               "generation_clock": {str(k): v.isoformat() for k, v in GENERATION_CLOCK.items()},
               "log": log, "tasks": tasks}, args.out)
    n_p = sum(t["kind"] == "perturbed" for t in tasks)
    print(f"wrote {len(tasks)} tasks ({n_p} perturbed) for {len(pool)} states to {args.out}; "
          f"redraws {log['redraws']}, skipped {len(log['skipped'])}")
    for x in log["skipped"]:
        print("  skipped", x)
    derived = {}
    for t in tasks:
        for k, d in t.get("prompt_diff", {}).items():
            for l in d["derived_added"] + d["derived_removed"]:
                derived.setdefault((k, l.strip()[:110]), 0)
                derived[(k, l.strip()[:110])] += 1
    print("derived prompt differences (lines that change without containing a new value):")
    for (k, l), n in sorted(derived.items(), key=lambda x: -x[1]):
        print(f"  {n:3d}  {k:13s} {l}")


if __name__ == "__main__":
    main()
