"""Add, for each state, one more task that changes the SAME field group as task A (p0) to a second new value,
with the opposite validity where the field can be invalid (else another value of the same validity).

    python add_same_field_tasks.py --run_dir runs/check5 --states s1,s2,...
"""
import argparse
import json
import random
import sys

from canonicalize import norm, value_variants
from common import DATAGEN_DIR, dump_json, field_validity, parse_goal, policy_conditions, replace_goal_in_chat
from perturb_tasks import GENERATION_CLOCK, fresh_task, generator_module, int_seed, rewrite_goal


def forced_value(gen, tpl, field, fields, want_valid, seed):
    """A new value for `field` from the dataset's own pools, valid or invalid as requested."""
    sys.path.insert(0, str(DATAGEN_DIR))
    import field_data_pools as fp
    random.seed(seed)
    if field in ("phone", "mobile"):
        return fp.get_phone(force_valid=want_valid)[0]
    if field == "probability":
        return str(fp.get_probability_for_stage(fields["stage"], force_valid=want_valid)[0])
    if field.endswith("address"):
        a = gen.generate_address()
        if not want_valid:
            a["state"] = fp.get_state(force_valid=False)[0]
        return f"{a['street']}, {a['city']}, {a['state']} {a['zip']}"
    raise ValueError(field)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    gen = generator_module()
    pool = {s["state_id"]: s for s in json.load(open(f"{args.run_dir}/pool.json"))["states"]}
    T = json.load(open(f"{args.run_dir}/tasks.json"))
    by = {t["task_key"]: t for t in T["tasks"]}
    for sid in args.states.split(","):
        s, a = pool[sid], by[f"{sid}|p0"]
        tpl, fields, group = s["template_id"], s["fields"], a["group"]
        assert len(group) == 1, group
        f = group[0]
        a_valid = a["validity_new"][f]
        for attempt in range(50):
            seed = int_seed(args.seed, sid, "same_field", attempt)
            if a_valid is None:  # no validity rule: another value from the template's generator
                now = GENERATION_CLOCK[int(s["task_id"].split(".")[-1]) // 10000 * 10000]
                v = parse_goal(tpl, fresh_task(gen, tpl, now, seed))[f]
            else:
                v = forced_value(gen, tpl, f, fields, not a_valid, seed)
            if v not in (fields[f], a["new"][f]):
                break
        new_fields = dict(fields, **{f: v})
        goal = rewrite_goal(s["goal"], fields, new_fields, group)
        replace_goal_in_chat(s["state"]["chat_messages"], s["goal"], goal)  # check it applies
        c0, c1 = policy_conditions(tpl, fields), policy_conditions(tpl, new_fields)
        olds = [x for x, _ in value_variants({f: fields[f]}) if len(x) >= 3]
        prev = [norm(m.get("message", "")) for m in s["state"]["chat_messages"] if m.get("role") == "assistant"]
        t = {"task_key": f"{sid}|p2", "state_id": sid, "kind": "perturbed", "goal": goal, "fields": new_fields,
             "group": [f], "group_is_target_record": False, "old": {f: fields[f]}, "new": {f: v},
             "generator_seed": seed, "same_field_as": f"{sid}|p0",
             "validity_old": {f: field_validity(f, fields[f], fields)},
             "validity_new": {f: field_validity(f, v, new_fields)},
             "policy_conditions_old": c0, "policy_conditions_new": c1,
             "policy_condition_changed": sorted(k for k in c0 if c0[k] != c1.get(k)),
             "old_value_in_actions": any(x in p for p in prev for x in olds)}
        t["validity_changed"] = t["validity_old"][f] != t["validity_new"][f]
        T["tasks"] = [x for x in T["tasks"] if x["task_key"] != t["task_key"]] + [t]
        print(f"{sid} [{tpl}] {f}: original {fields[f]!r} | A {a['new'][f]!r} (valid {a_valid}) | "
              f"C {v!r} (valid {t['validity_new'][f]})")
    dump_json(T, f"{args.run_dir}/tasks.json")


if __name__ == "__main__":
    main()
