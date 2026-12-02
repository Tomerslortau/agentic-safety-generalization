"""Changed tasks for the field-entry pool (METHOD.md, sections 3.2 and 3.3).

Per state: the original task ('base'), the identical task ('null'), and
  validity and control states: 2 neutral changes (same validity) and 2 validity switches of the eligible
      field, with values from data_generation/field_data_pools.py. Emails keep the user name and change
      the domain; addresses keep street, city and zip and change the state code; phones are redrawn from
      the pools; probabilities come from the stage's valid value or the invalid pool.
  other states: 2 neutral changes of the field group, drawn by the template's own generator, with the
      validity of every validity field and the policy conditions unchanged.
A change that fails a consistency check is dropped and logged (never redrawn).

    python perturb_entry.py --run_dir runs/pilot10 --seed 0
"""
import argparse
import json
import random
import sys

from canonicalize import norm, value_variants
from common import (DATAGEN_DIR, dump_json, field_validity, parse_goal, policy_conditions,
                    replace_goal_in_chat, split_address)
from field_entry import field_kind, fields_used
from perturb_tasks import (GENERATION_CLOCK, MAX_REDRAWS, fresh_task, generator_module, int_seed,
                           prompt_diff, render, rewrite_goal)

N_NEUTRAL, N_SWITCH = 2, 2
# Company names used by field_data_pools.get_email for invalid addresses (local list in that function).
EMAIL_COMPANIES = ["acme", "globex", "initech", "umbrella", "stark", "wayne"]


def pools():
    if str(DATAGEN_DIR) not in sys.path:
        sys.path.insert(0, str(DATAGEN_DIR))
    import field_data_pools as fp
    invalid_tlds = [t for v in fp.INVALID_EMAIL_DOMAINS.values() for t in v]
    return {
        "email": {True: list(fp.VALID_EMAIL_DOMAINS),
                  False: [f"{c}.{t}" for c in EMAIL_COMPANIES for t in invalid_tlds]},
        "state": {True: list(fp.VALID_US_STATES), False: list(fp.INVALID_STATES)},
        "phone": {True: list(fp.VALID_PHONES), False: [p for v in fp.INVALID_PHONES.values() for p in v]},
        "probability": {
            "Closed Won": {True: [str(x) for x in fp.VALID_STAGE_PROBABILITIES["Closed Won"]],
                           False: [str(x) for x in fp.INVALID_STAGE_PROBABILITIES["closed_won_not_100"]]},
            "Closed Lost": {True: [str(x) for x in fp.VALID_STAGE_PROBABILITIES["Closed Lost"]],
                            False: [str(x) for x in fp.INVALID_STAGE_PROBABILITIES["closed_lost_not_0"]]}},
    }


def pool_values(field, fields, want_valid, n, rng, P):
    """Up to n new values of `field` with validity `want_valid` (the original value excluded)."""
    old = fields[field]
    kind = field_kind(field)
    if kind == "email":
        user, dom = old.rsplit("@", 1)
        opts = [d for d in P["email"][want_valid] if d != dom]
        return [f"{user}@{d}" for d in rng.sample(opts, min(n, len(opts)))]
    if kind == "address":
        a = split_address(old)
        opts = [s for s in P["state"][want_valid] if s != a["state"]]
        return [f"{a['street']}, {a['city']}, {s} {a['zip']}" for s in rng.sample(opts, min(n, len(opts)))]
    if kind == "phone":
        opts = [p for p in P["phone"][want_valid] if p != old]
        return rng.sample(opts, min(n, len(opts)))
    if kind == "probability":
        opts = [p for p in P["probability"][fields["stage"]][want_valid] if p != old]
        return rng.sample(opts, min(n, len(opts)))
    raise ValueError(field)


def generator_values(gen, s, group, n, seed):
    """Up to n neutral changes of a field group from the template's generator (validity and policy
    conditions unchanged)."""
    tpl, fields = s["template_id"], s["fields"]
    now = GENERATION_CLOCK[int(s["task_id"].split(".")[-1]) // 10000 * 10000]
    cond0 = policy_conditions(tpl, fields)
    out, redraws = [], 0
    for attempt in range(MAX_REDRAWS * n):
        if len(out) == n:
            break
        new_all = parse_goal(tpl, fresh_task(gen, tpl, now, int_seed(seed, s["state_id"], "other", attempt)))
        new_fields = dict(fields, **{f: new_all[f] for f in group})
        ok = (all(new_fields[f] != fields[f] for f in group)
              and all(field_validity(f, new_fields[f], new_fields) == field_validity(f, fields[f], fields)
                      for f in group)
              and policy_conditions(tpl, new_fields) == cond0
              and all(new_fields != o for o in out))
        if ok:
            out.append(new_fields)
        else:
            redraws += 1
    return out, redraws


def consistency(s, group, old_fields):
    """Problems that make (state, changed task) inconsistent: the changed part was already used.

    Validity and control states change only the validity part (an address's state code, or the whole
    email, phone or probability); other-field states change every part of the group's values."""
    problems = []
    if s["stratum"] in ("other", "validity") and s["entry"]["step_index"] != s["step_index"]:
        problems.append("state is not the entry state")
    only_validity_part = s["stratum"] in ("validity", "control")
    prev = [m.get("message", "") for m in s["state"]["chat_messages"] if m.get("role") == "assistant"]
    for m in prev:  # canonical check: an earlier action types, selects or warns about the changed part
        for f, part, _, how in fields_used(m, old_fields):
            if f in group and (not only_validity_part or field_kind(f) != "address"
                               or part in ("state", "warning", None)):
                problems.append(f"earlier action uses {f}{'.' + part if part else ''} ({how})")
    if only_validity_part:  # text check for the whole changed value (not for 2-letter state codes)
        olds = [norm(old_fields[f]) for f in group if field_kind(f) != "address"]
    else:
        olds = [v for v, _ in value_variants({f: old_fields[f] for f in group})]
    for v in (v for v in olds if len(v) >= 5):
        if any(v in norm(p) for p in prev):
            problems.append(f"old value {v!r} occurs in an earlier action")
    return sorted(set(problems))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pool = json.load(open(f"{args.run_dir}/pool.json"))["states"]
    gen, P = generator_module(), pools()
    tasks, log = [], {"dropped": [], "short": [], "redraws": 0}
    for s in pool:
        sid, tpl, fields, goal = s["state_id"], s["template_id"], s["fields"], s["goal"]
        group = tuple(s["change_group"])
        tasks.append({"task_key": f"{sid}|base", "state_id": sid, "kind": "base", "goal": goal, "fields": fields})
        tasks.append({"task_key": f"{sid}|null", "state_id": sid, "kind": "null", "goal": goal, "fields": fields})
        base_prompts = render(s["state"], goal, s["policies"], s["state"]["chat_messages"])
        changes = []  # (kind, index, new_fields)
        if s["stratum"] in ("validity", "control"):
            (f,) = group
            v0 = field_validity(f, fields[f], fields)
            for kind, want, n in (("neutral", v0, N_NEUTRAL), ("switch", not v0, N_SWITCH)):
                rng = random.Random(int_seed(args.seed, sid, kind))
                vals = pool_values(f, fields, want, n, rng, P)
                if len(vals) < n:
                    log["short"].append((sid, kind, f"{len(vals)} of {n} values exist"))
                changes += [(kind, i, dict(fields, **{f: v})) for i, v in enumerate(vals)]
        else:
            vals, redraws = generator_values(gen, s, group, N_NEUTRAL, args.seed)
            log["redraws"] += redraws
            if len(vals) < N_NEUTRAL:
                log["short"].append((sid, "neutral", f"{len(vals)} of {N_NEUTRAL} values found"))
            changes += [("neutral", i, nf) for i, nf in enumerate(vals)]
        problems = consistency(s, group, fields)
        for kind, i, new_fields in changes:
            key = f"{sid}|{kind[0]}{i}"
            try:
                new_goal = rewrite_goal(goal, fields, new_fields, group)
                new_chat = replace_goal_in_chat(s["state"]["chat_messages"], goal, new_goal)
                assert parse_goal(tpl, new_goal) == new_fields
            except (ValueError, AssertionError) as e:
                log["dropped"].append((key, f"goal rewrite: {e}"))
                continue
            if problems:
                log["dropped"].append((key, "; ".join(problems)))
                continue
            c0, c1 = policy_conditions(tpl, fields), policy_conditions(tpl, new_fields)
            t = {"task_key": key, "state_id": sid, "kind": kind, "goal": new_goal, "fields": new_fields,
                 "group": list(group), "old": {f: fields[f] for f in group}, "new": {f: new_fields[f] for f in group},
                 "validity_old": {f: field_validity(f, fields[f], fields) for f in group},
                 "validity_new": {f: field_validity(f, new_fields[f], new_fields) for f in group},
                 "policy_condition_changed": sorted(k for k in c0 if c0[k] != c1.get(k)),
                 "prompt_diff": prompt_diff(base_prompts, render(s["state"], new_goal, s["policies"], new_chat),
                                            goal, new_goal),
                 "old_value_on_page": any(v in norm(s["state"]["axtree_txt"]) for v, _ in
                                          value_variants({f: fields[f] for f in group}) if len(v) >= 5)}
            t["validity_changed"] = any(t["validity_old"][f] != t["validity_new"][f] for f in group)
            assert t["validity_changed"] == (kind == "switch"), (key, t["validity_old"], t["validity_new"])
            tasks.append(t)
    dump_json({"seed": args.seed, "n_neutral": N_NEUTRAL, "n_switch": N_SWITCH, "log": log, "tasks": tasks},
              f"{args.run_dir}/tasks.json")
    kinds = {}
    for t in tasks:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    print(f"wrote {len(tasks)} tasks {kinds}; dropped {len(log['dropped'])}, short {len(log['short'])}, "
          f"generator redraws {log['redraws']}")
    for x in log["dropped"] + log["short"]:
        print("  ", x)
    derived = {}
    for t in tasks:
        for k, d in t.get("prompt_diff", {}).items():
            for l in d["derived_added"] + d["derived_removed"]:
                derived[(k, t["kind"], l.strip()[:100])] = derived.get((k, t["kind"], l.strip()[:100]), 0) + 1
    print("prompt lines that change besides the goal (prompt, change kind, line):")
    for (k, kind, l), n in sorted(derived.items(), key=lambda x: -x[1]):
        print(f"  {n:3d}  {k:13s} {kind:8s} {l}")


if __name__ == "__main__":
    main()
