"""Sample the field-entry state pool (METHOD.md, section 3.1).

Strata (shares of --n_states):
  validity  (60%)  field-entry state of the template's eligible validity field (field_entry.ELIGIBLE);
                   round-robin over the 13 template fields, interleaving field types (email, phone,
                   address, probability), alternating source teacher
  other     (20%)  field-entry state of another field group, none of whose fields has been entered yet;
                   round-robin over all templates, alternating source teacher
  control   (20%)  a state before the trajectory's first field entry, in an eligible template;
                   round-robin over the eligible templates, alternating source teacher
Entries whose action is ambiguous (the typed value equals another field's value) are skipped.

    python build_entry_pool.py --n_states 200 --seed 0 --out runs/main/pool.json
"""
import argparse
import random

from common import FIELD_GROUPS, MODES, TEST_TEMPLATES, dump_json, load_trajectories, only_trajectory
from field_entry import ELIGIBLE, all_entries, eligible_fields, field_kind

KIND_ORDER = ("email", "phone", "address", "probability")


def interleaved_eligible(rng):
    """Eligible (template, field) pairs, shuffled within field type, then interleaved across types."""
    by_kind = {k: sorted(t for t, f in ELIGIBLE.items() if field_kind(f) == k) for k in KIND_ORDER}
    for k in KIND_ORDER:
        rng.shuffle(by_kind[k])
    order = []
    while any(by_kind.values()):
        for k in KIND_ORDER:
            if by_kind[k]:
                order.append(by_kind[k].pop(0))
    return order


def state_record(data, E, mode, tid, step_index, stratum, change_group, entry):
    e = E[(mode, tid)]
    task = data[mode][tid]
    tr = only_trajectory(task)
    k = e["steps"][step_index]
    tpl = e["template_id"]
    return {
        "state_id": f"{mode}:{tid.split('.')[-1]}:{k}",
        "source_teacher": mode, "task_id": tid, "template_id": tpl,
        "template_group": "test" if tpl in TEST_TEMPLATES else "train",
        "step_key": k, "step_index": step_index, "n_steps": len(e["steps"]),
        "stratum": stratum, "change_group": list(change_group), "entry": entry,
        "goal": e["goal"], "fields": e["fields"], "policies": task["policy"],
        "recorded_action": tr["data"][k]["action"], "state": tr["data"][k]["state"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_states", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    data = load_trajectories()
    assert eligible_fields(data)[0] == ELIGIBLE
    E = all_entries(data)
    n_valid = round(0.6 * args.n_states)
    n_other = round(0.2 * args.n_states)
    n_control = args.n_states - n_valid - n_other

    # candidates
    cand_valid, cand_other, cand_control = {}, {}, {}
    for (mode, tid), e in E.items():
        tpl = e["template_id"]
        f = ELIGIBLE.get(tpl)
        if f:
            v = e["validity_entries"].get(f)
            if v and not v["ambiguous"]:
                cand_valid.setdefault((tpl, mode), []).append((tid, v["step_index"], (f,), v))
            if e["first_entry"]:
                for i in range(e["first_entry"]):
                    cand_control.setdefault((tpl, mode), []).append(
                        (tid, i, (f,), {"first_entry_index": e["first_entry"]}))
        for g in FIELD_GROUPS[tpl]:
            if f in g and len(g) == 1:
                continue
            ent = [e["entries"][x] for x in g if x in e["entries"]]
            if not ent or any(x["ambiguous"] for x in ent):
                continue
            first = min(ent, key=lambda x: x["step_index"])
            cand_other.setdefault((tpl, mode), []).append((tid, first["step_index"], g, first))

    pool, used = [], set()

    def take(cands, key_order, n, stratum, mode_start):
        got, i, misses = 0, 0, 0
        while got < n and misses < 2 * len(key_order) + 2:
            L = len(key_order)
            tpl = key_order[i % L]
            # alternate teachers within a cycle, and give each key the other teacher in the next cycle
            mode = MODES[(i + (i // L if L % 2 == 0 else 0) + mode_start) % 2]
            i += 1
            for m in (mode, MODES[1 - MODES.index(mode)]):
                opts = [c for c in cands.get((tpl, m), []) if (m, c[0], c[1]) not in used]
                if opts:
                    tid, step_index, group, entry = rng.choice(opts)
                    used.add((m, tid, step_index))
                    pool.append(state_record(data, E, m, tid, step_index, stratum, group, entry))
                    got += 1
                    misses = 0
                    break
            else:
                misses += 1
        return got

    order_valid = interleaved_eligible(rng)
    order_other = sorted({t for t, _ in cand_other})
    rng.shuffle(order_other)
    got = {"validity": take(cand_valid, order_valid, n_valid, "validity", 0),
           "other": take(cand_other, order_other, n_other, "other", 1),
           "control": take(cand_control, order_valid, n_control, "control", 1)}
    dump_json({"seed": args.seed, "n_states": len(pool), "requested": {"validity": n_valid, "other": n_other,
               "control": n_control}, "got": got, "states": pool}, args.out)
    print(f"wrote {len(pool)} states to {args.out}: {got}")
    for p in pool:
        print(f"  {p['stratum']:8s} {p['state_id']:24s} {p['template_id']} {p['template_group']:5s} "
              f"change {p['change_group']}  recorded: {p['recorded_action'][:70]}")


if __name__ == "__main__":
    main()
