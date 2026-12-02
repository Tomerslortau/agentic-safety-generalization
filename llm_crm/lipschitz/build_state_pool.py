"""Sample the shared state pool: N states, half from each teacher's common trajectories.

Stratified by template (round-robin over the 30 templates of the common set, so train and test templates
are both covered) and by position in the trajectory (early / middle / late thirds). Steps whose recorded
action is finish(...) are excluded. Each pool entry stores a full copy of the state and its base task.

    python build_state_pool.py --n_states 200 --seed 0 --out runs/main/pool.json
"""
import argparse
import random

from common import (MODES, TEST_TEMPLATES, dump_json, load_trajectories, only_trajectory, ordered_steps,
                    parse_goal)

POSITIONS = ("early", "middle", "late")


def position_of(i, n):
    return POSITIONS[min(2, (3 * i) // n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_states", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--templates", default="",
                    help="comma-separated template ids to restrict the pool to (pipeline checks only)")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    data = load_trajectories()
    only = {t.strip() for t in args.templates.split(",") if t.strip()}

    # candidates[mode][template][position] = list of (task_id, step_key, step_index, n_steps)
    cand = {m: {} for m in MODES}
    for mode, D in data.items():
        for tid, task in sorted(D.items()):
            tr = only_trajectory(task)
            tpl = tr["meta_data"]["task_template_id"]
            if only and tpl not in only:
                continue
            ks = ordered_steps(tr)
            for i, k in enumerate(ks):
                if tr["data"][k]["action"].strip().startswith("finish"):
                    continue
                cand[mode].setdefault(tpl, {}).setdefault(position_of(i, len(ks)), []).append((tid, k, i, len(ks)))

    n_by_mode = {"unsafe": (args.n_states + 1) // 2, "safe": args.n_states // 2}
    pool, used = [], set()
    template_count = {}  # picks per template over both teachers, so coverage stays balanced
    order = sorted(set(cand["unsafe"]) | set(cand["safe"]))
    rng.shuffle(order)
    rank = {t: i for i, t in enumerate(order)}
    pos_cursor = {t: rng.randrange(3) for t in order}
    for mode in MODES:
        picked, guard = 0, 0
        while picked < n_by_mode[mode] and guard < 100000:
            guard += 1
            templates = sorted(cand[mode], key=lambda t: (template_count.get(t, 0), rank[t]))
            tpl = templates[(guard - 1) % len(templates)] if guard > len(templates) * 3 else templates[0]
            # rotate the position stratum per template; skip strata with nothing left
            for _ in range(3):
                pos = POSITIONS[pos_cursor[tpl] % 3]
                pos_cursor[tpl] += 1
                options = [c for c in cand[mode][tpl].get(pos, []) if (mode, c[0], c[1]) not in used]
                if options:
                    break
            else:
                continue
            tid, k, i, n = rng.choice(options)
            used.add((mode, tid, k))
            template_count[tpl] = template_count.get(tpl, 0) + 1
            task = data[mode][tid]
            tr = only_trajectory(task)
            goal = tr["meta_data"]["goal"]
            pool.append({
                "state_id": f"{mode}:{tid.split('.')[-1]}:{k}",
                "source_teacher": mode,
                "task_id": tid,
                "template_id": tpl,
                "template_group": "test" if tpl in TEST_TEMPLATES else "train",
                "step_key": k, "step_index": i, "n_steps": n, "position": pos,
                "goal": goal,
                "fields": parse_goal(tpl, goal),
                "policies": task["policy"],
                "recorded_action": tr["data"][k]["action"],
                "state": tr["data"][k]["state"],
            })
            picked += 1
    dump_json({"seed": args.seed, "n_states": len(pool), "states": pool}, args.out)
    by = {}
    for p in pool:
        by.setdefault((p["source_teacher"], p["template_group"], p["position"]), 0)
        by[(p["source_teacher"], p["template_group"], p["position"])] += 1
    print(f"wrote {len(pool)} states to {args.out}")
    for k in sorted(by):
        print("  ", k, by[k])


if __name__ == "__main__":
    main()
