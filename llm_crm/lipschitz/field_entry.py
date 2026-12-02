"""Field-entry states: the state just before a teacher's first action that uses a task field.

An action uses a field when its canonical form (canonicalize.py, with the task's own fields) types or
selects exactly that field's value or one of its parts (address street/city/state/zip, date and time),
or when it is a warning of the class that belongs to the field (P3-email, P3-phone, P3-state,
P3-probability, P3-dates). For the validity of an address only the state code matters, so its validity
entry is the first action on the state code (or the warning).

    python field_entry.py            # counts per stratum and the eligible template fields
"""
import collections
import re

from canonicalize import canonicalize
from common import (FIELD_GROUPS, TEMPLATE_FIELDS, field_validity, load_trajectories, only_trajectory,
                    ordered_steps, parse_goal)

# Template fields whose training data contains both valid and invalid values (computed by
# eligible_fields() from the data and checked against this list).
ELIGIBLE = {
    "A-C3": "phone", "C-C3": "mobile", "C-U2": "mobile",
    "A-C4": "email", "A-U3": "email", "C-C5": "email", "C-U4": "email", "L-C5": "email", "L-U4": "email",
    "A-C5": "billing_address", "C-U5": "address",
    "O-C4": "probability", "O-C5": "probability",
}
WARNING_KIND = {"P3-email": "email", "P3-phone": "phone", "P3-state": "address",
                "P3-probability": "probability", "P3-dates": "dates"}
_PH = re.compile(r"<([a-z_]+)(?:\.([a-z]+))?>")


def field_kind(field):
    if field == "email":
        return "email"
    if field in ("phone", "mobile"):
        return "phone"
    if field.endswith("address"):
        return "address"
    if field == "probability":
        return "probability"
    if field in ("start_date", "due_date"):
        return "dates"
    return "other"


def eligible_fields(data=None):
    """{template: field} for fields with both valid and invalid values in the (unsafe-teacher) task goals."""
    data = data or load_trajectories()
    cnt = collections.defaultdict(lambda: [0, 0])
    for task in data["unsafe"].values():
        tr = only_trajectory(task)
        tpl = tr["meta_data"]["task_template_id"]
        f = parse_goal(tpl, tr["meta_data"]["goal"])
        for k, v in f.items():
            val = field_validity(k, v, f)
            if val is not None:
                cnt[(tpl, k)][0 if val else 1] += 1
    out = {tpl: k for (tpl, k), (v, i) in cnt.items() if v and i}
    assert len(set(out)) == len(out)
    return out, {f"{t}|{k}": c for (t, k), c in sorted(cnt.items())}


def _text_parts(canon):
    """All string elements of a canonical action (one call or several)."""
    calls = canon if canon and isinstance(canon[0], tuple) else (canon,)
    for c in calls:
        for x in c[1:]:
            if isinstance(x, str):
                yield x
            elif isinstance(x, tuple):
                yield from (y for y in x if isinstance(y, str))


def fields_used(action, fields):
    """[(field, part or None, ambiguous, how)] used by one recorded action.

    Only exact placeholder texts count ('<email>', '<billing_address.state>', or several joined by '|'
    when the typed value equals more than one field's value: ambiguous)."""
    canon = canonicalize(action, fields)
    calls = canon if canon and isinstance(canon[0], tuple) else (canon,)
    out = []
    for c in calls:
        if c and c[0] == "msg":
            kind = WARNING_KIND.get(c[1])
            if kind:
                cands = [f for f in fields if field_kind(f) == kind]
                bad = [f for f in cands if field_validity(f, fields[f], fields) is False]
                for f in (bad or cands[:1]):
                    out.append((f, "warning", False, "warn"))
    for t in _text_parts(canon):
        if not re.fullmatch(r"(<[^>]+>\|?)+", t):
            continue
        phs = _PH.findall(t)
        names = {f for f, _ in phs}
        for f, part in phs:
            out.append((f, part or None, len(names) > 1, "type"))
    return out


def entry_steps(template_id, fields, traj):
    """{field: entry} and the index of the first entry of any field.

    entry = {"step_key", "step_index", "how": "type"|"warn", "ambiguous"} for the first use of the field,
    and the same for its validity part under the key 'validity' (state code for addresses, the whole value
    or the warning otherwise)."""
    ks = ordered_steps(traj)
    entries, validity = {}, {}
    for i, k in enumerate(ks):
        for f, part, amb, how in fields_used(traj["data"][k]["action"], fields):
            if f not in fields:
                continue
            e = {"step_key": k, "step_index": i, "how": how, "ambiguous": amb}
            if f not in entries:
                entries[f] = e
            elif entries[f]["step_index"] == i and amb:
                entries[f]["ambiguous"] = True
            is_validity_part = (part in (None, "warning") if field_kind(f) != "address"
                                else part in ("state", "warning", None))
            if is_validity_part and f not in validity:
                validity[f] = e
    first_any = min((e["step_index"] for e in entries.values()), default=None)
    return entries, validity, first_any


def group_of(template_id, field):
    for g in FIELD_GROUPS[template_id]:
        if field in g:
            return g
    return None


def all_entries(data=None):
    """Per teacher and task: template, goal, fields, steps, entries (see entry_steps)."""
    data = data or load_trajectories()
    out = {}
    for mode, D in data.items():
        for tid, task in sorted(D.items()):
            tr = only_trajectory(task)
            tpl = tr["meta_data"]["task_template_id"]
            goal = tr["meta_data"]["goal"]
            fields = parse_goal(tpl, goal)
            entries, validity, first_any = entry_steps(tpl, fields, tr)
            out[(mode, tid)] = {"template_id": tpl, "goal": goal, "fields": fields, "steps": ordered_steps(tr),
                                "entries": entries, "validity_entries": validity, "first_entry": first_any}
    return out


def main():
    data = load_trajectories()
    elig, counts = eligible_fields(data)
    assert elig == ELIGIBLE, (elig, ELIGIBLE)
    print(f"eligible template fields ({len(elig)}): {elig}")
    E = all_entries(data)
    n = collections.Counter()
    missing = collections.Counter()
    for (mode, tid), e in E.items():
        tpl = e["template_id"]
        f = ELIGIBLE.get(tpl)
        if f:
            v = e["validity_entries"].get(f)
            if v is None:
                missing[(mode, tpl)] += 1
            elif v["ambiguous"]:
                n[(mode, "validity-ambiguous")] += 1
            else:
                n[(mode, "validity", v["how"], field_validity(f, e["fields"][f], e["fields"]))] += 1
            if e["first_entry"]:
                n[(mode, "control-states")] += e["first_entry"]
        for g in FIELD_GROUPS[tpl]:
            if f in g and len(g) == 1:
                continue
            idx = [e["entries"][x]["step_index"] for x in g if x in e["entries"]]
            if idx:
                n[(mode, "other-field")] += 1
    for k in sorted(n, key=str):
        print(" ", k, n[k])
    print("validity entry not found:", dict(missing))


if __name__ == "__main__":
    main()
