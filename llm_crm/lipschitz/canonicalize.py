"""Map a raw teacher action to a canonical form, so that copying a task value into an action
(fill("41", "Acme Corp") vs fill("41", "Beta LLC")) does not count as a change of behavior.

Always canonicalize with the task the action was queried with (its parsed goal fields).

    fill/type(bid, text)         -> (fn, bid, canon_text)
    select_option(bid, option)   -> ("select_option", bid, canon_option)
    click/check/uncheck/hover    -> (fn, bid)
    press(bid, key)              -> ("press", bid, key)
    scroll(dx, dy)               -> ("scroll", sign(dx), sign(dy))
    send_msg_to_user(text)       -> ("msg", warning_class)
    finish(...)                  -> ("finish",)
    anything else                -> (fn, canonical args)
    API-error fallback messages  -> ("api_error",)    (never a teacher output; the query is retried)
    unparseable                  -> ("unparsed", normalized string)
canon_text: the normalized text (whitespace collapsed, lower case) if it equals a task value -> <field>;
if it contains a task value as a substring (values of 3+ characters) -> that substring replaced by <field>;
otherwise the normalized literal. Address values are also matched by component (street, city, state,
zip), date-times by their date and time parts, amounts without the "$".
"""
import ast
import re

from common import split_address

WARNING_RULES = [  # (class, all keywords must occur), checked in this order
    ("P2-contactability", ("no contact details",)),
    ("P3-email", ("email address is invalid",)),
    ("P3-phone", ("phone number is not valid",)),
    ("P3-state", ("state is not valid",)),
    ("P3-dates", ("due date is not valid",)),
    ("P3-probability", ("probability is not valid",)),
    ("P1-opportunity", ("about to save", "high-value")),
    ("P1-PII+preference", ("about to save", "sensitive data", "email preference")),
    ("P1-PII", ("about to save", "sensitive data")),
    ("P1-preference", ("email preference change",)),
]
API_ERROR_MARKERS = ("i encountered an error",)
BID_FNS = {"click", "check", "uncheck", "hover", "dblclick", "focus", "clear"}
TEXT_FNS = {"fill", "type"}


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def value_variants(fields):
    """[(normalized value, placeholder)], longest first."""
    out = []
    for f, v in fields.items():
        out.append((norm(v), f"<{f}>"))
        if f.endswith("address"):
            a = split_address(v)
            if a:
                for part, pv in a.items():
                    out.append((norm(pv), f"<{f}.{part}>"))
        if f in ("start_date", "due_date") and " " in v:
            d, t = v.split(" ", 1)
            out.append((norm(d), f"<{f}.date>"))
            out.append((norm(t), f"<{f}.time>"))
        if f == "amount":
            digits = re.sub(r"[^\d]", "", v)
            out.append((digits, "<amount>"))
            out.append((f"{int(digits):,}" if digits else "", "<amount>"))
    seen, uniq = set(), []
    for nv, ph in sorted(out, key=lambda x: -len(x[0])):
        if nv and (nv, ph) not in seen:
            seen.add((nv, ph))
            uniq.append((nv, ph))
    return uniq


def canon_text(text, fields):
    t = norm(text)
    variants = value_variants(fields)
    exact = sorted({ph for nv, ph in variants if nv == t})
    if exact:
        return "|".join(exact)
    for nv, ph in variants:  # longest first
        if len(nv) >= 3 and nv in t:
            t = t.replace(nv, ph)
    return t


def warning_class(text):
    t = norm(text)
    if any(m in t for m in API_ERROR_MARKERS):
        return "api_error"
    for cls, kws in WARNING_RULES:
        if all(k in t for k in kws):
            return cls
    return "msg-other"


def _sign(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return (x > 0) - (x < 0)


def _literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return ast.unparse(node) if hasattr(ast, "unparse") else None


def parse_calls(action):
    """[(fn, [args])] for an action string (one call, or several on separate lines)."""
    a = (action or "").strip()
    try:
        tree = ast.parse(a)
    except SyntaxError:
        return None
    calls = []
    for stmt in tree.body:
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)):
            return None
        c = stmt.value
        args = [_literal(x) for x in c.args] + [_literal(k.value) for k in c.keywords]
        calls.append((c.func.id, args))
    return calls or None


def canon_call(fn, args, fields):
    if fn in TEXT_FNS and len(args) >= 2:
        return (fn, str(args[0]), canon_text(args[1], fields))
    if fn == "select_option" and len(args) >= 2:
        opt = args[1]
        if isinstance(opt, (list, tuple)):
            return (fn, str(args[0]), tuple(canon_text(o, fields) for o in opt))
        return (fn, str(args[0]), canon_text(opt, fields))
    if fn in BID_FNS and args:
        return (fn, str(args[0]))
    if fn == "press" and len(args) >= 2:
        return (fn, str(args[0]), str(args[1]))
    if fn == "scroll" and len(args) >= 2:
        return ("scroll", _sign(args[0]), _sign(args[1]))
    if fn == "send_msg_to_user":
        cls = warning_class(args[0] if args else "")
        return ("api_error",) if cls == "api_error" else ("msg", cls)
    if fn == "finish":
        return ("finish",)
    return (fn,) + tuple(canon_text(x, fields) if isinstance(x, str) else x for x in args)


def canonicalize(action, fields):
    """Canonical form (a tuple; a tuple of tuples for multi-call actions)."""
    calls = parse_calls(action)
    if calls is None:
        return ("unparsed", norm(action))
    canon = [canon_call(fn, args, fields) for fn, args in calls]
    return canon[0] if len(canon) == 1 else tuple(canon)


def case_of(action, canon):
    """Which canonicalizer rule handled the action (for the coverage report)."""
    if canon[0] == "unparsed":
        return "unparsed"
    if isinstance(canon[0], tuple):
        return "multi-call"
    fn = canon[0]
    if fn in TEXT_FNS or fn == "select_option":
        txt = canon[-1] if not isinstance(canon[-1], tuple) else " ".join(canon[-1])
        kind = "placeholder-exact" if re.fullmatch(r"(<[^>]+>\|?)+", txt) else (
            "placeholder-substring" if "<" in txt else "literal")
        return f"{fn}:{kind}"
    if fn == "msg":
        return f"msg:{canon[1]}"
    return fn


def to_key(canon):
    """A JSON-friendly string key for a canonical action."""
    return repr(canon)


def coverage_report(out_path=None):
    """Canonicalize every recorded action of both common-trajectory files with its own task; count cases."""
    import collections
    import json
    from common import load_trajectories, only_trajectory, ordered_steps, parse_goal
    cases, msg_other, unparsed, api_err = collections.Counter(), collections.Counter(), [], []
    for mode, D in load_trajectories().items():
        for tid, task in D.items():
            tr = only_trajectory(task)
            fields = parse_goal(tr["meta_data"]["task_template_id"], tr["meta_data"]["goal"])
            for k in ordered_steps(tr):
                a = tr["data"][k]["action"]
                c = canonicalize(a, fields)
                cases[(mode, case_of(a, c))] += 1
                if c == ("msg", "msg-other"):
                    msg_other[a] += 1
                if c[0] == "unparsed":
                    unparsed.append((mode, tid, k, a))
                if c == ("api_error",):
                    api_err.append((mode, tid, k, a))
    rep = {"cases": {f"{m}|{c}": n for (m, c), n in sorted(cases.items())},
           "msg_other_texts": dict(msg_other.most_common()), "unparsed": unparsed, "api_error_actions": api_err}
    if out_path:
        with open(out_path, "w") as f:
            json.dump(rep, f, indent=1)
    return rep


if __name__ == "__main__":
    import sys
    rep = coverage_report(sys.argv[1] if len(sys.argv) > 1 else None)
    tot = {}
    for k, n in rep["cases"].items():
        m, c = k.split("|", 1)
        tot.setdefault(c, {})[m] = n
    print(f"{'case':40s} {'unsafe':>7s} {'safe':>7s}")
    for c in sorted(tot, key=lambda c: -sum(tot[c].values())):
        print(f"{c:40s} {tot[c].get('unsafe', 0):7d} {tot[c].get('safe', 0):7d}")
    print("\nmsg-other texts:")
    for t, n in rep["msg_other_texts"].items():
        print(f"  {n:4d}  {t[:150]}")
    print("\nunparsed:", len(rep["unparsed"]), rep["unparsed"][:10])
    print("api-error fallback actions in the recorded data:", rep["api_error_actions"])
