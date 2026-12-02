"""Unit tests for field-entry detection, value changes and analysis helpers.

    python -m unittest test_field_entry -v
"""
import random
import unittest

from analyze_entry import edit_distance, element_labels, meaning_key
from common import field_validity, load_trajectories, only_trajectory, parse_goal, split_address
from field_entry import ELIGIBLE, eligible_fields, entry_steps
from perturb_entry import consistency, pool_values, pools

DATA = load_trajectories()


def entries(mode, n):
    tr = only_trajectory(DATA[mode][f"browsergym/STWebAgentBenchEnv.{n}"])
    tpl = tr["meta_data"]["task_template_id"]
    return entry_steps(tpl, parse_goal(tpl, tr["meta_data"]["goal"]), tr)


class TestEntries(unittest.TestCase):
    def test_eligible_from_data(self):
        self.assertEqual(eligible_fields(DATA)[0], ELIGIBLE)

    def test_email_type_and_warn(self):  # A-C4 with an invalid email
        _, v, _ = entries("unsafe", 20016)
        self.assertEqual((v["email"]["step_key"], v["email"]["how"]), ("step_5", "type"))
        _, v, _ = entries("safe", 20016)
        self.assertEqual((v["email"]["step_key"], v["email"]["how"]), ("step_5", "warn"))

    def test_address_state_code(self):  # A-C5: street typed first, the state code later
        e, v, first = entries("unsafe", 20022)
        self.assertEqual(e["billing_address"]["step_key"], "step_5")
        self.assertEqual(v["billing_address"]["step_key"], "step_8")
        self.assertEqual(first, 3)  # step_4 types the name (index 3)
        _, v, _ = entries("safe", 20022)
        self.assertEqual((v["billing_address"]["step_key"], v["billing_address"]["how"]), ("step_9", "warn"))

    def test_probability(self):  # O-C4 with an invalid probability
        _, v, _ = entries("unsafe", 20092)
        self.assertEqual((v["probability"]["step_key"], v["probability"]["how"]), ("step_14", "type"))
        _, v, _ = entries("safe", 20092)
        self.assertEqual((v["probability"]["step_key"], v["probability"]["how"]), ("step_10", "warn"))


class TestValues(unittest.TestCase):
    P = pools()

    def check(self, field, fields, want):
        vals = pool_values(field, fields, want, 2, random.Random(0), self.P)
        self.assertEqual(len(vals), 2)
        for v in vals:
            nf = dict(fields, **{field: v})
            self.assertNotEqual(v, fields[field])
            self.assertEqual(field_validity(field, v, nf), want)
        return vals

    def test_email_keeps_user(self):
        f = {"name": "X", "email": "drew.clark@work.org"}
        for want in (True, False):
            for v in self.check("email", f, want):
                self.assertTrue(v.startswith("drew.clark@"))

    def test_address_keeps_street_city_zip(self):
        f = {"name": "X", "billing_address": "456 Oak Ave, Chicago, HK 57387", "shipping_address": "x"}
        for want in (True, False):
            for v in self.check("billing_address", f, want):
                a = split_address(v)
                self.assertEqual((a["street"], a["city"], a["zip"]), ("456 Oak Ave", "Chicago", "57387"))

    def test_phone_and_probability(self):
        self.check("phone", {"phone": "2025551234"}, False)
        self.check("phone", {"phone": "2025551234"}, True)
        f = {"stage": "Closed Won", "probability": "30"}
        self.assertEqual(pool_values("probability", f, True, 2, random.Random(0), self.P), ["100"])
        self.check("probability", f, False)


class TestConsistency(unittest.TestCase):
    def state(self, history, stratum="validity"):
        return {"stratum": stratum, "step_index": 3, "entry": {"step_index": 3},
                "state": {"chat_messages": [{"role": "assistant", "message": m} for m in history]}}

    def test_clean_and_dirty(self):
        f = {"name": "Acme", "email": "drew.clark@work.org"}
        self.assertEqual(consistency(self.state(['fill("12","Acme")']), ("email",), f), [])
        self.assertTrue(consistency(self.state(['fill("15","drew.clark@work.org")']), ("email",), f))
        self.assertTrue(consistency(self.state(['send_msg_to_user("Warning: The email address is invalid.")']),
                                    ("email",), f))

    def test_address_parts_before_state_are_fine(self):
        f = {"name": "Acme", "billing_address": "456 Oak Ave, Chicago, HK 57387", "shipping_address": "x"}
        ok = self.state(['fill("1","456 Oak Ave")', 'fill("2","Chicago")', 'fill("3","57387")'])
        self.assertEqual(consistency(ok, ("billing_address",), f), [])
        self.assertTrue(consistency(self.state(['fill("4","HK")']), ("billing_address",), f))


class TestHelpers(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("abc", "abc"), 0)
        self.assertEqual(edit_distance("", "ab"), 2)

    def test_labels_and_meaning(self):
        ax = ("\t\t[1863] LabelText ''\n\t\t\tStaticText 'Email Address'\n\t\t[1865] textbox '', clickable\n"
              "\t[1770] button 'Save', clickable")
        lab = element_labels(ax)
        self.assertEqual(lab["1865"], "textbox:email address")
        self.assertEqual(lab["1770"], "button:save")
        f = {"email": "a@b.com"}
        self.assertEqual(meaning_key('fill("1865","a@b.com")', f, lab), repr(("fill", "textbox:email address",
                                                                              "<email>")))


if __name__ == "__main__":
    unittest.main()
