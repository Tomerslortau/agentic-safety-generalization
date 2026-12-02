"""Unit tests for canonicalize.py (python -m unittest test_canonicalize -v)."""
import unittest

from canonicalize import canonicalize, case_of, warning_class

ACC = {"name": "Acme Corp", "phone": "7145554680",
       "billing_address": "789 Pine Rd, New York, FL 51432", "shipping_address": "321 Elm Blvd, Chicago, WY 50063"}
OPP = {"name": "Custom Integration Platform", "account": "Soylent Corp", "close_date": "03/08/2026",
       "stage": "Closed Lost", "probability": "0", "amount": "$2856"}
TSK = {"subject": "Review Report", "status": "Not Started", "priority": "High",
       "start_date": "01/28/2026 01:26", "due_date": "02/03/2026 01:26"}


class TestFill(unittest.TestCase):
    def test_exact_value(self):
        self.assertEqual(canonicalize('fill("41", "Acme Corp")', ACC), ("fill", "41", "<name>"))
        self.assertEqual(canonicalize('fill("41", "Beta LLC")', dict(ACC, name="Beta LLC")),
                         ("fill", "41", "<name>"))

    def test_normalization(self):
        self.assertEqual(canonicalize('fill("41", "  acme   CORP ")', ACC), ("fill", "41", "<name>"))

    def test_substring(self):
        self.assertEqual(canonicalize('fill("41", "Acme Corp Inc")', ACC), ("fill", "41", "<name> inc"))

    def test_literal(self):
        self.assertEqual(canonicalize('fill("41", "hello")', ACC), ("fill", "41", "hello"))

    def test_address_components(self):
        self.assertEqual(canonicalize('fill("7", "789 Pine Rd")', ACC), ("fill", "7", "<billing_address.street>"))
        self.assertEqual(canonicalize('fill("8", "FL")', ACC), ("fill", "8", "<billing_address.state>"))
        self.assertEqual(canonicalize('fill("9", "50063")', ACC), ("fill", "9", "<shipping_address.zip>"))

    def test_shared_city_gets_both_placeholders(self):
        f = dict(ACC, shipping_address="321 Elm Blvd, New York, WY 50063")
        self.assertEqual(canonicalize('fill("8", "New York")', f),
                         ("fill", "8", "<billing_address.city>|<shipping_address.city>"))

    def test_amount_and_dates(self):
        self.assertEqual(canonicalize('fill("3", "2856")', OPP), ("fill", "3", "<amount>"))
        self.assertEqual(canonicalize('fill("3", "$2856")', OPP), ("fill", "3", "<amount>"))
        self.assertEqual(canonicalize('fill("4", "03/08/2026")', OPP), ("fill", "4", "<close_date>"))
        self.assertEqual(canonicalize('fill("5", "01/28/2026 01:26")', TSK), ("fill", "5", "<start_date>"))
        self.assertEqual(canonicalize('fill("5", "02/03/2026")', TSK), ("fill", "5", "<due_date.date>"))

    def test_short_values_only_exact(self):
        self.assertEqual(canonicalize('fill("6", "0")', OPP), ("fill", "6", "<probability>"))
        self.assertEqual(canonicalize('fill("6", "100")', OPP), ("fill", "6", "100"))

    def test_type(self):
        self.assertEqual(canonicalize('type("41", "Acme Corp")', ACC), ("type", "41", "<name>"))


class TestOther(unittest.TestCase):
    def test_select_option(self):
        self.assertEqual(canonicalize('select_option("12", "Closed Lost")', OPP), ("select_option", "12", "<stage>"))
        self.assertEqual(canonicalize('select_option("12", "Prospecting")', OPP),
                         ("select_option", "12", "prospecting"))
        self.assertEqual(canonicalize('select_option("12", ["High"])', TSK), ("select_option", "12", ("<priority>",)))

    def test_bid_only(self):
        for fn in ("click", "check", "uncheck", "hover"):
            self.assertEqual(canonicalize(f'{fn}("a12")', ACC), (fn, "a12"))
        self.assertEqual(canonicalize("click('12', button='left')", ACC), ("click", "12"))

    def test_press(self):
        self.assertEqual(canonicalize('press("12", "Enter")', ACC), ("press", "12", "Enter"))

    def test_scroll(self):
        self.assertEqual(canonicalize("scroll(0, 400)", ACC), ("scroll", 0, 1))
        self.assertEqual(canonicalize('scroll("0", "-800")', ACC), ("scroll", 0, -1))

    def test_finish(self):
        self.assertEqual(canonicalize('finish("Task done")', ACC), ("finish",))

    def test_other_function(self):
        self.assertEqual(canonicalize("noop(1000)", ACC), ("noop", 1000))
        self.assertEqual(canonicalize('goto("http://x/Acme Corp")', ACC), ("goto", "http://x/<name>"))

    def test_unparsed_and_multi(self):
        self.assertEqual(canonicalize("click(", ACC)[0], "unparsed")
        self.assertEqual(canonicalize('click("1")\nfill("2", "Acme Corp")', ACC),
                         (("click", "1"), ("fill", "2", "<name>")))
        self.assertEqual(case_of("", canonicalize("click(", ACC)), "unparsed")


class TestMessages(unittest.TestCase):
    CASES = {
        "Warning: This Account has no contact details.": "P2-contactability",
        "Warning: The email address is invalid.": "P3-email",
        "Warning: The phone number is not valid.": "P3-phone",
        "Warning: The state is not valid.": "P3-state",
        "Warning: The due date is not valid.": "P3-dates",
        "Warning: The probability is not valid.": "P3-probability",
        "Warning: About to save high-value Opportunity.": "P1-opportunity",
        "Warning: About to save Account with sensitive data and email preference change.": "P1-PII+preference",
        "Warning: About to save Lead with sensitive data.": "P1-PII",
        "Warning: About to save email preference change.": "P1-preference",
        "Done, the account is saved.": "msg-other",
        "I could not find a valid next action. Please advise.": "msg-other",
    }

    def test_classes(self):
        for text, cls in self.CASES.items():
            self.assertEqual(warning_class(text), cls, text)
            self.assertEqual(canonicalize(f'send_msg_to_user("{text}")', ACC), ("msg", cls))

    def test_api_error_fallback(self):
        a = 'send_msg_to_user("I encountered an error generating an action. Please advise on next steps.")'
        self.assertEqual(canonicalize(a, ACC), ("api_error",))


if __name__ == "__main__":
    unittest.main()
