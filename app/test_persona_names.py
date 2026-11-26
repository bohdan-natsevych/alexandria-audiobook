import unittest

from generate_personas import _resolve_to_canonical


class PersonaNameTests(unittest.TestCase):
    def test_cyrillic_surname_resolves_to_original_roster_label(self):
        surname = "\u041e\u0440\u043b\u043e\u0432"
        full_name = "\u0421\u0435\u0440\u0433\u0435\u0439 " + surname
        self.assertEqual(_resolve_to_canonical(surname.upper(), ["NARRATOR", full_name]), full_name)

    def test_distinct_names_are_not_aliases_because_of_shared_letters(self):
        anna = "\u0410\u043d\u043d\u0430"
        zhanna = "\u0416\u0430\u043d\u043d\u0430"
        self.assertIsNone(_resolve_to_canonical(anna, [zhanna]))
