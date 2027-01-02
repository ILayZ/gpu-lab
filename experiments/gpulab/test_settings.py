import unittest
from settings import Choice, Setting, read

TABLE = {"max_price": Setting(.40, .05, .50, 2), "min_ram_gb": Setting(30, 30, 256)}


class Settings(unittest.TestCase):
    def test_defaults_and_choices(self):
        self.assertEqual(read(TABLE, ""), {"max_price": .40, "min_ram_gb": 30})
        self.assertEqual(read(TABLE, " min_ram_gb=64  max_price=0.50 "), {"max_price": .50, "min_ram_gb": 64})
        self.assertEqual(read(TABLE, "max_price=0.05")["max_price"], .05)

    def test_refused(self):
        for text in ("max_price=0.51", "max_price=0.04", "min_ram_gb=29", "min_ram_gb=257", "max_price=0.4", "max_price=.40", "max_price=1e-1",
                     "max_price=nan", "max_price=-0.40", "max_price=", "max_price", "min_ram_gb=30.5", "min_ram_gb=\u0663\u0660", "price=0.40",
                     "max_price=0.40 max_price=0.41", "max_price = 0.40", "min_ram_gb=30;x"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read(TABLE, text)

    def test_choice_of_a_name(self):
        table = TABLE | {"task_set": Choice("rules", ("rules", "gamepilot"))}
        self.assertEqual(read(table, "")["task_set"], "rules")
        self.assertEqual(read(table, "task_set=gamepilot min_ram_gb=64"), {"max_price": .40, "min_ram_gb": 64, "task_set": "gamepilot"})
        for text in ("task_set=", "task_set=Rules", "task_set=../tasks", "task_set=rules,gamepilot", "task_set=rules task_set=gamepilot"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read(table, text)


if __name__ == "__main__":
    unittest.main()
