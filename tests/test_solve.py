import csv
import tempfile
import unittest
from pathlib import Path
from solve import exact_f1, select_price, write_predictions


class Tests(unittest.TestCase):
    def test_rule(self):
        n, price = "NONE", "12,5к"
        self.assertEqual(select_price(None, (), .7), n)
        self.assertEqual(select_price((price, .8), (), .7), price)
        self.assertEqual(select_price((price, .6), ((price, .7), (price, .55)), .7), price)
        self.assertEqual(select_price((price, .6), ((price, .7), ("12500", .8)), .7), n)
        self.assertEqual(select_price((price, .2), ((price, .7), (price, .8)), .7), n)

    def test_metric(self):
        rows = [{"chat_id": str(i), "vertical": "Goods", "target": t}
                for i, t in enumerate(["13 тысяч", "8.5к", "NONE", "шесть сотен", "NONE"])]
        preds = dict(zip("01234", ["13 тысяч", "8к", "1 лям", "NONE", "NONE"]))
        self.assertAlmostEqual(exact_f1(rows, preds)["macro_f1"], 1 / 3)

    def test_csv(self):
        rows = [{"chat_id": "007", "messages": [{"side": False, "text": "За 12,5к?"}]}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            write_predictions(path, rows, {"007": "12,5к"})
            self.assertIn('"12,5к"', path.read_text(encoding="utf-8"))
            with path.open(encoding="utf-8", newline="") as f:
                self.assertEqual(list(csv.reader(f)), [["chat_id", "target_price"], ["007", "12,5к"]])
            with self.assertRaises(ValueError):
                write_predictions(path, rows, {"007": "12500"})
