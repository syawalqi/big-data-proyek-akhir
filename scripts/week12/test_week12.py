import csv
import tempfile
import unittest
from pathlib import Path

import run_experiments as rx


class Week12PipelineTests(unittest.TestCase):
    def test_quoted_csv_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.csv"
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["name", "label", "key", "value", "osm_type", "osm_id", "lat", "lon"])
                w.writerow(['Warung "A, B"\nJaya', "amenity=restaurant", "amenity", "restaurant", "node", 10, -7.7, 110.3])
            rows = rx.load_csv(p)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["name"], 'Warung "A, B"\nJaya')
            with p.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["Dup", "amenity=restaurant", "amenity", "restaurant", "node", 10, -7.7, 110.3])
            with self.assertRaises(ValueError):
                rx.load_csv(p)

    def test_sqrt_class_weights_properties(self):
        labels = ["big"] * 100 + ["small"] * 4
        w = rx.sqrt_class_weights(labels)
        mean_w = (w["big"] * 100 + w["small"] * 4) / 104
        self.assertAlmostEqual(mean_w, 1.0, places=6)
        # Ratio should be sqrt(100/4) = 5.0, not full 25.0
        self.assertAlmostEqual(w["small"] / w["big"], 5.0, places=6)

    def test_train_only_feature_union_boundary(self):
        vec = rx.build_vectorizer("word50k_char50k")
        vec.fit(
            [
                "masjid agung",
                "masjid besar",
                "masjid jaya",
                "klinik sehat",
                "klinik jaya",
                "klinik baru",
                "apotek jaya",
                "apotek sehat",
                "apotek baru",
            ]
        )
        vec.transform(["unseenxyzplace"])
        word_vocab = vec.transformer_list[0][1].vocabulary_
        char_vocab = vec.transformer_list[1][1].vocabulary_
        self.assertNotIn("unseenxyzplace", word_vocab)
        self.assertNotIn("xyz", char_vocab)

    def test_abstention_curve(self):
        y_true = ["a", "a", "b", "b"]
        y_pred = ["a", "b", "b", "a"]
        confs = [0.9, 0.2, 0.8, 0.3]
        curve = rx.compute_abstention_curve(y_true, y_pred, confs, thresholds=[0.1, 0.5, 0.95])
        self.assertEqual(curve[0]["answered"], 4)
        self.assertAlmostEqual(curve[0]["accuracy_on_answered"], 0.5)
        self.assertEqual(curve[1]["answered"], 2)
        self.assertAlmostEqual(curve[1]["accuracy_on_answered"], 1.0)
        self.assertEqual(curve[2]["answered"], 0)
        self.assertIsNone(curve[2]["accuracy_on_answered"])


if __name__ == "__main__":
    unittest.main()
