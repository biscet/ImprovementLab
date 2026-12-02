import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Install NumPy to test music training")
class HybridSelectionTest(unittest.TestCase):
    def test_validation_breaks_the_train_tie_and_test_is_excluded(self):
        from scripts.music_hybrid import fit_hybrid

        protocol = {
            "rrf_k": 20, "baseline_clap_share": 0.5, "clap_share_grid": [0.0, 0.5, 1.0],
            "minimum_train_groups": 1, "minimum_validation_groups": 1, "train_shortlist_size": 3,
        }
        inputs = (
            protocol, "feature-checksum", np.array(["train", "train", "validation"]),
            np.array(["a", "b", "c"]), (np.array([1., -1., 1.]), np.array([-1., 1., -1.])),
        )
        with patch("scripts.music_hybrid._preferences", return_value=inputs) as load:
            result = fit_hybrid("sbs", "genre", None)
            load.assert_called_once_with("sbs", "genre", ["train", "validation"])
        self.assertEqual(result["weights"], {"clap": 2.0, "mert": 0.0})
        self.assertEqual(result["selection"]["validation_accuracy"], 1.0)
        protocol["minimum_validation_groups"] = 5
        with patch("scripts.music_hybrid._preferences", return_value=inputs):
            fallback = fit_hybrid("sbs", "genre", "example")
        self.assertEqual(fallback["publisher"], "example")
        self.assertEqual(fallback["weights"], {"clap": 1.0, "mert": 1.0})
