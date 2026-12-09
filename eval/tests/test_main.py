import unittest
from unittest.mock import patch

from eval.main import QWEN, MODELS, benchmark, main


class BenchmarkTest(unittest.TestCase):
    def test_paper_runs(self):
        supported = {"charades": MODELS, "anet": (*QWEN, "internvl3"), "qvh": (*QWEN, "internvl3")}
        for dataset, models in supported.items():
            for model in MODELS:
                for mode in ("direct", "reze"):
                    with self.subTest(dataset=dataset, model=model, mode=mode):
                        if model not in models or (model, mode) == ("llava15", "direct"):
                            with self.assertRaises(ValueError):
                                benchmark(dataset, model, mode)
                        else:
                            runner, settings = benchmark(dataset, model, mode)
                            self.assertTrue(runner)
                            self.assertIsInstance(settings, list)

    def test_qwen2_activitynet_direct_frame_rate(self):
        runner, settings = benchmark("anet", "qwen2vl", "direct")
        self.assertEqual(runner, "qwen2_direct")
        self.assertEqual(settings[settings.index("--fps") + 1], "2")

    def test_extra_options_reach_the_runner(self):
        with patch("eval.main.import_module") as module:
            main(["--dataset", "charades", "--model", "internvl3", "--mode", "reze", "--max_samples", "10"])
            module.assert_called_once_with("eval.model.internvl")
            args = module.return_value.main.call_args.args[0]
            self.assertEqual(args[-2:], ["--max_samples", "10"])
