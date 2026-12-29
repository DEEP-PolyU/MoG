import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from config import ConfigManager
from main import main


class ConfigTests(unittest.TestCase):
    def test_cli_overrides_are_used_for_all_artifact_paths(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            overrides = {
                "triggers": {"constructor_trigger": False, "retrieve_trigger": False},
                "mixture_of_graph": {"hub_percentile": 95},
                "output": {"base_dir": temp, "project_dir": "test"},
            }
            main(["--override", json.dumps(overrides)])
            self.assertTrue((base / "test/graphs_mog/MoGBuild/hub_95").is_dir())
            self.assertTrue((base / "test/results/MoGBuild/hub_95").is_dir())
            self.assertFalse((base / "test/graphs_mog/MoGBuild/hub_80").exists())

    def test_repeated_overrides_keep_nested_settings(self):
        config = ConfigManager(construction_mode="MoGBuild", overrides={
            "construction": {"memory_optimization": {"subGraph_detection": {"n_clusters": 4}}},
            "output": {"base_dir": "trial", "project_dir": "sample", "cache_dir": "explicit-cache"},
        })
        config.override_config({"mixture_of_graph": {"hub_percentile": 85}})
        config.override_config({"mixture_of_graph": {"hub_percentile": 90}})
        self.assertEqual(config.output.cache_dir, "explicit-cache")
        self.assertEqual(config.output.hub_path_name, "hub_90")
        self.assertEqual(config.construction.memory_optimization.subGraph_detection.n_clusters, 4)
        dataset = config.get_dataset_config("demo")
        self.assertEqual(dataset.graph_output, "trial/sample/graphs_mog/MoGBuild/hub_90/demo_Mixture-of-Graph.json")
        self.assertEqual(dataset.schema_path, "trial/sample/schemas/demo.json")

        with self.assertRaisesRegex(ValueError, "hub_percentile"):
            config.override_config({"mixture_of_graph": {"hub_percentile": 110}})
        self.assertEqual(config.get_dataset_config("demo"), dataset)

    def test_default_evidence_limit_is_twenty_per_type(self):
        config = ConfigManager()
        self.assertEqual(config.retrieval.final_context_top_k, 20)
        for value in (21, 0, True, 1.5):
            with self.assertRaisesRegex(ValueError, "final_context_top_k"):
                config.override_config({"retrieval": {"final_context_top_k": value}})

    def test_saved_config_can_be_overridden_again(self):
        with TemporaryDirectory() as temp:
            config = ConfigManager(construction_mode="MoGBuild")
            config.override_config({"mixture_of_graph": {"hub_percentile": 85}})
            path = Path(temp) / "config.yaml"
            config.save_config(path)
            restored = ConfigManager(path, "MoGBuild", overrides={"mixture_of_graph": {"hub_percentile": 92}})
            self.assertEqual(restored.output.hub_path_name, "hub_92")

    def test_final_tail_refinement_accepts_only_booleans(self):
        config = ConfigManager()
        self.assertTrue(config.retrieval.final_refine_tail)
        config.override_config({"retrieval": {"final_refine_tail": False}})
        self.assertFalse(config.retrieval.final_refine_tail)
        with self.assertRaisesRegex(ValueError, "final_refine_tail"):
            config.override_config({"retrieval": {"final_refine_tail": "false"}})

    def test_flash_final_reasoning_is_opt_in_and_boolean(self):
        config = ConfigManager()
        self.assertFalse(config.retrieval.flash_final_reasoning)
        config.override_config({"retrieval": {"flash_final_reasoning": True}})
        self.assertTrue(config.retrieval.flash_final_reasoning)
        with self.assertRaisesRegex(ValueError, "flash_final_reasoning"):
            config.override_config({"retrieval": {"flash_final_reasoning": "true"}})

    def test_final_original_question_slots_can_be_overridden(self):
        config = ConfigManager(overrides={"retrieval": {"final_original_question_slots": 6, "final_step_rerank": False}})
        self.assertEqual(config.retrieval.final_original_question_slots, 6)
        self.assertFalse(config.retrieval.final_step_rerank)
        with self.assertRaisesRegex(ValueError, "final_original_question_slots"):
            config.override_config({"retrieval": {"final_original_question_slots": -1}})
        with self.assertRaisesRegex(ValueError, "final_step_rerank"):
            config.override_config({"retrieval": {"final_step_rerank": "false"}})


if __name__ == "__main__":
    unittest.main()
