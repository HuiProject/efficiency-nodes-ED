import hashlib
import json
import os
import tempfile
import unittest

import ed_civitai_metadata as civ


class TestCivitaiExtraction(unittest.TestCase):
    def test_extract_from_context_big_graph(self):
        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {
                "unet_name": "moss_base_turbo_v1.1_int8_convrot.safetensors",
                "weight_dtype": "default",
            }},
            "2": {"class_type": "PrimitiveInt", "inputs": {"value": 4}},
            "3": {"class_type": "PrimitiveFloat", "inputs": {"value": 1.5}},
            "4": {"class_type": "Seed (rgthree)", "inputs": {"seed": 123456789}},
            "5": {"class_type": "Sampler Selector (Image Saver)", "inputs": {"sampler": "euler"}},
            "6": {"class_type": "Scheduler Selector (Image Saver)", "inputs": {"scheduler": "karras"}},
            "7": {"class_type": "Power Lora Loader 💬ED (LORA_STACK)", "inputs": {
                "lora_1": {"on": True, "lora": "Moss\\\\a.safetensors", "strength": 0.8},
            }},
            "8": {"class_type": "ImpactWildcardProcessor", "inputs": {
                "wildcard_text": "masterpiece, 1girl, detailed eyes", "seed": 1,
            }},
            "99": {"class_type": "TextGenerate", "inputs": {"prompt": "dynamic"}},
            "9": {"class_type": "ComfySwitchNode", "inputs": {
                "switch": False, "on_false": ["8", 0], "on_true": ["99", 0],
            }},
            "10": {"class_type": "CLIPTextEncode", "inputs": {"text": ["9", 0]}},
            "12": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["10", 0]}},
            "13": {"class_type": "Context Big 💬ED", "inputs": {
                "model": ["1", 0], "positive": ["10", 0], "negative": ["12", 0],
                "seed": ["4", 0], "steps": ["2", 0], "cfg": ["3", 0],
                "sampler": ["5", 0], "scheduler": ["6", 0],
            }},
            "14": {"class_type": "KSampler (Efficient) 💬ED", "inputs": {
                "context": ["13", 0], "seed": ["13", 8], "steps": ["13", 9],
                "cfg": ["13", 11], "sampler_name": ["13", 13],
                "scheduler": ["13", 14], "denoise": 1.0,
            }},
            "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0]}},
            "17": {"class_type": "LayerColor: Gamma", "inputs": {"image": ["15", 0]}},
            "18": {"class_type": "Save Image 🔔ED", "inputs": {"image_opt": ["17", 0]}},
        }
        info = civ.extract_generation_info(prompt, save_node_id="18",
                                           lora_rows=[("Moss\\\\a.safetensors", 0.6)])
        self.assertTrue(info["found_sampler"])
        self.assertEqual(info["steps"], 4)
        self.assertEqual(info["cfg"], 1.5)
        self.assertEqual(info["seed"], 123456789)
        self.assertEqual(info["sampler"], "euler")
        self.assertEqual(info["scheduler"], "karras")
        self.assertEqual(info["model_name"], "moss_base_turbo_v1.1_int8_convrot.safetensors")
        self.assertEqual(info["positive"], "masterpiece, 1girl, detailed eyes")
        self.assertEqual(info["negative"], "")
        self.assertEqual(info["lora_rows"], [("Moss\\\\a.safetensors", 0.6)])

    def test_extract_direct_ksampler_fields(self):
        prompt = {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat on a sofa"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "lowres, bad hands"}},
            "3": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "model.safetensors"}},
            "4": {"class_type": "KSampler", "inputs": {
                "seed": 42, "steps": 20, "cfg": 7.0, "sampler_name": "dpmpp_2m",
                "scheduler": "karras", "denoise": 0.75,
                "positive": ["1", 0], "negative": ["2", 0], "model": ["3", 0],
            }},
        }
        info = civ.extract_generation_info(prompt)
        self.assertTrue(info["found_sampler"])
        self.assertEqual((info["steps"], info["cfg"], info["seed"]), (20, 7.0, 42))
        self.assertEqual(info["sampler"], "dpmpp_2m")
        self.assertEqual(info["scheduler"], "karras")
        self.assertAlmostEqual(info["denoise"], 0.75)
        self.assertEqual(info["positive"], "a cat on a sofa")
        self.assertEqual(info["negative"], "lowres, bad hands")
        self.assertEqual(info["model_name"], "model.safetensors")

    def test_extract_overrides_win(self):
        info = civ.extract_generation_info(
            {"1": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 1, "cfg": 1}}},
            overrides={"positive": "override prompt", "negative": "override neg",
                       "model_name": "custom.safetensors", "steps": 12,
                       "cfg": 2.5, "seed": 77, "sampler": "euler", "scheduler": "normal"},
        )
        self.assertEqual(info["positive"], "override prompt")
        self.assertEqual(info["negative"], "override neg")
        self.assertEqual(info["model_name"], "custom.safetensors")
        self.assertEqual((info["steps"], info["cfg"], info["seed"]), (12, 2.5, 77))
        self.assertEqual(info["sampler"], "euler")

    def test_switch_and_concatenate_text_resolution(self):
        prompt = {
            "1": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "part A, "}},
            "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "part B"}},
            "3": {"class_type": "StringConcatenate", "inputs": {"string_a": ["1", 0], "string_b": ["2", 0]}},
            "4": {"class_type": "ComfySwitchNode", "inputs": {
                "switch": True, "on_true": ["3", 0], "on_false": "unused",
            }},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": ["4", 0]}},
            "6": {"class_type": "KSampler", "inputs": {
                "seed": 1, "steps": 1, "cfg": 1, "positive": ["5", 0],
            }},
        }
        info = civ.extract_generation_info(prompt)
        self.assertEqual(info["positive"], "part A, part B")

    def test_relevant_lora_rows_only_uses_loader_feeding_save(self):
        prompt = {
            "5": {"class_type": "Power Lora Loader 💬ED (LORA_STACK)", "inputs": {
                "lora_1": {"on": True, "lora": "Moss\\unused.safetensors", "strength": 0.2},
            }},
            "7": {"class_type": "Power Lora Loader 💬ED (LORA_STACK)", "inputs": {
                "lora_1": {"on": True, "lora": "Moss\\used_a.safetensors", "strength": 0.8},
                "lora_2": {"on": True, "lora": "Moss\\used_b.safetensors", "strength": 0.4},
            }},
            "13": {"class_type": "Context Big 💬ED", "inputs": {
                "lora_pipe": ["7", 1], "model": ["7", 2],
                "positive": ["1", 0], "seed": ["2", 0], "steps": ["3", 0],
                "cfg": ["4", 0], "sampler": ["6", 0], "scheduler": ["8", 0],
            }},
            "10": {"class_type": "KSampler (Efficient) 💬ED", "inputs": {"context": ["13", 0]}},
            "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0]}},
            "12": {"class_type": "Save Image 🔔ED", "inputs": {"image_opt": ["11", 0]}},
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "p"}},
            "2": {"class_type": "Seed (rgthree)", "inputs": {"seed": 99}},
            "3": {"class_type": "easy int", "inputs": {"value": 6}},
            "4": {"class_type": "PrimitiveFloat", "inputs": {"value": 1}},
            "6": {"class_type": "Sampler Selector (Image Saver)", "inputs": {"sampler": "euler"}},
            "8": {"class_type": "Scheduler Selector (Image Saver)", "inputs": {"scheduler": "simple"}},
        }
        rows = civ.relevant_lora_rows(prompt, sampler_id="10", save_node_id="12")
        self.assertEqual(rows, [("Moss\\used_a.safetensors", 0.8),
                                ("Moss\\used_b.safetensors", 0.4)])
        info = civ.extract_generation_info(prompt, save_node_id="12")
        self.assertEqual(len(info["lora_rows"]), 2)
        self.assertEqual(info["seed"], 99)

    def test_missing_prompt_is_safe(self):
        info = civ.extract_generation_info(None)
        self.assertFalse(info["found_sampler"])
        self.assertEqual(info["lora_rows"], [])
        self.assertEqual(info["positive"], "")
        self.assertEqual(civ.find_sampler_node(None), None)


class TestCivitaiHashingAndParameters(unittest.TestCase):
    def test_auto_v2_hash_and_cache(self):
        old_path = civ._HASH_CACHE_PATH
        old_cache = civ._HASH_CACHE
        try:
            with tempfile.TemporaryDirectory() as tmp:
                civ._HASH_CACHE_PATH = os.path.join(tmp, "cache.json")
                civ._HASH_CACHE = None
                file_path = os.path.join(tmp, "dummy.safetensors")
                payload = b"ed-civitai-test-payload" * 100
                with open(file_path, "wb") as handle:
                    handle.write(payload)
                expected = hashlib.sha256(payload).hexdigest()[:12].upper()
                self.assertEqual(civ.auto_v2_hash(file_path), expected)
                self.assertEqual(len(expected), 12)
                # Cached call (no rehash) returns same value.
                self.assertEqual(civ.auto_v2_hash(file_path), expected)
                self.assertTrue(os.path.exists(civ._HASH_CACHE_PATH))
                with open(civ._HASH_CACHE_PATH, "r", encoding="utf-8") as handle:
                    cache = json.load(handle)
                self.assertEqual(len(cache), 1)
                self.assertEqual(list(cache.values())[0]["hash"], expected)
                self.assertEqual(civ.auto_v2_hash(os.path.join(tmp, "missing.bin")), "")
        finally:
            civ._HASH_CACHE_PATH = old_path
            civ._HASH_CACHE = old_cache

    def test_build_parameters_civitai_format(self):
        old_model_hash = civ.model_hash_for_name
        old_lora_hashes = civ.lora_hashes_for_rows
        civ.model_hash_for_name = lambda name: "ABCDEF123456"
        civ.lora_hashes_for_rows = lambda rows: [
            ("style_a", "111122223333"), ("style_b", "444455556666"),
        ]
        try:
            generation = {
                "positive": "masterpiece, 1girl",
                "negative": "bad hands",
                "steps": 20,
                "cfg": 7.0,
                "sampler": "dpmpp_2m",
                "scheduler": "karras",
                "seed": 424242,
                "denoise": 0.5,
                "model_name": "models\\\\my_model.safetensors",
                "lora_rows": [("Moss\\\\style_a.safetensors", 0.8), ("Moss\\\\style_b.safetensors", 0.4)],
            }
            text = civ.build_civitai_parameters(generation, 1024, 768)
            lines = text.split("\n")
            self.assertEqual(lines[0], "masterpiece, 1girl")
            self.assertEqual(lines[1], "Negative prompt: bad hands")
            settings = lines[2]
            self.assertIn("Steps: 20", settings)
            self.assertIn("Sampler: DPM++ 2M Karras", settings)
            self.assertIn("Schedule type: karras", settings)
            self.assertIn("CFG scale: 7", settings)
            self.assertIn("Seed: 424242", settings)
            self.assertIn("Size: 1024x768", settings)
            self.assertIn("Denoising strength: 0.5", settings)
            self.assertIn("Model hash: ABCDEF123456", settings)
            self.assertIn("Model: my_model", settings)
            self.assertIn('Lora hashes: "style_a: 111122223333, style_b: 444455556666"', settings)
            self.assertIn("Version: ComfyUI", settings)
            self.assertTrue(settings.rstrip().endswith(
                'Hashes: {"model":"ABCDEF123456",'
                '"LORA:style_a":"111122223333","LORA:style_b":"444455556666"}'
            ))
            # Regexes Civitai's A1111 parser uses must match.
            import re
            self.assertIsNotNone(re.search(r", Hashes:\s*(\{[^}]+\})", settings))
            self.assertIsNotNone(re.search(r', Lora hashes:\s*"([^"]+)"', settings))
            self.assertIsNotNone(re.search(r"Model hash: ([a-zA-Z0-9]+)", settings))
        finally:
            civ.model_hash_for_name = old_model_hash
            civ.lora_hashes_for_rows = old_lora_hashes

    def test_build_parameters_defaults_and_fallback_seed(self):
        old_model_hash = civ.model_hash_for_name
        old_lora_hashes = civ.lora_hashes_for_rows
        civ.model_hash_for_name = lambda name: ""
        civ.lora_hashes_for_rows = lambda rows: []
        try:
            text = civ.build_civitai_parameters({}, 512, 512, fallback_seed=999)
            self.assertTrue(text.startswith("\nNegative prompt: \n"))
            self.assertIn("Steps: 0", text)
            self.assertIn("Sampler: Euler", text)
            self.assertIn("CFG scale: 1", text)
            self.assertIn("Seed: 999", text)
            self.assertIn("Size: 512x512", text)
            self.assertIn("Model: Unknown", text)
            self.assertNotIn("Lora hashes:", text)
            self.assertNotIn("Hashes:", text)
            self.assertNotIn("Model hash:", text)
        finally:
            civ.model_hash_for_name = old_model_hash
            civ.lora_hashes_for_rows = old_lora_hashes

    def test_sampler_display_names(self):
        self.assertEqual(civ.civitai_sampler_display("euler", "normal"), "Euler")
        self.assertEqual(civ.civitai_sampler_display("euler", "karras"), "Euler Karras")
        self.assertEqual(civ.civitai_sampler_display("euler_ancestral", "exponential"),
                         "Euler a Exponential")
        self.assertEqual(civ.civitai_sampler_display("er_sde", "simple"), "er sde")
        self.assertEqual(civ.civitai_sampler_display("", ""), "Euler")


if __name__ == "__main__":
    unittest.main()
