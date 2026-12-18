import unittest

from ed_lora_normalizer import (
    MAX_EXCLUDE_LORAS, build_normalizer_plan, format_normalizer_report,
    parse_exclude_rows, resolve_exclusions,
)


class TestEDLoraNormalizer(unittest.TestCase):
    def setUp(self):
        self.stack = [
            ("Moss\\accel_4step.safetensors", 1.0, 1.0),
            ("Moss\\style_a.safetensors", 0.6, 1.0),
            ("Moss\\style_b.safetensors", 0.4, 1.0),
        ]
        self.accel = "Moss\\accel_4step.safetensors"

    def test_parse_exclude_rows_respects_count_and_ignores_none(self):
        count, rows = parse_exclude_rows(3, {
            "exclude_lora_1": "Moss\\a.safetensors",
            "exclude_lora_2": "None",
            "exclude_lora_3": "",
            "exclude_lora_4": "Moss\\beyond_count.safetensors",
        })
        self.assertEqual(count, 3)
        self.assertEqual(rows, [(1, "Moss\\a.safetensors")])

    def test_parse_exclude_rows_respects_row_toggle(self):
        count, rows = parse_exclude_rows(2, {
            "exclude_lora_1": "Moss\\a.safetensors",
            "exclude_lora_1_toggle": False,
            "exclude_lora_2": "Moss\\b.safetensors",
            "exclude_lora_2_toggle": True,
        })
        self.assertEqual(count, 2)
        self.assertEqual(rows, [(2, "Moss\\b.safetensors")])

    def test_parse_exclude_rows_missing_toggle_defaults_enabled(self):
        _, rows = parse_exclude_rows(1, {"exclude_lora_1": "Moss\\a.safetensors"})
        self.assertEqual(rows, [(1, "Moss\\a.safetensors")])
        _, rows_off = parse_exclude_rows(1, {
            "exclude_lora_1": "Moss\\a.safetensors", "exclude_lora_1_toggle": 0,
        })
        self.assertEqual(rows_off, [])

    def test_parse_exclude_rows_clamps_to_max_and_survives_bad_input(self):
        self.assertEqual(parse_exclude_rows(999, {})[0], MAX_EXCLUDE_LORAS)
        self.assertEqual(parse_exclude_rows("x", {})[0], 0)
        self.assertEqual(parse_exclude_rows(-5, {})[0], 0)

    def test_resolve_exclusions_is_case_and_slash_insensitive_and_dedupes(self):
        keys, names, unknown = resolve_exclusions(
            ["moss/ACCEL_4STEP.safetensors", "Moss\\accel_4step.safetensors", "Moss\\missing.safetensors"],
            available_loras=[item[0] for item in self.stack],
            stack=self.stack,
        )
        self.assertEqual(len(keys), 1)
        self.assertEqual(names, ["Moss\\accel_4step.safetensors"])
        self.assertEqual(unknown, ["Moss\\missing.safetensors"])

    def test_normalize_scales_included_and_keeps_excluded_at_original_strength(self):
        keys, _, _ = resolve_exclusions([self.accel], stack=self.stack)
        plan = build_normalizer_plan(self.stack, "normalize", 2.0, keys)
        self.assertAlmostEqual(plan["original_total"], 1.0)  # 0.6 + 0.4 only
        self.assertAlmostEqual(plan["factor"], 2.0)
        by_name = {item["name"]: item for item in plan["items"]}
        self.assertAlmostEqual(by_name[self.accel]["applied"], 1.0)
        self.assertTrue(by_name[self.accel]["excluded"])
        self.assertAlmostEqual(by_name["Moss\\style_a.safetensors"]["applied"], 1.2)
        self.assertAlmostEqual(by_name["Moss\\style_b.safetensors"]["applied"], 0.8)
        # stack order is preserved for application
        self.assertEqual([item["name"] for item in plan["items"]],
                         [item[0] for item in self.stack])
        self.assertEqual(plan["included_names"], ["Moss\\style_a.safetensors", "Moss\\style_b.safetensors"])
        self.assertEqual(plan["excluded_names"], [self.accel])

    def test_normalize_without_exclusions_matches_star_math(self):
        plan = build_normalizer_plan(self.stack, "normalize", 4.0, ())
        self.assertAlmostEqual(plan["original_total"], 2.0)
        self.assertAlmostEqual(plan["factor"], 2.0)
        self.assertAlmostEqual(sum(item["applied"] for item in plan["items"]), 4.0)

    def test_normalize_takes_abs_total_and_preserves_sign(self):
        stack = [("a.safetensors", 0.5, 1.0), ("b.safetensors", -0.5, 1.0)]
        plan = build_normalizer_plan(stack, "normalize", 1.0, ())
        self.assertAlmostEqual(plan["original_total"], 1.0)
        self.assertAlmostEqual(plan["factor"], 1.0)
        self.assertAlmostEqual(plan["items"][1]["applied"], -0.5)

    def test_normalize_zero_target_and_zero_total_are_safe(self):
        plan = build_normalizer_plan(self.stack, "normalize", 0.0, ())
        self.assertAlmostEqual(plan["factor"], 0.0)
        self.assertTrue(all(item["applied"] == 0.0 for item in plan["items"]))

        zero_stack = [("a.safetensors", 0.0, 1.0)]
        plan = build_normalizer_plan(zero_stack, "normalize", 2.0, ())
        self.assertAlmostEqual(plan["factor"], 1.0)
        self.assertTrue(plan["warnings"])

    def test_all_excluded_keeps_everything_original(self):
        keys, _, _ = resolve_exclusions([item[0] for item in self.stack], stack=self.stack)
        plan = build_normalizer_plan(self.stack, "normalize", 1.0, keys)
        self.assertEqual(plan["included_names"], [])
        self.assertEqual(plan["original_total"], 0.0)
        self.assertAlmostEqual(plan["factor"], 1.0)
        self.assertTrue(all(item["applied"] == item["source"] for item in plan["items"]))
        self.assertTrue(plan["warnings"])

    def test_blend_weights_sum_to_one_and_excluded_keeps_original(self):
        keys, _, _ = resolve_exclusions([self.accel], stack=self.stack)
        plan = build_normalizer_plan(self.stack, "blend", 1.5, keys)
        self.assertEqual(plan["blend_rows"], [
            ("Moss\\style_a.safetensors", 0.6),
            ("Moss\\style_b.safetensors", 0.4),
        ])
        self.assertAlmostEqual(sum(weight for _, weight in plan["blend_rows"]), 1.0)
        by_name = {item["name"]: item for item in plan["items"]}
        self.assertAlmostEqual(by_name[self.accel]["applied"], 1.0)
        self.assertEqual(by_name["Moss\\style_a.safetensors"]["applied"], 0.0)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            build_normalizer_plan(self.stack, "bogus", 1.0, ())

    def test_report_mentions_target_factor_and_excluded_rows(self):
        keys, _, _ = resolve_exclusions([self.accel], stack=self.stack)
        plan = build_normalizer_plan(self.stack, "normalize", 2.0, keys)
        report = format_normalizer_report(plan, ["Moss\\missing.safetensors"])
        self.assertIn("NORMALIZE MODE", report)
        self.assertIn("Target Total Weight: 2.00", report)
        self.assertIn("Excluded (kept at original strength):", report)
        self.assertIn("[excluded]", report)
        self.assertIn("Moss\\missing.safetensors", report)

    def test_node_contract(self):
        try:
            from efficiency_nodes_ED import LoRAWeightNormalizerED, NODE_CLASS_MAPPINGS
        except ImportError as exc:  # pragma: no cover - requires ComfyUI modules
            self.skipTest(f"ComfyUI modules unavailable: {exc}")
        self.assertIs(NODE_CLASS_MAPPINGS.get("LoRA Weight Normalizer 💬ED"), LoRAWeightNormalizerED)
        types = LoRAWeightNormalizerED.INPUT_TYPES()
        self.assertEqual(list(types["required"]), ["lora_pipe", "mode", "target_weight", "exclude_count"])
        self.assertEqual(types["required"]["lora_pipe"][0], "ED_LORA_PIPE")
        self.assertEqual(types["required"]["mode"][0], ["normalize", "blend"])
        self.assertEqual(LoRAWeightNormalizerED.RETURN_TYPES, ("MODEL", "STRING"))
        self.assertEqual(LoRAWeightNormalizerED.RETURN_NAMES, ("MODEL", "INFO"))
        # optional wildcard accepts dynamically submitted exclude_lora_N rows
        self.assertIn("exclude_lora_7", types["optional"])


if __name__ == "__main__":
    unittest.main()
