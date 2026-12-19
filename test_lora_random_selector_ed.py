import io
import unittest
from contextlib import redirect_stdout

from ed_lora_randomizer import (
    DEFAULT_RANGE_E, DEFAULT_RANGE_S, DEFAULT_RANDOM_ROUNDING,
    MAX_RANDOM_LORAS, RANDOM_ROUNDING_OPTIONS, STRENGTH_MAX, STRENGTH_MIN,
    build_random_selection_plan, format_random_report, parse_range_rows,
    resolve_random_rounding, resolve_strength_endpoint, round_random_strength,
)
from xy_lora_ed import EDLoraPipe, normalize_name


class TestEDLoraRandomizer(unittest.TestCase):
    def setUp(self):
        self.stack = [
            ("Moss\\style_a.safetensors", 1.0, 1.0),
            ("Moss\\style_b.safetensors", 0.8, 0.8),
            ("Moss\\style_c.safetensors", 0.6, 0.6),
            ("Moss\\style_d.safetensors", 0.4, 0.4),
            ("Moss\\style_e.safetensors", 0.2, 0.2),
        ]

    def test_rounding_options_and_aliases(self):
        self.assertEqual(RANDOM_ROUNDING_OPTIONS,
                         ("整数", "1位小数点", "2位小数点", "3位小数点"))
        self.assertEqual(DEFAULT_RANDOM_ROUNDING, "2位小数点")
        self.assertEqual(DEFAULT_RANGE_S, 0.2)
        self.assertEqual(DEFAULT_RANGE_E, 1.0)
        self.assertEqual(resolve_random_rounding("整数"), (0, "整数"))
        self.assertEqual(resolve_random_rounding("1位小数点"), (1, "1位小数点"))
        self.assertEqual(resolve_random_rounding("2位小数点"), (2, "2位小数点"))
        self.assertEqual(resolve_random_rounding("3位小数点"), (3, "3位小数点"))
        self.assertEqual(resolve_random_rounding("保留1位小数点"), (1, "1位小数点"))
        self.assertEqual(resolve_random_rounding("round3"), (3, "3位小数点"))
        self.assertEqual(resolve_random_rounding(None), (2, "2位小数点"))
        with self.assertRaises(ValueError):
            resolve_random_rounding("4位小数点")

    def test_round_random_strength_half_up(self):
        self.assertEqual(round_random_strength(0.256, 2), 0.26)
        self.assertEqual(round_random_strength(0.128, 2), 0.13)
        self.assertEqual(round_random_strength(1.5, 0), 2.0)
        self.assertEqual(round_random_strength(2.5, 0), 3.0)
        self.assertEqual(round_random_strength(0.1234, 3), 0.123)
        self.assertEqual(round_random_strength(0.1235, 3), 0.124)
        self.assertEqual(round_random_strength(-0.0, 2), 0.0)

    def test_parse_range_rows_defaults_aliases_and_clamps(self):
        count, rows = parse_range_rows(3, {
            "model_1_s": 0.2, "model_1_e": 0.8,
            "Model2S": 99, "Model2E": -99,
            # model_3 missing -> defaults
            "model_4_s": 0.1,  # beyond count ignored
        })
        self.assertEqual(count, 3)
        self.assertEqual(rows, [
            (1, 0.2, 0.8),
            (2, STRENGTH_MAX, STRENGTH_MIN),
            (3, DEFAULT_RANGE_S, DEFAULT_RANGE_E),
        ])
        self.assertEqual(parse_range_rows(999, {})[0], MAX_RANDOM_LORAS)
        self.assertEqual(parse_range_rows("bad", {})[0], 0)
        self.assertEqual(parse_range_rows(-5, {})[0], 0)

    def test_resolve_strength_endpoint_fallbacks(self):
        self.assertEqual(resolve_strength_endpoint(None, 0.4), 0.4)
        self.assertEqual(resolve_strength_endpoint("bad", 0.4), 0.4)
        self.assertEqual(resolve_strength_endpoint("nan", 0.4), 0.4)
        self.assertEqual(resolve_strength_endpoint("0.25", 0.4), 0.25)
        self.assertEqual(resolve_strength_endpoint(-99, 0.4), STRENGTH_MIN)
        self.assertEqual(resolve_strength_endpoint(99, 0.4), STRENGTH_MAX)

    def test_fixed_seed_is_deterministic_and_seed_zero_is_fresh(self):
        args = dict(lora_count=2, rounding="2位小数点", seed=12345)
        plan_a = build_random_selection_plan(self.stack, **args)
        plan_b = build_random_selection_plan(self.stack, **args)
        self.assertEqual(plan_a["seed"], 12345)
        self.assertEqual(plan_a["seed_requested"], 12345)
        self.assertEqual(plan_a["selected"], plan_b["selected"])
        plan_other = build_random_selection_plan(self.stack, lora_count=2,
                                                 rounding="2位小数点", seed=54321)
        self.assertNotEqual(plan_a["selected"], plan_other["selected"])

        fresh_a = build_random_selection_plan(self.stack, lora_count=2, seed=0)
        fresh_b = build_random_selection_plan(self.stack, lora_count=2, seed=0)
        self.assertEqual(fresh_a["seed_requested"], 0)
        self.assertGreater(fresh_a["seed"], 0)
        self.assertGreater(fresh_b["seed"], 0)
        self.assertNotEqual(fresh_a["seed"], fresh_b["seed"])

    def test_plan_selects_distinct_candidates_preserving_stack_order(self):
        plan = build_random_selection_plan(self.stack, 2,
                                           range_rows=[(1, 0.4, 0.8), (2, 0.1, 0.3)],
                                           rounding="2位小数点", seed=7)
        self.assertEqual(plan["requested_count"], 2)
        self.assertEqual(plan["selected_count"], 2)
        names = [item["name"] for item in plan["selected"]]
        self.assertEqual(len(set(names)), 2)
        stack_order = [name for name, _m, _c in self.stack]
        self.assertEqual(names, sorted(names, key=stack_order.index))
        self.assertTrue(all(name in stack_order for name in names))
        self.assertEqual([item["slot"] for item in plan["selected"]], [1, 2])
        for item in plan["selected"]:
            self.assertGreaterEqual(item["strength"], item["low"])
            self.assertLessEqual(item["strength"], item["high"])
            self.assertEqual(round(item["strength"], 2), item["strength"])

    def test_each_slot_uses_its_own_model_range(self):
        plan = build_random_selection_plan(
            self.stack, 2,
            range_rows=[(1, 0.2, 0.2), (2, 0.9, 0.9)],
            rounding="1位小数点", seed=99,
        )
        self.assertEqual([item["strength"] for item in plan["selected"]], [0.2, 0.9])
        self.assertEqual([item["low"] for item in plan["selected"]], [0.2, 0.9])
        self.assertEqual([item["high"] for item in plan["selected"]], [0.2, 0.9])

    def test_reversed_range_endpoints_are_swapped(self):
        plan = build_random_selection_plan(
            self.stack, 1, range_rows=[(1, 0.8, 0.2)],
            rounding="2位小数点", seed=3,
        )
        item = plan["selected"][0]
        self.assertEqual((item["low"], item["high"]), (0.2, 0.8))
        self.assertGreaterEqual(item["strength"], 0.2)
        self.assertLessEqual(item["strength"], 0.8)

    def test_integer_rounding_returns_integer_strengths(self):
        for seed in range(1, 20):
            plan = build_random_selection_plan(
                self.stack, 2, range_rows=[(1, 0, 2), (2, 0, 2)],
                rounding="整数", seed=seed,
            )
            for item in plan["selected"]:
                self.assertEqual(item["strength"], float(int(item["strength"])))
                self.assertIn(item["strength"], (0.0, 1.0, 2.0))
                self.assertEqual(item["decimals"], 0)

    def test_negative_strength_range_supported(self):
        plan = build_random_selection_plan(
            self.stack, 1, range_rows=[(1, -1.0, -0.5)],
            rounding="1位小数点", seed=11,
        )
        item = plan["selected"][0]
        self.assertGreaterEqual(item["strength"], -1.0)
        self.assertLessEqual(item["strength"], -0.5)
        self.assertEqual(round(item["strength"], 1), item["strength"])

    def test_excluded_keys_filter_candidates_with_normalized_names(self):
        excluded = "moss/STYLE_B.safetensors"
        plan = build_random_selection_plan(
            self.stack, 10, rounding="2位小数点", seed=5,
            excluded_keys=[normalize_name(excluded)],
        )
        self.assertEqual(plan["total_stack_count"], 5)
        self.assertEqual(plan["candidate_count"], 4)
        self.assertEqual(plan["filtered_excluded_names"], ["Moss\\style_b.safetensors"])
        self.assertNotIn("Moss\\style_b.safetensors", plan["candidate_names"])
        self.assertEqual(plan["selected_count"], 4)
        self.assertNotIn("Moss\\style_b.safetensors",
                         [item["name"] for item in plan["selected"]])

    def test_excluded_rows_are_kept_fixed_with_multiplier_and_rounding(self):
        key_b = normalize_name("Moss\\style_b.safetensors")
        plan = build_random_selection_plan(
            self.stack, 1, range_rows=[(1, 0.5, 0.5)],
            excluded_keys=[key_b],
            excluded_multipliers={key_b: 0.33},
            excluded_rounding="保留2位小数点",
            rounding="2位小数点", seed=1,
        )
        self.assertEqual(plan["candidate_count"], 4)
        self.assertEqual(plan["selected_count"], 1)
        self.assertEqual(plan["fixed_count"], 1)
        fixed = plan["fixed"][0]
        self.assertEqual(fixed["name"], "Moss\\style_b.safetensors")
        self.assertEqual(fixed["source"], 0.8)
        self.assertEqual(fixed["multiplier"], 0.33)
        self.assertEqual(fixed["applied"], 0.26)  # 0.8 * 0.33 = 0.264 -> 0.26
        # Output pipe keeps the fixed excluded row at its source strength (so a
        # downstream Normalizer can apply source x multiplier once), while this
        # node's own MODEL apply_rows use the multiplied/rounded final strength.
        output_map = {name: strength for name, strength, _clip in plan["output_stack"]}
        apply_map = {name: strength for name, strength, _clip in plan["apply_rows"]}
        self.assertEqual(output_map["Moss\\style_b.safetensors"], 0.8)
        self.assertEqual(apply_map["Moss\\style_b.safetensors"], 0.26)
        selected_name = plan["selected"][0]["name"]
        self.assertEqual(output_map[selected_name], 0.5)
        self.assertEqual(apply_map[selected_name], 0.5)
        report = format_random_report(plan)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)
        self.assertIn("[fixed] Moss\\style_b.safetensors: 0.800 x 0.33 -> 0.260", report)

    def test_all_candidates_excluded_and_empty_stack_are_safe(self):
        plan = build_random_selection_plan(
            self.stack, 3, seed=1,
            excluded_keys=[normalize_name(name) for name, _m, _c in self.stack],
        )
        self.assertEqual(plan["candidate_count"], 0)
        self.assertEqual(plan["selected"], [])
        self.assertTrue(plan["warnings"])
        empty = build_random_selection_plan([], 2, seed=1)
        self.assertEqual(empty["selected"], [])
        self.assertTrue(empty["warnings"])

    def test_requesting_more_than_available_selects_all_with_warning(self):
        plan = build_random_selection_plan(self.stack[:2], 5, seed=1)
        self.assertEqual(plan["selected_count"], 2)
        self.assertEqual(plan["requested_count"], 5)
        self.assertTrue(any("requested 5" in warning for warning in plan["warnings"]))

    def test_zero_count_and_duplicate_rows(self):
        zero = build_random_selection_plan(self.stack, 0, seed=1)
        self.assertEqual(zero["selected"], [])
        self.assertTrue(any("lora_count is 0" in warning for warning in zero["warnings"]))
        duplicate = build_random_selection_plan([
            ("Moss\\a.safetensors", 1.0, 1.0),
            ("moss/a.safetensors", 0.5, 0.5),
            ("Moss\\b.safetensors", 0.5, 0.5),
        ], 3, seed=1)
        self.assertEqual(duplicate["candidate_count"], 2)
        self.assertTrue(any("duplicate stack LoRA rows" in w for w in duplicate["warnings"]))

    def test_report_contains_seed_rounding_filter_and_selected_rows(self):
        plan = build_random_selection_plan(
            self.stack, 2, range_rows=[(1, 0.2, 0.4), (2, 0.6, 0.8)],
            rounding="1位小数点", seed=42,
            excluded_keys=[normalize_name("Moss\\style_e.safetensors")],
        )
        plan.update({
            "normalizer_excludes_enabled": True,
            "normalizer_source": "1596",
            "normalizer_excluded_names": ["Moss\\style_e.safetensors"],
            "normalizer_unknown_excludes": ["Moss\\missing.safetensors"],
        })
        report = format_random_report(plan)
        self.assertIn("=== LoRA RANDOM SELECTOR ===", report)
        self.assertIn("Seed: 42 (fixed)", report)
        self.assertIn("Strength Rounding: 1位小数点", report)
        self.assertIn("Normalizer Exclude Filter: on (LoRA Weight Normalizer #1596)", report)
        self.assertIn("Filtered By Normalizer Excludes: 1", report)
        self.assertIn("Ignored unknown normalizer exclude rows: Moss\\missing.safetensors", report)
        for item in plan["selected"]:
            self.assertIn(item["name"], report)
        off_plan = dict(plan)
        off_plan["normalizer_excludes_enabled"] = False
        self.assertIn("Normalizer Exclude Filter: off", format_random_report(off_plan))

    def test_report_fresh_seed_and_no_selection(self):
        plan = build_random_selection_plan([], 0, seed=0)
        report = format_random_report(plan)
        self.assertIn("(fresh random; input seed=0)", report)
        self.assertIn("Selected: (none - base model pass-through)", report)


class TestEDLoraRandomSelectorNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import efficiency_nodes_ED as module
        except ImportError as exc:  # pragma: no cover - requires ComfyUI modules
            raise unittest.SkipTest(f"ComfyUI modules unavailable: {exc}")
        cls.module = module

    def setUp(self):
        self.pipe = EDLoraPipe(
            "BASE_MODEL", "BASE_CLIP", "APPLIED_MODEL", "APPLIED_CLIP",
            [
                ("Moss\\figz_style-Moss.safetensors", 0.8, 1.0),
                ("Moss\\cinevivid_mossV1.safetensors", 0.4, 1.0),
                ("Moss\\realistic_v1.safetensors", 0.4, 1.0),
            ],
            available_loras=[
                "Moss\\figz_style-Moss.safetensors",
                "Moss\\cinevivid_mossV1.safetensors",
                "Moss\\realistic_v1.safetensors",
                "Moss\\disabled_row.safetensors",
            ],
        )

    def test_node_contract(self):
        cls = self.module.LoRARandomSelectorED
        self.assertIs(
            self.module.NODE_CLASS_MAPPINGS.get("LoRA Random Selector 💬ED"), cls
        )
        types = cls.INPUT_TYPES()
        self.assertEqual(list(types["required"]),
                         ["lora_pipe", "use_normalizer_excludes", "lora_count",
                          "rounding", "random_seed"])
        self.assertEqual(types["required"]["lora_pipe"][0], "ED_LORA_PIPE")
        self.assertEqual(types["required"]["use_normalizer_excludes"][0], "BOOLEAN")
        self.assertTrue(types["required"]["use_normalizer_excludes"][1]["default"])
        self.assertEqual(types["required"]["lora_count"][0], "INT")
        self.assertEqual(types["required"]["lora_count"][1]["default"], 1)
        self.assertEqual(types["required"]["lora_count"][1]["min"], 0)
        self.assertEqual(types["required"]["lora_count"][1]["max"], MAX_RANDOM_LORAS)
        self.assertEqual(types["required"]["rounding"][0],
                         ["整数", "1位小数点", "2位小数点", "3位小数点"])
        self.assertEqual(types["required"]["rounding"][1]["default"], "2位小数点")
        self.assertEqual(types["required"]["random_seed"][0], "INT")
        self.assertEqual(types["required"]["random_seed"][1]["default"], 0)
        self.assertIn("prompt", types["hidden"])
        # dynamic Model{i}S / Model{i}E inputs are wildcard optional inputs
        self.assertIn("model_1_s", types["optional"])
        self.assertIn("model_1_e", types["optional"])
        self.assertEqual(cls.RETURN_TYPES, ("MODEL", "ED_LORA_PIPE", "STRING"))
        self.assertEqual(cls.RETURN_NAMES, ("MODEL", "LORA_PIPE", "INFO"))

    def test_select_random_applies_selected_and_outputs_pipe(self):
        cls = self.module.LoRARandomSelectorED
        selector = cls()
        applied = []

        def fake_apply(model, name, strength):
            applied.append((name, strength))
            return f"{model}+{name}"

        selector._apply_one = fake_apply
        with redirect_stdout(io.StringIO()):
            model_out, new_pipe, report = selector.select_random(
                self.pipe,
                use_normalizer_excludes=False,
                lora_count=2,
                rounding="1位小数点",
                random_seed=7,
                model_1_s=0.2, model_1_e=0.4,
                model_2_s=0.6, model_2_e=0.8,
            )
        self.assertEqual(len(applied), 2)
        self.assertEqual(model_out, "BASE_MODEL+" + "+".join(name for name, _s in applied))
        self.assertIsInstance(new_pipe, EDLoraPipe)
        self.assertIs(new_pipe.base_model, self.pipe.base_model)
        self.assertIs(new_pipe.applied_clip, self.pipe.base_clip)
        self.assertEqual(new_pipe.stack, [(name, strength, 0.0) for name, strength in applied])
        self.assertEqual(len(new_pipe.stack), 2)
        self.assertEqual(new_pipe.available_loras, self.pipe.available_loras)
        self.assertGreaterEqual(applied[0][1], 0.2)
        self.assertLessEqual(applied[0][1], 0.4)
        self.assertGreaterEqual(applied[1][1], 0.6)
        self.assertLessEqual(applied[1][1], 0.8)
        self.assertIn("=== LoRA RANDOM SELECTOR ===", report)
        self.assertIn("Normalizer Exclude Filter: off", report)
        for name, strength in applied:
            self.assertIn(name, report)
            self.assertIn(f"{strength:.1f}", report)

    def test_normalizer_exclude_filter_randomizes_only_normalize_loras(self):
        cls = self.module.LoRARandomSelectorED
        selector = cls()
        applied = []
        selector._apply_one = lambda model, name, strength: applied.append((name, strength)) or "OUT"
        prompt = {"1596": {"class_type": "LoRA Weight Normalizer 💬ED", "inputs": {
            "mode": "normalize", "min_strength_map": 0.0, "target_weight": 5.0,
            "rounding_normalize": "关闭", "rounding_exclude": "关闭",
            "exclude_count": 1,
            "exclude_lora_1": "Moss\\figz_style-Moss.safetensors",
            "exclude_lora_1_toggle": True,
            "exclude_lora_1_strength": 0.5,
        }}}
        with redirect_stdout(io.StringIO()):
            _model, new_pipe, report = selector.select_random(
                self.pipe,
                use_normalizer_excludes=True,
                lora_count=10,
                rounding="1位小数点",
                random_seed=3,
                prompt=prompt,
                model_1_s=0.2, model_1_e=0.2,
                model_2_s=0.2, model_2_e=0.2,
                model_3_s=0.2, model_3_e=0.2,
            )
        # Excluded row is NOT randomized; it stays as a fixed row: source 0.8
        # in the pipe (for downstream Normalizer) and 0.8 x 0.5 = 0.4 applied here.
        self.assertEqual(new_pipe.stack[0],
                         ("Moss\\figz_style-Moss.safetensors", 0.8, 0.0))
        selected_rows = new_pipe.stack[1:]
        self.assertEqual({row[0] for row in selected_rows}, {
            "Moss\\cinevivid_mossV1.safetensors",
            "Moss\\realistic_v1.safetensors",
        })
        self.assertTrue(all(abs(row[1] - 0.2) < 1e-9 for row in selected_rows))
        applied_map = dict(applied)
        self.assertAlmostEqual(applied_map["Moss\\figz_style-Moss.safetensors"], 0.4)
        self.assertAlmostEqual(applied_map["Moss\\cinevivid_mossV1.safetensors"], 0.2)
        self.assertAlmostEqual(applied_map["Moss\\realistic_v1.safetensors"], 0.2)
        self.assertIn("Normalizer Exclude Filter: on (LoRA Weight Normalizer #1596)", report)
        self.assertIn("Normalizer Excluded LoRAs: 1", report)
        self.assertIn("Filtered By Normalizer Excludes: 1", report)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)
        self.assertIn("[fixed] Moss\\figz_style-Moss.safetensors: 0.800 x 0.50 -> 0.400", report)

    def test_normalizer_toggle_off_or_filter_off_keeps_row_eligible(self):
        cls = self.module.LoRARandomSelectorED
        selector = cls()
        selector._apply_one = lambda model, name, strength: model
        prompt_off = {"1596": {"class_type": "LoRA Weight Normalizer 💬ED", "inputs": {
            "exclude_count": 1,
            "exclude_lora_1": "Moss\\figz_style-Moss.safetensors",
            "exclude_lora_1_toggle": False,
        }}}
        with redirect_stdout(io.StringIO()):
            _m, pipe_toggle_off, _r = selector.select_random(
                self.pipe, use_normalizer_excludes=True, lora_count=10,
                rounding="2位小数点", random_seed=4, prompt=prompt_off,
                **{f"model_{i}_{side}": 0.5 for i in range(1, 11) for side in ("s", "e")},
            )
        self.assertEqual({row[0] for row in pipe_toggle_off.stack},
                         {row[0] for row in self.pipe.stack})
        # Toggle off ignores the whole normalizer node even if it lists rows.
        with redirect_stdout(io.StringIO()):
            _m2, pipe_filter_off, report_off = selector.select_random(
                self.pipe, use_normalizer_excludes=False, lora_count=10,
                rounding="2位小数点", random_seed=4, prompt=prompt_off,
                **{f"model_{i}_{side}": 0.5 for i in range(1, 11) for side in ("s", "e")},
            )
        self.assertEqual({row[0] for row in pipe_filter_off.stack},
                         {row[0] for row in self.pipe.stack})
        self.assertIn("Normalizer Exclude Filter: off", report_off)

    def test_invalid_pipe_and_missing_base_model_raise(self):
        selector = self.module.LoRARandomSelectorED()
        with self.assertRaises(ValueError):
            selector.select_random("not a pipe")
        no_base = EDLoraPipe(None, None, None, None, [("a.safetensors", 1.0, 1.0)])
        with self.assertRaises(ValueError):
            selector.select_random(no_base)


if __name__ == "__main__":
    unittest.main()
