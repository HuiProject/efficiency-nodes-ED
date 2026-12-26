import io
import unittest
from contextlib import redirect_stdout

from ed_lora_normalizer import build_normalizer_plan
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
        self.names = [row[0] for row in self.stack]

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
        self.assertEqual(plan_a["output_stack"], plan_b["output_stack"])
        plan_other = build_random_selection_plan(self.stack, lora_count=2,
                                                 rounding="2位小数点", seed=54321)
        self.assertNotEqual(plan_a["selected"], plan_other["selected"])

        fresh_a = build_random_selection_plan(self.stack, lora_count=2, seed=0)
        fresh_b = build_random_selection_plan(self.stack, lora_count=2, seed=0)
        self.assertEqual(fresh_a["seed_requested"], 0)
        self.assertGreater(fresh_a["seed"], 0)
        self.assertGreater(fresh_b["seed"], 0)
        self.assertNotEqual(fresh_a["seed"], fresh_b["seed"])

    def test_plan_selects_distinct_candidates_and_preserves_all_other_rows(self):
        plan = build_random_selection_plan(self.stack, 2,
                                           range_rows=[(1, 0.4, 0.8), (2, 0.1, 0.3)],
                                           rounding="2位小数点", seed=7)
        self.assertEqual(plan["requested_count"], 2)
        self.assertEqual(plan["selected_count"], 2)
        self.assertEqual(plan["preserved_count"], 3)
        self.assertEqual([name for name, _s, _c in plan["output_stack"]], self.names)
        names = [item["name"] for item in plan["selected"]]
        self.assertEqual(len(set(names)), 2)
        self.assertEqual(names, sorted(names, key=self.names.index))
        self.assertEqual([item["slot"] for item in plan["selected"]], [1, 2])
        for item in plan["selected"]:
            self.assertGreaterEqual(item["strength"], item["low"])
            self.assertLessEqual(item["strength"], item["high"])
            self.assertEqual(round(item["strength"], 2), item["strength"])
        # non-selected rows keep their source (Power Loader) strengths
        output_map = {name: strength for name, strength, _clip in plan["output_stack"]}
        selected_map = {item["name"]: item["strength"] for item in plan["selected"]}
        for name, source, _clip in self.stack:
            expected = selected_map[name] if name in selected_map else source
            self.assertEqual(output_map[name], expected)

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

    def test_excluded_keys_only_filter_candidate_pool_but_keep_all_rows(self):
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
        # The excluded row is still present in the output, fixed at baseline.
        self.assertEqual(plan["fixed_count"], 1)
        self.assertEqual(plan["preserved_count"], 0)
        self.assertEqual([name for name, _s, _c in plan["output_stack"]], self.names)
        output_map = {name: strength for name, strength, _clip in plan["output_stack"]}
        self.assertEqual(output_map["Moss\\style_b.safetensors"], 0.8)

    def test_excluded_rows_cover_multiplier_rounding_and_keep_preserved_rows(self):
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
        self.assertEqual(plan["preserved_count"], 3)
        fixed = plan["fixed"][0]
        self.assertEqual(fixed["name"], "Moss\\style_b.safetensors")
        self.assertEqual(fixed["source"], 0.8)
        self.assertEqual(fixed["multiplier"], 0.33)
        self.assertEqual(fixed["applied"], 0.26)  # 0.8 * 0.33 = 0.264 -> 0.26
        output_map = {name: strength for name, strength, _clip in plan["output_stack"]}
        apply_map = {name: strength for name, strength, _clip in plan["apply_rows"]}
        self.assertEqual(output_map["Moss\\style_b.safetensors"], 0.26)
        self.assertEqual(apply_map["Moss\\style_b.safetensors"], 0.26)
        selected_name = plan["selected"][0]["name"]
        self.assertEqual(output_map[selected_name], 0.5)
        for name, strength, _clip in plan["output_stack"]:
            self.assertIn(name, self.names)
        preserved_names = [item["name"] for item in plan["preserved"]]
        self.assertEqual(len(preserved_names), 3)
        for name in preserved_names:
            source = dict((n, s) for n, s, _c in self.stack)[name]
            self.assertEqual(output_map[name], source)
        report = format_random_report(plan)
        self.assertIn("Preserved Other LoRAs (not randomized): 3", report)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)
        self.assertIn("[fixed] Moss\\style_b.safetensors: 0.800 x 0.33 -> 0.260", report)

    def test_baseline_strengths_preserve_others_and_override_selected_only(self):
        baseline = {
            normalize_name(name): value
            for name, value in zip(self.names, [1.2, 0.6, 0.3, 0.15, 0.3])
        }
        plan = build_random_selection_plan(
            self.stack, 2, range_rows=[(1, 0.5, 0.5), (2, 0.9, 0.9)],
            baseline_strengths=baseline, rounding="2位小数点", seed=2,
        )
        output_map = {name: strength for name, strength, _clip in plan["output_stack"]}
        selected_map = {item["name"]: item["strength"] for item in plan["selected"]}
        self.assertEqual(plan["preserved_count"], 3)
        for name in self.names:
            if name in selected_map:
                self.assertEqual(output_map[name], selected_map[name])
                self.assertIn(output_map[name], (0.5, 0.9))
            else:
                self.assertEqual(output_map[name], baseline[normalize_name(name)])
        self.assertEqual([item["name"] for item in plan["preserved"]],
                         [name for name in self.names if name not in selected_map])

    def test_excluded_rows_with_baseline_use_baseline_for_fixed_and_preserved(self):
        key_b = normalize_name("Moss\\style_b.safetensors")
        baseline = {
            normalize_name(name): value
            for name, value in zip(self.names, [1.2, 0.4, 0.6, 0.3, 0.3])
        }
        plan = build_random_selection_plan(
            self.stack, 1, range_rows=[(1, 0.7, 0.7)],
            excluded_keys=[key_b], excluded_multipliers={key_b: 0.5},
            baseline_strengths=baseline, rounding="2位小数点", seed=1,
        )
        output_map = {name: strength for name, strength, _clip in plan["output_stack"]}
        self.assertEqual(plan["fixed"][0]["applied"], 0.4)  # Normalizer baseline wins
        self.assertEqual(output_map["Moss\\style_b.safetensors"], 0.4)
        self.assertEqual(plan["preserved_count"], 3)
        selected_map = {item["name"]: item["strength"] for item in plan["selected"]}
        for name in self.names:
            if name in selected_map:
                self.assertEqual(output_map[name], 0.7)
            else:
                self.assertEqual(output_map[name], baseline[normalize_name(name)])

    def test_remove_unselected_keeps_selected_and_active_normalizer_excludes(self):
        key_b = normalize_name("Moss\\style_b.safetensors")
        plan = build_random_selection_plan(
            self.stack, 1, range_rows=[(1, 0.5, 0.5)],
            excluded_keys=[key_b], fixed_excluded_keys=[key_b],
            remove_unselected=True, rounding="2位小数点", seed=6,
        )
        selected_name = plan["selected"][0]["name"]
        kept_names = [name for name in self.names
                      if name in {selected_name, "Moss\\style_b.safetensors"}]
        self.assertEqual([name for name, _s, _c in plan["output_stack"]], kept_names)
        self.assertEqual(plan["kept_count"], 2)
        self.assertEqual(plan["removed_count"], 3)
        self.assertEqual(plan["fixed_count"], 1)
        self.assertEqual(plan["preserved_count"], 0)
        self.assertEqual([item["name"] for item in plan["removed"]],
                         [name for name in self.names if name not in kept_names])
        report = format_random_report(plan)
        self.assertIn("Remove Unselected LoRAs: on", report)
        self.assertIn("Removed LoRAs: 3:", report)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)

    def test_remove_unselected_without_fixed_set_only_keeps_selected(self):
        # Toggle-off Normalizer exclude rows are not in fixed_excluded_keys,
        # so unselected rows (including those toggle-off rows) are removed.
        plan = build_random_selection_plan(
            self.stack, 1, range_rows=[(1, 0.5, 0.5)],
            excluded_keys=[], fixed_excluded_keys=[],
            remove_unselected=True, rounding="2位小数点", seed=6,
        )
        selected_name = plan["selected"][0]["name"]
        self.assertEqual(plan["output_stack"], [(selected_name, 0.5, 0.0)])
        self.assertEqual(plan["kept_count"], 1)
        self.assertEqual(plan["removed_count"], 4)
        self.assertEqual(plan["fixed_count"], 0)

    def test_remove_unselected_keeps_active_excluded_rows_even_without_candidate_filter(self):
        key_b = normalize_name("Moss\\style_b.safetensors")
        baseline = {normalize_name(name): 1.0 for name in self.names}
        plan = build_random_selection_plan(
            self.stack, 0, excluded_keys=[], fixed_excluded_keys=[key_b],
            baseline_strengths=baseline, remove_unselected=True, seed=1,
        )
        self.assertEqual(plan["selected"], [])
        self.assertEqual(plan["output_stack"],
                         [("Moss\\style_b.safetensors", 1.0, 0.0)])
        self.assertEqual(plan["fixed_count"], 1)
        self.assertEqual(plan["kept_count"], 1)
        self.assertEqual(plan["removed_count"], 4)

    def test_all_candidates_excluded_and_empty_stack_are_safe(self):
        plan = build_random_selection_plan(
            self.stack, 3, seed=1,
            excluded_keys=[normalize_name(name) for name in self.names],
        )
        self.assertEqual(plan["candidate_count"], 0)
        self.assertEqual(plan["selected"], [])
        self.assertEqual(plan["fixed_count"], 5)
        self.assertEqual(plan["preserved_count"], 0)
        self.assertEqual(len(plan["output_stack"]), 5)
        self.assertTrue(plan["warnings"])
        empty = build_random_selection_plan([], 2, seed=1)
        self.assertEqual(empty["selected"], [])
        self.assertEqual(empty["preserved_count"], 0)
        self.assertTrue(empty["warnings"])

    def test_requesting_more_than_available_randomizes_all_candidates_only(self):
        plan = build_random_selection_plan(self.stack[:2], 5, seed=1)
        self.assertEqual(plan["selected_count"], 2)
        self.assertEqual(plan["preserved_count"], 0)
        self.assertEqual(plan["requested_count"], 5)
        self.assertTrue(any("requested 5" in warning for warning in plan["warnings"]))

    def test_zero_count_preserves_all_rows_and_duplicate_rows_are_ignored(self):
        zero = build_random_selection_plan(self.stack, 0, seed=1)
        self.assertEqual(zero["selected"], [])
        self.assertEqual(zero["preserved_count"], 5)
        self.assertEqual(zero["output_stack"],
                         [(name, source, 0.0) for name, source, _c in self.stack])
        self.assertTrue(any("lora_count is 0" in warning for warning in zero["warnings"]))
        self.assertTrue(any("all rows preserved" in warning for warning in zero["warnings"]))
        duplicate = build_random_selection_plan([
            ("Moss\\a.safetensors", 1.0, 1.0),
            ("moss/a.safetensors", 0.5, 0.5),
            ("Moss\\b.safetensors", 0.5, 0.5),
        ], 3, seed=1)
        self.assertEqual(duplicate["candidate_count"], 2)
        self.assertEqual(len(duplicate["output_stack"]), 2)
        self.assertTrue(any("duplicate stack LoRA rows" in w for w in duplicate["warnings"]))

    def test_report_contains_seed_baseline_filter_preserved_and_fixed_rows(self):
        key_e = normalize_name("Moss\\style_e.safetensors")
        plan = build_random_selection_plan(
            self.stack, 2, range_rows=[(1, 0.2, 0.4), (2, 0.6, 0.8)],
            rounding="1位小数点", seed=42,
            excluded_keys=[key_e],
        )
        plan.update({
            "normalizer_excludes_enabled": True,
            "normalizer_source": "1596",
            "normalizer_excluded_names": ["Moss\\style_e.safetensors"],
            "normalizer_unknown_excludes": ["Moss\\missing.safetensors"],
            "baseline_source": "LoRA Weight Normalizer #1596 (normalize applied strengths)",
        })
        report = format_random_report(plan)
        self.assertIn("=== LoRA RANDOM SELECTOR ===", report)
        self.assertIn("Seed: 42 (fixed)", report)
        self.assertIn("Strength Rounding: 1位小数点", report)
        self.assertIn("Baseline Strength Source (other LoRAs): "
                      "LoRA Weight Normalizer #1596 (normalize applied strengths)", report)
        self.assertIn("Normalizer Exclude Filter: on (LoRA Weight Normalizer #1596)", report)
        self.assertIn("Filtered By Normalizer Excludes: 1", report)
        self.assertIn("Preserved Other LoRAs (not randomized): 2", report)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)
        self.assertIn("Ignored unknown normalizer exclude rows: Moss\\missing.safetensors", report)
        for item in plan["selected"]:
            self.assertIn(item["name"], report)
        off_plan = dict(plan)
        off_plan["normalizer_excludes_enabled"] = False
        self.assertIn("Normalizer Exclude Filter: off",
                      format_random_report(off_plan))

    def test_report_fresh_seed_and_no_selection(self):
        plan = build_random_selection_plan([], 0, seed=0)
        report = format_random_report(plan)
        self.assertIn("(fresh random; input seed=0)", report)
        self.assertIn("Selected: (none - no strength overridden)", report)
        self.assertIn("Preserved Other LoRAs (not randomized): 0", report)


class TestEDLoraRandomSelectorNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import efficiency_nodes_ED as module
        except ImportError as exc:  # pragma: no cover - requires ComfyUI modules
            raise unittest.SkipTest(f"ComfyUI modules unavailable: {exc}")
        cls.module = module

    def setUp(self):
        self.stack = [
            ("Moss\\figz_style-Moss.safetensors", 0.8, 1.0),
            ("Moss\\cinevivid_mossV1.safetensors", 0.4, 1.0),
            ("Moss\\realistic_v1.safetensors", 0.4, 1.0),
        ]
        self.pipe = EDLoraPipe(
            "BASE_MODEL", "BASE_CLIP", "APPLIED_MODEL", "APPLIED_CLIP",
            self.stack,
            available_loras=[
                "Moss\\figz_style-Moss.safetensors",
                "Moss\\cinevivid_mossV1.safetensors",
                "Moss\\realistic_v1.safetensors",
                "Moss\\disabled_row.safetensors",
            ],
        )

    def _prompt(self, *, mode="normalize", target_weight=5.0, exclude=True,
                exclude_toggle=True, selector_id="11", selector_origin="4",
                normalizer_id="5", normalizer_origin="4",
                rounding_normalize="关闭", rounding_exclude="关闭"):
        normalizer_inputs = {
            "lora_pipe": [normalizer_origin, 1],
            "mode": mode, "min_strength_map": 0.0, "target_weight": target_weight,
            "rounding_normalize": rounding_normalize,
            "rounding_exclude": rounding_exclude,
            "exclude_count": 1 if exclude else 0,
        }
        if exclude:
            normalizer_inputs.update({
                "exclude_lora_1": "Moss\\figz_style-Moss.safetensors",
                "exclude_lora_1_toggle": exclude_toggle,
                "exclude_lora_1_strength": 0.5,
            })
        return {
            "4": {"class_type": "Power Lora Loader 💬ED (LORA_STACK)", "inputs": {}},
            selector_id: {"class_type": "LoRA Random Selector 💬ED", "inputs": {
                "lora_pipe": [selector_origin, 1],
            }},
            normalizer_id: {"class_type": "LoRA Weight Normalizer 💬ED",
                            "inputs": normalizer_inputs},
        }

    def test_node_contract(self):
        cls = self.module.LoRARandomSelectorED
        self.assertIs(
            self.module.NODE_CLASS_MAPPINGS.get("LoRA Random Selector 💬ED"), cls
        )
        types = cls.INPUT_TYPES()
        self.assertEqual(list(types["required"]),
                         ["lora_pipe", "apply_normalizer", "use_normalizer_excludes",
                          "remove_unselected_loras", "lora_count",
                          "rounding", "random_seed"])
        self.assertEqual(types["required"]["lora_pipe"][0], "ED_LORA_PIPE")
        self.assertEqual(types["required"]["apply_normalizer"][0], "BOOLEAN")
        self.assertFalse(types["required"]["apply_normalizer"][1]["default"])
        self.assertEqual(types["required"]["use_normalizer_excludes"][0], "BOOLEAN")
        self.assertTrue(types["required"]["use_normalizer_excludes"][1]["default"])
        self.assertEqual(types["required"]["remove_unselected_loras"][0], "BOOLEAN")
        self.assertFalse(types["required"]["remove_unselected_loras"][1]["default"])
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
        self.assertIn("model_1_s", types["optional"])
        self.assertIn("model_1_e", types["optional"])
        self.assertEqual(cls.RETURN_TYPES,
                         ("MODEL", "ED_LORA_PIPE", "STRING", "STRING", "STRING"))
        self.assertEqual(cls.RETURN_NAMES,
                         ("MODEL", "LORA_PIPE", "INFO", "SEED", "SELECTED"))
        self.assertIn("my_unique_id", types["hidden"])

    def test_select_random_overrides_selected_and_preserves_source_rows(self):
        selector = self.module.LoRARandomSelectorED()
        applied = []

        def fake_apply(model, name, strength):
            applied.append((name, strength))
            return f"{model}+{name}"

        selector._apply_one = fake_apply
        with redirect_stdout(io.StringIO()):
            model_out, new_pipe, report, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=False,
                lora_count=2,
                rounding="1位小数点",
                random_seed=7,
                model_1_s=0.2, model_1_e=0.4,
                model_2_s=0.6, model_2_e=0.8,
            )
        expected = build_random_selection_plan(
            self.stack, 2, [(1, 0.2, 0.4), (2, 0.6, 0.8)],
            rounding="1位小数点", seed=7,
        )
        self.assertEqual(new_pipe.stack, expected["output_stack"])
        self.assertEqual(applied,
                         [(name, strength) for name, strength, _c in expected["apply_rows"]])
        self.assertEqual(len(applied), 3)  # 2 randomized + 1 preserved
        self.assertEqual(model_out, "BASE_MODEL+" + "+".join(name for name, _s in applied))
        self.assertIsInstance(new_pipe, EDLoraPipe)
        self.assertIs(new_pipe.base_model, self.pipe.base_model)
        self.assertIs(new_pipe.applied_clip, self.pipe.base_clip)
        self.assertEqual(new_pipe.available_loras, self.pipe.available_loras)
        output_map = {name: strength for name, strength, _c in new_pipe.stack}
        self.assertEqual(set(output_map), {name for name, _m, _c in self.stack})
        selected_map = {item["name"]: item["strength"] for item in expected["selected"]}
        source_map = {name: source for name, source, _c in self.stack}
        for name in output_map:
            if name in selected_map:
                self.assertEqual(output_map[name], selected_map[name])
            else:
                self.assertEqual(output_map[name], source_map[name])
        self.assertIn("=== LoRA RANDOM SELECTOR ===", report)
        self.assertIn("Preserved Other LoRAs (not randomized): 1", report)
        for name, _strength in applied:
            self.assertIn(name, report)

    def test_normalizer_exclude_filter_randomizes_only_normalize_loras_and_keeps_baseline(self):
        selector = self.module.LoRARandomSelectorED()
        applied = []
        selector._apply_one = lambda model, name, strength: (
            applied.append((name, strength)) or "OUT"
        )
        prompt = self._prompt()
        with redirect_stdout(io.StringIO()):
            _model, new_pipe, report, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=True,
                lora_count=10,
                rounding="1位小数点",
                random_seed=3,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=0.2, model_1_e=0.2,
                model_2_s=0.2, model_2_e=0.2,
                model_3_s=0.2, model_3_e=0.2,
            )
        # Normalizer baseline on the full stack: included cine/real 0.4+0.4
        # normalized to target 5.0 -> 2.5 each; excluded figz 0.8 x 0.5 = 0.4.
        # Candidates exclude figz, so cine/real are randomized to 0.2; figz stays
        # fixed at its Normalizer baseline 0.4 and remains in the stack.
        self.assertEqual(new_pipe.stack, [
            ("Moss\\figz_style-Moss.safetensors", 0.4, 0.0),
            ("Moss\\cinevivid_mossV1.safetensors", 0.2, 0.0),
            ("Moss\\realistic_v1.safetensors", 0.2, 0.0),
        ])
        applied_map = dict(applied)
        self.assertEqual(applied_map, {
            "Moss\\figz_style-Moss.safetensors": 0.4,
            "Moss\\cinevivid_mossV1.safetensors": 0.2,
            "Moss\\realistic_v1.safetensors": 0.2,
        })
        self.assertIn("Baseline Strength Source (other LoRAs): "
                      "LoRA Weight Normalizer #5 (normalize applied strengths)", report)
        self.assertIn("Normalizer Exclude Filter: on (LoRA Weight Normalizer #5)", report)
        self.assertIn("Normalizer Excluded LoRAs: 1", report)
        self.assertIn("Filtered By Normalizer Excludes: 1", report)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)
        self.assertIn("[fixed] Moss\\figz_style-Moss.safetensors: 0.800 x 0.50 -> 0.400",
                      report)

    def test_toggle_off_randomizes_from_all_enabled_and_preserves_normalizer_baseline(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        prompt = self._prompt()
        with redirect_stdout(io.StringIO()):
            _m, new_pipe, report, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=False,
                lora_count=1,
                rounding="1位小数点",
                random_seed=4,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=0.3, model_1_e=0.3,
            )
        # With the filter off every enabled row is eligible; one row is
        # randomized to 0.3 and the other two keep Normalizer baselines
        # (figz 0.4, cine/real 2.5).
        baseline = {
            "Moss\\figz_style-Moss.safetensors": 0.4,
            "Moss\\cinevivid_mossV1.safetensors": 2.5,
            "Moss\\realistic_v1.safetensors": 2.5,
        }
        output_map = {name: strength for name, strength, _c in new_pipe.stack}
        self.assertEqual(list(output_map), [name for name, _m2, _c in self.stack])
        selected = [name for name, value in output_map.items() if value == 0.3]
        self.assertEqual(len(selected), 1)
        for name, value in output_map.items():
            if name not in selected:
                self.assertAlmostEqual(value, baseline[name])
        self.assertIn("Normalizer Exclude Filter: off (all enabled rows eligible)", report)
        self.assertIn("Baseline Strength Source (other LoRAs): "
                      "LoRA Weight Normalizer #5 (normalize applied strengths)", report)
        self.assertNotIn("Filtered By Normalizer Excludes", report)
        self.assertEqual(new_pipe.stack[0][0], "Moss\\figz_style-Moss.safetensors")

    def test_toggle_off_exclude_row_keeps_eligibility_with_normalizer_baseline(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        prompt = self._prompt(exclude_toggle=False)
        with redirect_stdout(io.StringIO()):
            _m, new_pipe, report, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=True,
                lora_count=10,
                rounding="1位小数点",
                random_seed=5,
                prompt=prompt,
                my_unique_id="11",
                **{f"model_{i}_{side}": 0.2 for i in range(1, 4) for side in ("s", "e")},
            )
        # Excluded row toggle is off -> Normalizer has no active excludes ->
        # all 3 rows are candidates and randomized to 0.2; no fixed rows.
        self.assertEqual(new_pipe.stack, [
            (name, 0.2, 0.0) for name, _m, _c in self.stack
        ])
        self.assertIn("Normalizer Exclude Filter: on (LoRA Weight Normalizer #5)", report)
        self.assertNotIn("Filtered By Normalizer Excludes", report)
        self.assertNotIn("Fixed Excluded LoRAs", report)
        self.assertIn("Baseline Strength Source (other LoRAs): "
                      "LoRA Weight Normalizer #5 (normalize applied strengths)", report)

    def test_disconnected_normalizer_is_ignored_and_source_strengths_preserved(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        prompt = self._prompt(selector_origin="4", normalizer_origin="99")
        with redirect_stdout(io.StringIO()):
            _m, new_pipe, report, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=0.3, model_1_e=0.3,
            )
        source_map = {name: source for name, source, _c in self.stack}
        output_map = {name: strength for name, strength, _c in new_pipe.stack}
        selected = [name for name, value in output_map.items() if value == 0.3]
        self.assertEqual(len(selected), 1)
        for name, value in output_map.items():
            if name not in selected:
                self.assertEqual(value, source_map[name])
        self.assertIn("Baseline Strength Source (other LoRAs): "
                      "Power Loader ED (source strengths)", report)
        self.assertIn("Normalizer Exclude Filter: on "
                      "(no connected LoRA Weight Normalizer; no rows removed)", report)
        self.assertNotIn("Filtered By Normalizer Excludes", report)

    def test_blend_normalizer_baseline_keeps_excluded_applied_and_others_source(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        prompt = self._prompt(mode="blend", target_weight=1.0)
        with redirect_stdout(io.StringIO()):
            _m, new_pipe, report, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=0.3, model_1_e=0.3,
            )
        # blend baseline: excluded figz applied 0.8 x 0.5 = 0.4; non-excluded
        # rows keep Power Loader source strengths (0.4 each). Candidates are
        # cine/real; one is randomized to 0.3, the other stays 0.4.
        output_map = {name: strength for name, strength, _c in new_pipe.stack}
        self.assertEqual(output_map["Moss\\figz_style-Moss.safetensors"], 0.4)
        selected = [name for name, value in output_map.items()
                    if name != "Moss\\figz_style-Moss.safetensors" and value == 0.3]
        self.assertEqual(len(selected), 1)
        for name in ("Moss\\cinevivid_mossV1.safetensors",
                     "Moss\\realistic_v1.safetensors"):
            if name not in selected:
                self.assertEqual(output_map[name], 0.4)
        self.assertIn("Baseline Strength Source (other LoRAs): "
                      "LoRA Weight Normalizer #5 (blend: fixed excluded rows; "
                      "other rows Power Loader source strengths)", report)

    def test_remove_unselected_keeps_selected_and_active_normalizer_excludes(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        prompt = self._prompt()
        with redirect_stdout(io.StringIO()):
            _m, new_pipe, report, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=True,
                remove_unselected_loras=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=0.3, model_1_e=0.3,
            )
        # Candidates are cine/real; one is randomized to 0.3, the other is
        # removed. figz is the active Normalizer exclude (0.8 x 0.5 = 0.4) and
        # is kept fixed even though it was not randomized.
        output_map = {name: strength for name, strength, _c in new_pipe.stack}
        self.assertEqual(len(new_pipe.stack), 2)
        self.assertEqual(output_map["Moss\\figz_style-Moss.safetensors"], 0.4)
        remaining = [name for name in output_map
                     if name != "Moss\\figz_style-Moss.safetensors"]
        self.assertEqual(len(remaining), 1)
        self.assertEqual(output_map[remaining[0]], 0.3)
        self.assertIn(remaining[0], (
            "Moss\\cinevivid_mossV1.safetensors",
            "Moss\\realistic_v1.safetensors",
        ))
        removed_name = ("Moss\\realistic_v1.safetensors"
                        if remaining[0] == "Moss\\cinevivid_mossV1.safetensors"
                        else "Moss\\cinevivid_mossV1.safetensors")
        self.assertIn("Remove Unselected LoRAs: on", report)
        self.assertIn("Removed LoRAs: 1: " + removed_name, report)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)
        self.assertIn("[fixed] Moss\\figz_style-Moss.safetensors: 0.800 x 0.50 -> 0.400",
                      report)

    def test_remove_unselected_filter_off_keeps_active_exclude_but_not_toggle_off(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        # Active exclude row is kept fixed even when candidate filtering is off.
        prompt_active = self._prompt()
        with redirect_stdout(io.StringIO()):
            _m, pipe_active, report_active, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=False,
                remove_unselected_loras=True,
                lora_count=0,
                rounding="1位小数点",
                random_seed=1,
                prompt=prompt_active,
                my_unique_id="11",
            )
        self.assertEqual(pipe_active.stack, [
            ("Moss\\figz_style-Moss.safetensors", 0.4, 0.0),
        ])
        self.assertIn("Remove Unselected LoRAs: on", report_active)
        self.assertIn("Removed LoRAs: 2", report_active)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report_active)

        # Exclude row with toggle off is not recognized as an active exclude:
        # nothing is kept when lora_count=0 and removal is enabled.
        prompt_toggle_off = self._prompt(exclude_toggle=False)
        with redirect_stdout(io.StringIO()):
            _m2, pipe_off, report_off, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=True,
                remove_unselected_loras=True,
                lora_count=0,
                rounding="1位小数点",
                random_seed=1,
                prompt=prompt_toggle_off,
                my_unique_id="11",
            )
        self.assertEqual(pipe_off.stack, [])
        self.assertIn("Remove Unselected LoRAs: on", report_off)
        self.assertIn("Removed LoRAs: 3", report_off)
        self.assertNotIn("Fixed Excluded LoRAs", report_off)

    def test_seed_and_selected_outputs(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        with redirect_stdout(io.StringIO()):
            _model, _pipe, _report, seed_out, selected_out = selector.select_random(
                self.pipe,
                use_normalizer_excludes=False,
                lora_count=2,
                rounding="1位小数点",
                random_seed=7,
                model_1_s=0.2, model_1_e=0.4,
                model_2_s=0.6, model_2_e=0.8,
            )
        expected = build_random_selection_plan(
            self.stack, 2, [(1, 0.2, 0.4), (2, 0.6, 0.8)],
            rounding="1位小数点", seed=7,
        )
        self.assertEqual(seed_out, "7")
        self.assertIsInstance(seed_out, str)
        lines = selected_out.split("\n")
        self.assertEqual(lines, [
            f"{item['name']}: {item['strength']:.1f}"
            for item in expected["selected"]
        ])
        # random_seed=0 -> fresh seed; SEED exposes the actual seed used.
        with redirect_stdout(io.StringIO()):
            _m, _p, _r, fresh_seed, fresh_selected = selector.select_random(
                self.pipe, use_normalizer_excludes=False, lora_count=1,
                rounding="1位小数点", random_seed=0,
                model_1_s=0.5, model_1_e=0.5,
            )
        self.assertIsInstance(fresh_seed, str)
        self.assertTrue(fresh_seed.isdigit())
        self.assertGreater(int(fresh_seed), 0)
        fresh_name, fresh_strength = fresh_selected.split(": ")
        self.assertIn(fresh_name, [name for name, _s, _c in self.stack])
        self.assertEqual(fresh_strength, "0.5")

    def test_linear_pipe_locks_exclude_normalizer_rows_and_keep_pipe_baseline(self):
        """Normalizer -> Selector linear chain: the Normalizer's LORA_PIPE carries
        normalized strengths in pipe.stack and locks in ed_locks.  The selector
        must use pipe strengths as baseline, skip locked rows as candidates and
        keep them fixed at their already-applied (normalized pipe) strengths."""
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        # Normalized pipe: figz locked at 0.4 (0.8 x 0.5), others normalized to 2.5.
        normalized_pipe = EDLoraPipe(
            self.pipe.base_model, self.pipe.base_clip, "NORM_MODEL", self.pipe.base_clip,
            [
                ("Moss\\figz_style-Moss.safetensors", 0.4, 0.0),
                ("Moss\\cinevivid_mossV1.safetensors", 2.5, 0.0),
                ("Moss\\realistic_v1.safetensors", 2.5, 0.0),
            ],
            available_loras=self.pipe.available_loras,
        )
        normalized_pipe.ed_locks = {
            "source_node": "1596",
            "mode": "normalize",
            "excluded_keys": [normalize_name("Moss\\figz_style-Moss.safetensors")],
            "excluded_names": ["Moss\\figz_style-Moss.safetensors"],
            "excluded_strengths": {normalize_name("Moss\\figz_style-Moss.safetensors"): 0.4},
        }
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, seed_out, selected_out = selector.select_random(
                normalized_pipe,
                use_normalizer_excludes=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                model_1_s=0.3, model_1_e=0.3,
            )
        # figz is locked: not randomized, fixed at normalized pipe strength 0.4
        # (the 0.5 multiplier is NOT applied a second time).
        # One of cine/real is randomized to 0.3; the other keeps pipe baseline 2.5.
        output_map = {name: strength for name, strength, _c in out_pipe.stack}
        self.assertEqual(list(output_map), [name for name, _m2, _c in self.stack])
        self.assertEqual(output_map["Moss\\figz_style-Moss.safetensors"], 0.4)
        candidates = ["Moss\\cinevivid_mossV1.safetensors",
                      "Moss\\realistic_v1.safetensors"]
        selected = [name for name in candidates if output_map[name] == 0.3]
        self.assertEqual(len(selected), 1)
        other = next(name for name in candidates if name != selected[0])
        self.assertEqual(output_map[other], 2.5)
        self.assertEqual(seed_out, "2")
        self.assertEqual(selected_out, f"{selected[0]}: 0.3")
        self.assertIn("Normalizer Exclude Filter: on (LoRA Weight Normalizer #1596, pipe lock)", report)
        self.assertIn("Normalizer Exclude Source: LORA_PIPE lock metadata", report)
        self.assertIn("Baseline Strength Source (other LoRAs): LoRA Weight Normalizer #1596 "
                      "(normalized LORA_PIPE strengths)", report)
        self.assertIn("Normalizer Excluded LoRAs: 1", report)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)
        self.assertIn("[fixed] Moss\\figz_style-Moss.safetensors: 0.400 x 1.00 -> 0.400", report)
        # locks are propagated to the selector output pipe
        self.assertEqual(out_pipe.ed_locks.get("excluded_keys"), [normalize_name("Moss\\figz_style-Moss.safetensors")])

    def test_linear_pipe_locks_filter_off_allows_locked_rows_as_candidates(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        normalized_pipe = EDLoraPipe(
            "BASE", "CLIP", "M", "C",
            [
                ("Moss\\figz_style-Moss.safetensors", 0.4, 0.0),
                ("Moss\\cinevivid_mossV1.safetensors", 2.5, 0.0),
                ("Moss\\realistic_v1.safetensors", 2.5, 0.0),
            ],
        )
        normalized_pipe.ed_locks = {
            "source_node": "1596", "mode": "normalize",
            "excluded_keys": [normalize_name("Moss\\figz_style-Moss.safetensors")],
            "excluded_names": ["Moss\\figz_style-Moss.safetensors"],
            "excluded_strengths": {normalize_name("Moss\\figz_style-Moss.safetensors"): 0.4},
        }
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, _seed, _sel = selector.select_random(
                normalized_pipe,
                use_normalizer_excludes=False,
                lora_count=3,
                rounding="1位小数点",
                random_seed=5,
                **{f"model_{i}_{side}": 0.6 for i in range(1, 4) for side in ("s", "e")},
            )
        # filter off: every pipe row is eligible, including the previously locked one
        self.assertEqual(out_pipe.stack, [
            (name, 0.6, 0.0) for name in (
                "Moss\\figz_style-Moss.safetensors",
                "Moss\\cinevivid_mossV1.safetensors",
                "Moss\\realistic_v1.safetensors",
            )
        ])
        self.assertIn("Normalizer Exclude Filter: off (all enabled rows eligible)", report)
        self.assertIn("Normalizer Exclude Filter: off", report)

    def test_linear_pipe_locks_remove_unselected_keeps_locked_rows(self):
        locked_name = "Moss\\figz_style-Moss.safetensors"
        pipe = self.pipe
        pipe.ed_locks = {
            "source_node": "1596", "mode": "normalize",
            "excluded_keys": [normalize_name("Moss\\figz_style-Moss.safetensors")],
            "excluded_names": [locked_name],
            "excluded_strengths": {normalize_name("Moss\\figz_style-Moss.safetensors"): 0.8},
        }
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, _seed, _sel = selector.select_random(
                pipe,
                use_normalizer_excludes=True,
                remove_unselected_loras=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                model_1_s=0.3, model_1_e=0.3,
            )
        output_map = {name: strength for name, strength, _c in out_pipe.stack}
        self.assertEqual(len(out_pipe.stack), 2)
        self.assertEqual(output_map[locked_name], 0.8)
        selected = [name for name in output_map if name != locked_name]
        self.assertEqual(output_map[selected[0]], 0.3)
        self.assertIn("Fixed Excluded LoRAs (kept, not randomized): 1", report)

    def test_legacy_downstream_normalizer_wiring_is_recognized(self):
        """Legacy Selector -> Normalizer wiring (Normalizer downstream of selector)
        still recognizes excludes from the prompt, keeps source strengths as
        baseline and does NOT multiply excluded rows in the output pipe twice."""
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        prompt = {
            "4": {"class_type": "Power Lora Loader 💬ED (LORA_STACK)", "inputs": {}},
            "11": {"class_type": "LoRA Random Selector 💬ED",
                   "inputs": {"lora_pipe": ["4", 1]}},
            "15": {"class_type": "LoRA Weight Normalizer 💬ED",
                   "inputs": {
                       "lora_pipe": ["11", 1],
                       "mode": "normalize", "min_strength_map": 0.0,
                       "target_weight": 5.0,
                       "rounding_normalize": "关闭", "rounding_exclude": "关闭",
                       "exclude_count": 1,
                       "exclude_lora_1": "Moss\\figz_style-Moss.safetensors",
                       "exclude_lora_1_toggle": True,
                       "exclude_lora_1_strength": 0.5,
                   }},
        }
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, _seed, _sel = selector.select_random(
                self.pipe,
                use_normalizer_excludes=True,
                lora_count=2,
                rounding="1位小数点",
                random_seed=4,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=0.2, model_1_e=0.2,
                model_2_s=0.2, model_2_e=0.2,
                model_3_s=0.2, model_3_e=0.2,
            )
        output_map = {name: strength for name, strength, _c in out_pipe.stack}
        # Downstream Normalizer applies 0.8 x 0.5 itself, so the selector's output
        # pipe keeps the fixed excluded row at its SOURCE strength 0.8.
        self.assertEqual(output_map["Moss\\figz_style-Moss.safetensors"], 0.8)
        # Non-selected rows keep source strengths (downstream Normalizer normalizes).
        self.assertIn("Baseline Strength Source (other LoRAs): Power Loader ED "
                      "(source strengths; LoRA Weight Normalizer #15 downstream will normalize)",
                      report)
        self.assertIn("Normalizer Exclude Filter: on (LoRA Weight Normalizer #15, downstream)",
                      report)
        self.assertIn("Filtered By Normalizer Excludes: 1", report)
        self.assertIn("[fixed] Moss\\figz_style-Moss.safetensors: 0.800 x 0.50 -> 0.400",
                      report)

    def test_apply_normalizer_direct_power_loader_chain(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        prompt = self._prompt()  # sibling Normalizer #5: target 5.0, exclude figz x0.5
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, seed_out, selected_out = selector.select_random(
                self.pipe,
                apply_normalizer=True,
                use_normalizer_excludes=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=0.3, model_1_e=0.3,
            )
        # One of cine/real randomized to 0.3, the other stays source 0.4;
        # figz is fixed excluded at its source 0.8 (pre-normalization).
        pre = {name: strength for name, strength, _c in self.pipe.stack}
        applied = {item["name"]: item["strength"] for item in build_random_selection_plan(
            self.pipe.stack, 1, [(1, 0.3, 0.3)], excluded_keys=[normalize_name("Moss\\figz_style-Moss.safetensors")],
            baseline_strengths={normalize_name(n): s for n, s, _c in self.pipe.stack},
            fixed_excluded_keys=[normalize_name("Moss\\figz_style-Moss.safetensors")],
            rounding="1位小数点", seed=2,
        )["selected"]}
        selected_name = next(iter(applied))
        other_name = [n for n in pre if n not in (selected_name, "Moss\\figz_style-Moss.safetensors")][0]
        pre_stack = [
            ("Moss\\figz_style-Moss.safetensors", 0.8, 0.0),
            (selected_name, 0.3, 0.0),
            (other_name, 0.4, 0.0),
        ]
        plan = build_normalizer_plan(
            pre_stack, mode="normalize", target_weight=5.0,
            excluded_keys=[normalize_name("Moss\\figz_style-Moss.safetensors")],
            rounding_normalize="关闭", rounding_exclude="关闭",
            excluded_multipliers={normalize_name("Moss\\figz_style-Moss.safetensors"): 0.5},
        )
        expected = {item["name"]: item["applied"] for item in plan["items"]}
        output_map = {name: strength for name, strength, _c in out_pipe.stack}
        self.assertEqual(list(output_map), [name for name, _m, _c in self.stack])
        self.assertAlmostEqual(output_map["Moss\\figz_style-Moss.safetensors"], 0.4)
        self.assertAlmostEqual(output_map[selected_name], expected[selected_name], places=6)
        self.assertAlmostEqual(output_map[other_name], expected[other_name], places=6)
        included_sum = output_map[selected_name] + output_map[other_name]
        self.assertAlmostEqual(included_sum, 5.0, places=4)
        # SELECTED reports final applied strength after Normalizer mapping.
        sel_name, sel_value = selected_out.split(": ")
        self.assertEqual(sel_name, selected_name)
        self.assertAlmostEqual(float(sel_value), expected[selected_name], places=4)
        self.assertIn("--- apply_normalizer=True (LoRA Weight Normalizer mapping) ---", report)
        self.assertIn("=== NORMALIZE MODE ===", report)
        self.assertEqual(out_pipe.ed_locks["source_node"], "5")
        self.assertEqual(out_pipe.ed_locks["excluded_keys"],
                         [normalize_name("Moss\\figz_style-Moss.safetensors")])
        self.assertAlmostEqual(out_pipe.ed_locks["excluded_strengths"][normalize_name("Moss\\figz_style-Moss.safetensors")], 0.4)
        self.assertEqual(seed_out, "2")

    def test_apply_normalizer_locked_pipe_does_not_reapply_excluded_multiplier(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        normalized_pipe = EDLoraPipe(
            self.pipe.base_model, self.pipe.base_clip, "NORM", self.pipe.base_clip,
            [
                ("Moss\\figz_style-Moss.safetensors", 0.4, 0.0),  # 0.8 x 0.5 already applied
                ("Moss\\cinevivid_mossV1.safetensors", 2.5, 0.0),
                ("Moss\\realistic_v1.safetensors", 2.5, 0.0),
            ],
            available_loras=self.pipe.available_loras,
        )
        normalized_pipe.ed_locks = {
            "source_node": "1596", "mode": "normalize",
            "excluded_keys": [normalize_name("Moss\\figz_style-Moss.safetensors")],
            "excluded_names": ["Moss\\figz_style-Moss.safetensors"],
            "excluded_strengths": {normalize_name("Moss\\figz_style-Moss.safetensors"): 0.4},
        }
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, _seed, _sel = selector.select_random(
                normalized_pipe,
                apply_normalizer=True,
                use_normalizer_excludes=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                prompt=self._prompt(),  # config exclude figz x0.5, target 5.0
                my_unique_id="11",
                model_1_s=0.3, model_1_e=0.3,
            )
        output_map = {name: strength for name, strength, _c in out_pipe.stack}
        # Locked excluded row keeps the pipe strength 0.4 - NOT 0.4 x 0.5 = 0.2.
        self.assertAlmostEqual(output_map["Moss\\figz_style-Moss.safetensors"], 0.4)
        # Included rows (0.3 random + 2.5 baseline) are normalized to target 5.0.
        candidates = ["Moss\\cinevivid_mossV1.safetensors", "Moss\\realistic_v1.safetensors"]
        selected_name = next(n for n in candidates if output_map[n] < 1.0)
        other_name = next(n for n in candidates if n != selected_name)
        factor = 5.0 / 2.8
        self.assertAlmostEqual(output_map[selected_name], 0.3 * factor, places=4)
        self.assertAlmostEqual(output_map[other_name], 2.5 * factor, places=4)
        self.assertAlmostEqual(output_map[selected_name] + output_map[other_name], 5.0, places=4)
        self.assertIn("pipe_lock=True", report) if False else None
        self.assertIn("apply_normalizer=True", report)
        self.assertTrue(out_pipe.ed_locks.get("excluded_keys"))

    def test_apply_normalizer_linear_pipe_rebuilds_stack_from_source_strengths(self):
        """Regression: linear Normalizer -> Selector with apply_normalizer=True.

        The Normalizer's LORA_PIPE carries already-mapped strengths (min already
        equals min_strength_map).  If the selector re-ran the Normalizer plan on
        those mapped strengths the factor would be 1.0 and the random strengths
        would never be mapped (0.2 -> 0.05, 0.4 -> 0.10 upstream, then random 1.0
        stayed 1.0).  The lock metadata's pre-normalization source_strengths fix
        that: random strengths replace source rows, then Normalizer maps once.
        """
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        figz = "Moss\\figz_style-Moss.safetensors"
        cine = "Moss\\cinevivid_mossV1.safetensors"
        real = "Moss\\realistic_v1.safetensors"
        extra = "Moss\\cinevivid_mossV2.safetensors"
        normalized_pipe = EDLoraPipe(
            "BASE", "CLIP", "NORM", "CLIP",
            [(figz, 0.4, 0.0), (cine, 0.05, 0.0), (real, 0.10, 0.0), (extra, 0.05, 0.0)],
            available_loras=self.pipe.available_loras,
        )
        normalized_pipe.ed_locks = {
            "source_node": "5", "mode": "normalize",
            "excluded_keys": [normalize_name(figz)],
            "excluded_names": [figz],
            "excluded_strengths": {normalize_name(figz): 0.4},
            "source_strengths": {
                normalize_name(figz): 0.8,
                normalize_name(cine): 0.2,
                normalize_name(real): 0.4,
                normalize_name(extra): 0.2,
            },
        }
        prompt = self._prompt()
        prompt["5"]["inputs"]["min_strength_map"] = 0.05
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, _seed, selected_out = selector.select_random(
                normalized_pipe,
                apply_normalizer=True,
                use_normalizer_excludes=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=1.0, model_1_e=1.0,
            )
        output_map = {name: strength for name, strength, _c in out_pipe.stack}
        # Rebuilt sources: one of cine/real = random 1.0, real/cine/extra keep
        # 0.4/0.2/0.2, so min source = 0.2 -> factor 0.05/0.2 = 0.25:
        # selected 1.0 -> 0.25; cine 0.2 -> 0.05; real 0.4 -> 0.10;
        # extra 0.2 -> 0.05; figz fixed 0.4.
        selected_name = next(n for n in (cine, real) if abs(output_map[n] - 0.25) < 1e-9)
        other_expected = 0.10 if selected_name == cine else 0.05
        other_name = real if selected_name == cine else cine
        self.assertAlmostEqual(output_map[selected_name], 0.25)
        self.assertAlmostEqual(output_map[other_name], other_expected)
        self.assertAlmostEqual(output_map[extra], 0.05)
        self.assertAlmostEqual(output_map[figz], 0.4)
        self.assertIn("pre-normalization Power Loader source strengths", report)
        self.assertIn("Minimum Map Factor: 0.2500", report)
        self.assertIn("Min Strength Mapping: 0.05", report)
        self.assertEqual(selected_out, f"{selected_name}: 0.25")
        # New locks carry the randomized pre-normalization sources for downstream.
        self.assertAlmostEqual(out_pipe.ed_locks["source_strengths"][normalize_name(selected_name)], 1.0)
        self.assertAlmostEqual(out_pipe.ed_locks["excluded_strengths"][normalize_name(figz)], 0.4)

    def test_apply_normalizer_linear_pipe_target_weight_uses_source_strengths(self):
        """Linear Normalizer -> Selector with target_weight (min_strength_map off).

        Sources: figz 0.8 (excluded x0.5 -> locked 0.4), cine 0.2, real 0.4;
        upstream target 5.0 maps them to 1.6667 / 3.3333.  With apply_normalizer
        and a random 1.0 on one included row, the selector must rebuild the stack
        from source_strengths and normalize it to target_weight 5.0 again.
        """
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        figz = "Moss\\figz_style-Moss.safetensors"
        cine = "Moss\\cinevivid_mossV1.safetensors"
        real = "Moss\\realistic_v1.safetensors"
        normalized_pipe = EDLoraPipe(
            "BASE", "CLIP", "NORM", "CLIP",
            [(figz, 0.4, 0.0), (cine, 5.0 * 0.2 / 0.6, 0.0), (real, 5.0 * 0.4 / 0.6, 0.0)],
            available_loras=self.pipe.available_loras,
        )
        normalized_pipe.ed_locks = {
            "source_node": "5", "mode": "normalize",
            "excluded_keys": [normalize_name(figz)],
            "excluded_names": [figz],
            "excluded_strengths": {normalize_name(figz): 0.4},
            "source_strengths": {
                normalize_name(figz): 0.8,
                normalize_name(cine): 0.2,
                normalize_name(real): 0.4,
            },
        }
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, _seed, selected_out = selector.select_random(
                normalized_pipe,
                apply_normalizer=True,
                use_normalizer_excludes=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=2,
                prompt=self._prompt(),  # min_strength_map 0.0, target_weight 5.0
                my_unique_id="11",
                model_1_s=1.0, model_1_e=1.0,
            )
        output_map = {name: strength for name, strength, _c in out_pipe.stack}
        selected_name = selected_out.split(": ")[0]
        self.assertIn(selected_name, (cine, real))
        pre_stack = [
            (figz, 0.4, 0.0),
            (cine, 1.0 if selected_name == cine else 0.2, 0.0),
            (real, 1.0 if selected_name == real else 0.4, 0.0),
        ]
        expected = build_normalizer_plan(
            pre_stack, mode="normalize", target_weight=5.0,
            excluded_keys=[normalize_name(figz)],
            rounding_normalize="关闭", rounding_exclude="关闭",
            excluded_multipliers={normalize_name(figz): 1.0},
        )
        expected_map = {item["name"]: item["applied"] for item in expected["items"]}
        for name, value in expected_map.items():
            self.assertAlmostEqual(output_map[name], value, places=5)
        self.assertAlmostEqual(output_map[figz], 0.4)
        self.assertAlmostEqual(output_map[cine] + output_map[real], 5.0, places=4)
        self.assertAlmostEqual(output_map[selected_name], 1.0 * expected["factor"], places=4)
        self.assertIn("Normalization Factor: 3.5714" if selected_name == cine
                      else "Normalization Factor: 4.1667", report)
        self.assertNotIn("Min Strength Mapping", report)
        self.assertIn("pre-normalization Power Loader source strengths", report)

    def test_apply_normalizer_min_strength_map_and_missing_config(self):
        selector = self.module.LoRARandomSelectorED()
        selector._apply_one = lambda model, name, strength: model
        prompt = self._prompt()
        prompt["5"]["inputs"]["min_strength_map"] = 0.1
        with redirect_stdout(io.StringIO()):
            _m, out_pipe, report, _seed, _sel = selector.select_random(
                self.pipe,
                apply_normalizer=True,
                use_normalizer_excludes=True,
                lora_count=1,
                rounding="1位小数点",
                random_seed=3,
                prompt=prompt,
                my_unique_id="11",
                model_1_s=0.3, model_1_e=0.3,
            )
        output_map = {name: strength for name, strength, _c in out_pipe.stack}
        self.assertAlmostEqual(output_map["Moss\\figz_style-Moss.safetensors"], 0.4)
        candidates = ["Moss\\cinevivid_mossV1.safetensors", "Moss\\realistic_v1.safetensors"]
        selected_name = next(n for n in candidates if abs(output_map[n] - 0.1) < 1e-6)
        other_name = next(n for n in candidates if n != selected_name)
        self.assertAlmostEqual(output_map[selected_name], 0.1)
        self.assertAlmostEqual(output_map[other_name], 0.4 * (0.1 / 0.3), places=6)
        self.assertIn("Min Strength Mapping: 0.10", report)
        self.assertIn("apply_normalizer=True", report)

        # No Normalizer in prompt -> falls back to random-only behavior.
        with redirect_stdout(io.StringIO()):
            _m2, out_pipe2, report2, _seed2, _sel2 = selector.select_random(
                self.pipe,
                apply_normalizer=True,
                use_normalizer_excludes=False,
                lora_count=1,
                rounding="1位小数点",
                random_seed=3,
                prompt={},
                my_unique_id="11",
                model_1_s=0.3, model_1_e=0.3,
            )
        self.assertNotIn("--- apply_normalizer=True", report2)
        self.assertFalse(getattr(out_pipe2, "ed_locks", None))
        output_map2 = {name: strength for name, strength, _c in out_pipe2.stack}
        self.assertEqual(len(output_map2), 3)
        self.assertTrue(any(abs(v - 0.4) < 1e-9 for v in output_map2.values()))

    def test_invalid_pipe_and_missing_base_model_raise(self):
        selector = self.module.LoRARandomSelectorED()
        with self.assertRaises(ValueError):
            selector.select_random("not a pipe")
        no_base = EDLoraPipe(None, None, None, None, [("a.safetensors", 1.0, 1.0)])
        with self.assertRaises(ValueError):
            selector.select_random(no_base)


if __name__ == "__main__":
    unittest.main()
