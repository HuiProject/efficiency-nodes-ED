import unittest

from ed_lora_normalizer import (
    DEFAULT_EXCLUDE_STRENGTH, DEFAULT_MIN_STRENGTH_MAP, EXCLUDE_STRENGTH_MAX,
    EXCLUDE_STRENGTH_MIN, MAX_EXCLUDE_LORAS, ROUNDING_OPTIONS,
    bind_normalizer_config, build_cell_normalizer_plan,
    build_normalizer_plan, extract_normalizer_config, format_normalizer_report,
    legacy_rounding_pair, normalized_cell_stack, parse_exclude_rows,
    resolve_exclude_plan, resolve_exclude_strength, resolve_exclusions,
    resolve_min_strength_map, resolve_rounding, round_strength,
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
        self.assertEqual(rows, [(1, "Moss\\a.safetensors", 1.0)])

    def test_parse_exclude_rows_respects_row_toggle(self):
        count, rows = parse_exclude_rows(2, {
            "exclude_lora_1": "Moss\\a.safetensors",
            "exclude_lora_1_toggle": False,
            "exclude_lora_2": "Moss\\b.safetensors",
            "exclude_lora_2_toggle": True,
        })
        self.assertEqual(count, 2)
        self.assertEqual(rows, [(2, "Moss\\b.safetensors", 1.0)])

    def test_parse_exclude_rows_missing_toggle_defaults_enabled(self):
        _, rows = parse_exclude_rows(1, {"exclude_lora_1": "Moss\\a.safetensors"})
        self.assertEqual(rows, [(1, "Moss\\a.safetensors", 1.0)])
        _, rows_off = parse_exclude_rows(1, {
            "exclude_lora_1": "Moss\\a.safetensors", "exclude_lora_1_toggle": 0,
        })
        self.assertEqual(rows_off, [])

    def test_parse_exclude_rows_strength_multiplier(self):
        _, rows = parse_exclude_rows(4, {
            "exclude_lora_1": "Moss\\a.safetensors",
            "exclude_lora_1_strength": 0.5,
            "exclude_lora_2": "Moss\\b.safetensors",
            "exclude_lora_2_strength": "bogus",
            "exclude_lora_3": "Moss\\c.safetensors",
            "exclude_lora_3_strength": -5,
            "exclude_lora_4": "Moss\\d.safetensors",
            "exclude_lora_4_strength": 99,
        })
        self.assertEqual(rows, [
            (1, "Moss\\a.safetensors", 0.5),
            (2, "Moss\\b.safetensors", 1.0),
            (3, "Moss\\c.safetensors", 0.0),
            (4, "Moss\\d.safetensors", 10.0),
        ])
        self.assertEqual(DEFAULT_EXCLUDE_STRENGTH, 1.0)
        self.assertEqual(resolve_exclude_strength(None), 1.0)
        self.assertEqual(resolve_exclude_strength(""), 1.0)
        self.assertEqual(resolve_exclude_strength("nan"), 1.0)
        self.assertEqual(resolve_exclude_strength("0.25"), 0.25)
        self.assertEqual(resolve_exclude_strength(EXCLUDE_STRENGTH_MIN - 1), EXCLUDE_STRENGTH_MIN)
        self.assertEqual(resolve_exclude_strength(EXCLUDE_STRENGTH_MAX + 1), EXCLUDE_STRENGTH_MAX)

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

    def test_resolve_rounding_options_and_aliases(self):
        self.assertEqual(ROUNDING_OPTIONS, ("关闭", "保留1位小数点", "保留2位小数点"))
        self.assertEqual(resolve_rounding("关闭"), (None, "关闭"))
        self.assertEqual(resolve_rounding("保留1位小数点"), (1, "保留1位小数点"))
        self.assertEqual(resolve_rounding("保留2位小数点"), (2, "保留2位小数点"))
        self.assertEqual(resolve_rounding("off"), (None, "关闭"))
        self.assertEqual(resolve_rounding("round2"), (2, "保留2位小数点"))
        # 旧版含排除值单参数解析时取位数（完整拆分见 legacy_rounding_pair）
        self.assertEqual(resolve_rounding("保留2位小数点（含排除）"), (2, "保留2位小数点"))
        with self.assertRaises(ValueError):
            resolve_rounding("3位")

    def test_legacy_rounding_pair_maps_old_single_option_to_two_params(self):
        self.assertEqual(legacy_rounding_pair("关闭"), ("关闭", "关闭"))
        self.assertEqual(legacy_rounding_pair("保留1位小数点"), ("保留1位小数点", "关闭"))
        self.assertEqual(legacy_rounding_pair("保留2位小数点"), ("保留2位小数点", "关闭"))
        self.assertEqual(legacy_rounding_pair("保留1位小数点（含排除）"), ("保留1位小数点", "保留1位小数点"))
        self.assertEqual(legacy_rounding_pair("保留2位小数点(含排除)"), ("保留2位小数点", "保留2位小数点"))
        self.assertEqual(legacy_rounding_pair("off"), ("关闭", "关闭"))
        self.assertEqual(legacy_rounding_pair("round1"), ("保留1位小数点", "关闭"))

    def test_round_strength_half_up_examples(self):
        # 用户示例：0.200x0.64=0.128 -> 0.13；0.400x0.64=0.256 -> 0.26
        self.assertEqual(round_strength(0.128, 2), 0.13)
        self.assertEqual(round_strength(0.256, 2), 0.26)
        self.assertEqual(round_strength(0.128, 1), 0.1)
        self.assertEqual(round_strength(0.256, 1), 0.3)
        # 四舍五入（half-up，非银行家舍入）
        self.assertEqual(round_strength(0.125, 2), 0.13)
        self.assertEqual(round_strength(0.135, 2), 0.14)
        self.assertEqual(round_strength(-0.125, 2), -0.13)
        self.assertEqual(round_strength(0.128, None), 0.128)

    def test_normalize_rounding_two_decimals_floats_total(self):
        stack = [
            ("Moss\\cinevivid_mossV1.safetensors", 0.2, 1.0),
            ("Moss\\cinematic_fantasy_moss_v3.safetensors", 0.4, 1.0),
        ]
        plan = build_normalizer_plan(stack, "normalize", 0.384, (), rounding_normalize="保留2位小数点")
        self.assertAlmostEqual(plan["factor"], 0.64)
        self.assertEqual([item["applied"] for item in plan["items"]], [0.13, 0.26])
        self.assertAlmostEqual(plan["applied_total"], 0.39)
        self.assertNotAlmostEqual(plan["applied_total"], 0.384)
        self.assertEqual(plan["rounding_normalize"], "保留2位小数点")
        self.assertEqual(plan["rounding_normalize_digits"], 2)
        self.assertEqual(plan["rounding_exclude"], "关闭")
        self.assertEqual(plan["rounding_exclude_digits"], None)
        report = format_normalizer_report(plan)
        self.assertIn("Strength Rounding (Normalizing LoRAs): 保留2位小数点", report)
        self.assertIn("Strength Rounding (Excluded LoRAs): 关闭", report)
        self.assertIn("0.200 -> 0.13", report)
        self.assertIn("0.400 -> 0.26", report)
        self.assertIn("Applied Total (rounded", report)
        self.assertIn("0.3900", report)

    def test_normalize_rounding_one_decimal(self):
        stack = [
            ("Moss\\cinevivid_mossV1.safetensors", 0.2, 1.0),
            ("Moss\\cinematic_fantasy_moss_v3.safetensors", 0.4, 1.0),
        ]
        plan = build_normalizer_plan(stack, "normalize", 0.384, (), rounding_normalize="保留1位小数点")
        self.assertEqual([item["applied"] for item in plan["items"]], [0.1, 0.3])
        self.assertAlmostEqual(plan["applied_total"], 0.4)
        report = format_normalizer_report(plan)
        self.assertIn("0.200 -> 0.1", report)
        self.assertIn("0.400 -> 0.3", report)

    def test_normalize_rounding_off_keeps_full_precision(self):
        plan = build_normalizer_plan(self.stack, "normalize", 0.384, ())
        self.assertTrue(all(isinstance(item["applied"], float) for item in plan["items"]))
        self.assertAlmostEqual(plan["applied_total"], 0.384)
        report = format_normalizer_report(plan)
        self.assertIn("Strength Rounding (Normalizing LoRAs): 关闭", report)
        self.assertIn("Strength Rounding (Excluded LoRAs): 关闭", report)

    def test_rounding_keeps_excluded_rows_untouched(self):
        keys, _, _ = resolve_exclusions([self.accel], stack=self.stack)
        plan = build_normalizer_plan(self.stack, "normalize", 0.384, keys,
                                     rounding_normalize="保留2位小数点")
        by_name = {item["name"]: item for item in plan["items"]}
        self.assertTrue(by_name[self.accel]["excluded"])
        self.assertEqual(by_name[self.accel]["applied"], 1.0)
        # included total = 0.6 + 0.4 = 1.0 -> factor 0.384
        self.assertAlmostEqual(plan["factor"], 0.384)
        self.assertEqual(by_name["Moss\\style_a.safetensors"]["applied"], 0.23)
        self.assertEqual(by_name["Moss\\style_b.safetensors"]["applied"], 0.15)
        self.assertAlmostEqual(plan["applied_total"], 0.38)

    def test_blend_rounding_rounds_applied_target_strength(self):
        plan = build_normalizer_plan(self.stack, "blend", 0.384, (), rounding_normalize="保留2位小数点")
        self.assertEqual(plan["applied_target_weight"], 0.38)
        self.assertAlmostEqual(plan["target_weight"], 0.384)
        self.assertIn("0.38", format_normalizer_report(plan))
        plan_off = build_normalizer_plan(self.stack, "blend", 0.384, ())
        self.assertAlmostEqual(plan_off["applied_target_weight"], 0.384)

    def test_independent_rounding_normalize_and_exclude_options(self):
        # 排除行：0.8 × 0.33 = 0.264；未排除：0.6 / 0.4，target 0.384 -> factor 0.384
        # （0.6×0.384=0.2304，0.4×0.384=0.1536）。两套 rounding 各自独立生效。
        stack = [
            ("Moss\\excl.safetensors", 0.8, 1.0),
            ("Moss\\a.safetensors", 0.6, 1.0),
            ("Moss\\b.safetensors", 0.4, 1.0),
        ]
        keys, _, multipliers, _ = resolve_exclude_plan(
            [(1, "Moss\\excl.safetensors", 0.33)], stack=stack
        )

        # 1) 仅 Normalize 舍入 2 位：排除行保持 0.264
        plan = build_normalizer_plan(
            stack, "normalize", 0.384, keys, excluded_multipliers=multipliers,
            rounding_normalize="保留2位小数点",
        )
        by = {item["name"]: item for item in plan["items"]}
        self.assertEqual(plan["rounding_normalize"], "保留2位小数点")
        self.assertEqual(plan["rounding_exclude"], "关闭")
        self.assertAlmostEqual(by["Moss\\excl.safetensors"]["applied"], 0.264, places=6)
        self.assertEqual(by["Moss\\a.safetensors"]["applied"], 0.23)
        self.assertEqual(by["Moss\\b.safetensors"]["applied"], 0.15)
        report = format_normalizer_report(plan)
        self.assertIn("Strength Rounding (Normalizing LoRAs): 保留2位小数点", report)
        self.assertIn("Strength Rounding (Excluded LoRAs): 关闭", report)
        self.assertIn("Moss\\excl.safetensors: 0.800 x 0.33 -> 0.264", report)
        self.assertIn("0.600 -> 0.23", report)

        # 2) 仅排除舍入 2 位：排除行 0.26，Normalize 保持全精度
        plan = build_normalizer_plan(
            stack, "normalize", 0.384, keys, excluded_multipliers=multipliers,
            rounding_exclude="保留2位小数点",
        )
        by = {item["name"]: item for item in plan["items"]}
        self.assertEqual(plan["rounding_normalize"], "关闭")
        self.assertEqual(plan["rounding_exclude"], "保留2位小数点")
        self.assertEqual(by["Moss\\excl.safetensors"]["applied"], 0.26)
        self.assertAlmostEqual(plan["excluded_final_total"], 0.26)
        self.assertAlmostEqual(by["Moss\\a.safetensors"]["applied"], 0.2304, places=6)
        self.assertAlmostEqual(by["Moss\\b.safetensors"]["applied"], 0.1536, places=6)
        report = format_normalizer_report(plan)
        self.assertIn("Strength Rounding (Normalizing LoRAs): 关闭", report)
        self.assertIn("Strength Rounding (Excluded LoRAs): 保留2位小数点", report)
        self.assertIn("Moss\\excl.safetensors: 0.800 x 0.33 -> 0.26", report)
        self.assertIn("[excluded] Moss\\excl.safetensors: 0.800 x 0.33 -> 0.26", report)
        self.assertIn("Excluded Final Total: 0.260", report)
        self.assertIn("0.600 -> 0.230", report)
        self.assertIn("Applied Total (included):", report)

        # 3) 两套不同档位自由组合：Normalize 1 位 + 排除 2 位
        plan = build_normalizer_plan(
            stack, "normalize", 0.384, keys, excluded_multipliers=multipliers,
            rounding_normalize="保留1位小数点", rounding_exclude="保留2位小数点",
        )
        by = {item["name"]: item for item in plan["items"]}
        self.assertEqual(by["Moss\\excl.safetensors"]["applied"], 0.26)
        self.assertEqual(by["Moss\\a.safetensors"]["applied"], 0.2)
        self.assertEqual(by["Moss\\b.safetensors"]["applied"], 0.2)
        self.assertAlmostEqual(plan["applied_total"], 0.4)
        report = format_normalizer_report(plan)
        self.assertIn("Strength Rounding (Normalizing LoRAs): 保留1位小数点", report)
        self.assertIn("Strength Rounding (Excluded LoRAs): 保留2位小数点", report)
        self.assertIn("0.600 -> 0.2", report)
        self.assertIn("Moss\\excl.safetensors: 0.800 x 0.33 -> 0.26", report)

        # 4) 两套都 1 位
        plan = build_normalizer_plan(
            stack, "normalize", 0.384, keys, excluded_multipliers=multipliers,
            rounding_normalize="保留1位小数点", rounding_exclude="保留1位小数点",
        )
        by = {item["name"]: item for item in plan["items"]}
        self.assertEqual(by["Moss\\excl.safetensors"]["applied"], 0.3)
        self.assertIn("Moss\\excl.safetensors: 0.800 x 0.33 -> 0.3",
                      format_normalizer_report(plan))

        # 5) blend：排除舍入 1 位 + 合并强度（Normalize 侧）舍入 2 位
        blend_plan = build_normalizer_plan(
            stack, "blend", 0.384, keys, excluded_multipliers=multipliers,
            rounding_normalize="保留2位小数点", rounding_exclude="保留1位小数点",
        )
        blend_by = {item["name"]: item for item in blend_plan["items"]}
        self.assertEqual(blend_by["Moss\\excl.safetensors"]["applied"], 0.3)
        self.assertEqual(blend_plan["applied_target_weight"], 0.38)
        blend_report = format_normalizer_report(blend_plan)
        self.assertIn("Strength Rounding (Normalizing LoRAs): 保留2位小数点", blend_report)
        self.assertIn("Strength Rounding (Excluded LoRAs): 保留1位小数点", blend_report)
        self.assertIn("[excluded] Moss\\excl.safetensors: 0.800 x 0.33 -> 0.3", blend_report)
        self.assertIn("blended result applied at strength: 0.38", blend_report)

    def test_resolve_min_strength_map_defaults_and_clamps(self):
        self.assertEqual(DEFAULT_MIN_STRENGTH_MAP, 0.0)
        self.assertEqual(resolve_min_strength_map(None), 0.0)
        self.assertEqual(resolve_min_strength_map(""), 0.0)
        self.assertEqual(resolve_min_strength_map("bogus"), 0.0)
        self.assertEqual(resolve_min_strength_map("nan"), 0.0)
        self.assertEqual(resolve_min_strength_map(-1), 0.0)
        self.assertEqual(resolve_min_strength_map("0.05"), 0.05)
        self.assertEqual(resolve_min_strength_map(99), 10.0)

    def test_min_strength_map_disabled_zero_matches_target_normalization(self):
        stack = [("Moss\\a.safetensors", 0.2, 1.0), ("Moss\\b.safetensors", 0.4, 1.0)]
        plan = build_normalizer_plan(stack, "normalize", 1.0, ())
        self.assertFalse(plan["min_strength_map_active"])
        self.assertEqual(plan["min_strength_map"], 0.0)
        self.assertEqual(plan["normalization_basis"], "target_weight")
        self.assertAlmostEqual(plan["factor"], 1.0 / 0.6)
        self.assertAlmostEqual(plan["items"][0]["applied"], 0.2 / 0.6)
        self.assertAlmostEqual(plan["items"][1]["applied"], 0.4 / 0.6)

    def test_min_strength_map_user_example_and_priority_over_target(self):
        stack = [
            ("Moss\\cinevivid_mossV1.safetensors", 0.2, 1.0),
            ("Moss\\cinematic_fantasy_moss_v3.safetensors", 0.4, 1.0),
        ]
        plan = build_normalizer_plan(stack, "normalize", 6.0, (), min_strength_map=0.05)
        self.assertTrue(plan["min_strength_map_active"])
        self.assertEqual(plan["min_strength_map"], 0.05)
        self.assertEqual(plan["normalization_basis"], "min_strength_map")
        self.assertAlmostEqual(plan["min_source_strength"], 0.2)
        self.assertAlmostEqual(plan["factor"], 0.25)
        by_name = {item["name"]: item for item in plan["items"]}
        self.assertAlmostEqual(by_name["Moss\\cinevivid_mossV1.safetensors"]["applied"], 0.05)
        self.assertAlmostEqual(by_name["Moss\\cinematic_fantasy_moss_v3.safetensors"]["applied"], 0.1)
        self.assertAlmostEqual(plan["applied_total"], 0.15)
        # 优先级高于 target_weight：target 6.0 / 8.0 / 0.5 结果完全一致
        for other_target in (8.0, 0.5):
            other = build_normalizer_plan(stack, "normalize", other_target, (), min_strength_map=0.05)
            self.assertEqual([i["applied"] for i in other["items"]],
                             [i["applied"] for i in plan["items"]])
        report = format_normalizer_report(plan)
        lines = report.splitlines()
        i_map = next(i for i, line in enumerate(lines) if line.startswith("Min Strength Mapping:"))
        i_target = next(i for i, line in enumerate(lines) if line.startswith("Target Total Weight:"))
        self.assertLess(i_map, i_target)
        self.assertIn("Min Strength Mapping: 0.05", report)
        self.assertIn("Mapped Minimum Source Strength: 0.2000", report)
        self.assertIn("Minimum Map Factor: 0.2500", report)
        self.assertIn("0.200 -> 0.050", report)
        self.assertIn("0.400 -> 0.100", report)
        self.assertIn("Applied Total (min-mapped): 0.1500", report)
        self.assertNotIn("Normalization Factor:", report)

    def test_min_strength_map_only_affects_normalize_lora_not_excluded_or_blend(self):
        stack = [
            ("Moss\\a.safetensors", 0.2, 1.0),
            ("Moss\\b.safetensors", 0.4, 1.0),
            ("Moss\\excl.safetensors", 0.8, 1.0),
        ]
        keys, _, multipliers, _ = resolve_exclude_plan(
            [(1, "Moss\\excl.safetensors", 0.33)], stack=stack
        )
        plan = build_normalizer_plan(
            stack, "normalize", 6.0, keys, excluded_multipliers=multipliers,
            min_strength_map=0.05,
        )
        by_name = {item["name"]: item for item in plan["items"]}
        self.assertAlmostEqual(by_name["Moss\\a.safetensors"]["applied"], 0.05)
        self.assertAlmostEqual(by_name["Moss\\b.safetensors"]["applied"], 0.1)
        # 排除行不受最低值映射影响（仍 0.8 × 0.33 = 0.264）
        self.assertAlmostEqual(by_name["Moss\\excl.safetensors"]["applied"], 0.264)
        self.assertAlmostEqual(plan["applied_total"], 0.15)
        self.assertAlmostEqual(plan["excluded_final_total"], 0.264)

        # blend 模式不应用 min map（合并比例与 target 不变）
        blend_plan = build_normalizer_plan(
            stack, "blend", 0.8, keys, excluded_multipliers=multipliers,
            min_strength_map=0.05,
        )
        self.assertFalse(blend_plan["min_strength_map_active"])
        self.assertEqual(blend_plan["normalization_basis"], "target_weight")
        self.assertAlmostEqual(blend_plan["blend_rows"][0][1], 1.0 / 3.0)
        self.assertAlmostEqual(blend_plan["blend_rows"][1][1], 2.0 / 3.0)
        self.assertAlmostEqual(blend_plan["applied_target_weight"], 0.8)

    def test_min_strength_map_with_normalize_rounding(self):
        stack = [
            ("Moss\\a.safetensors", 0.2, 1.0),
            ("Moss\\b.safetensors", 0.3, 1.0),
            ("Moss\\c.safetensors", 0.4, 1.0),
        ]
        plan = build_normalizer_plan(
            stack, "normalize", 6.0, (),
            rounding_normalize="保留2位小数点", min_strength_map=0.05,
        )
        # factor 0.25 -> 0.05 / 0.075(->0.08) / 0.1
        self.assertEqual([i["applied"] for i in plan["items"]], [0.05, 0.08, 0.1])
        self.assertAlmostEqual(plan["applied_total"], 0.23)
        report = format_normalizer_report(plan)
        self.assertIn("Applied Total (min-mapped, rounded): 0.2300", report)
        self.assertIn("0.300 -> 0.08", report)

    def test_min_strength_map_zero_strength_stack_falls_back_safely(self):
        stack = [("Moss\\zero.safetensors", 0.0, 1.0)]
        plan = build_normalizer_plan(stack, "normalize", 1.0, (), min_strength_map=0.05)
        self.assertFalse(plan["min_strength_map_active"])
        self.assertIsNone(plan["min_source_strength"])
        self.assertTrue(any("min strength mapping ignored" in w for w in plan["warnings"]))

    def test_report_mentions_target_factor_and_excluded_rows(self):
        keys, _, _ = resolve_exclusions([self.accel], stack=self.stack)
        plan = build_normalizer_plan(self.stack, "normalize", 2.0, keys)
        report = format_normalizer_report(plan, ["Moss\\missing.safetensors"])
        self.assertIn("NORMALIZE MODE", report)
        self.assertIn("Target Total Weight: 2.00", report)
        self.assertIn("Excluded (applied separately, final = Power Loader strength x multiplier):", report)
        self.assertIn("[excluded]", report)
        self.assertIn("Moss\\missing.safetensors", report)
        self.assertIn("Moss\\accel_4step.safetensors: 1.000 x 1.00 -> 1.000", report)
        self.assertIn("Excluded Final Total: 1.000", report)

    def test_excluded_strength_multiplier_scales_final_model_strength(self):
        # 用户示例：Power Loader 里 0.8 的排除 LoRA，该行倍率调到 0.5 -> 最终 0.4。
        stack = [("Moss\\a.safetensors", 0.8, 1.0), ("Moss\\b.safetensors", 0.2, 1.0)]
        keys, names, multipliers, unknown = resolve_exclude_plan(
            [(1, "Moss\\a.safetensors", 0.5)], stack=stack
        )
        self.assertEqual(names, ["Moss\\a.safetensors"])
        self.assertEqual(unknown, [])
        self.assertEqual(multipliers[keys[0]], 0.5)

        plan = build_normalizer_plan(stack, "normalize", 1.0, keys,
                                     excluded_multipliers=multipliers)
        by_name = {item["name"]: item for item in plan["items"]}
        self.assertEqual(by_name["Moss\\a.safetensors"]["multiplier"], 0.5)
        self.assertAlmostEqual(by_name["Moss\\a.safetensors"]["applied"], 0.4)
        self.assertAlmostEqual(plan["excluded_final_total"], 0.4)
        self.assertAlmostEqual(plan["original_total"], 0.2)
        self.assertAlmostEqual(plan["factor"], 5.0)
        self.assertAlmostEqual(by_name["Moss\\b.safetensors"]["applied"], 1.0)
        report = format_normalizer_report(plan)
        self.assertIn("Moss\\a.safetensors: 0.800 x 0.50 -> 0.400", report)
        self.assertIn("[excluded] Moss\\a.safetensors: 0.800 x 0.50 -> 0.400", report)
        self.assertIn("Excluded Final Total: 0.400", report)

        blend_plan = build_normalizer_plan(stack, "blend", 0.5, keys,
                                           excluded_multipliers=multipliers)
        blend_by = {item["name"]: item for item in blend_plan["items"]}
        self.assertAlmostEqual(blend_by["Moss\\a.safetensors"]["applied"], 0.4)
        self.assertEqual(blend_plan["blend_rows"], [("Moss\\b.safetensors", 1.0)])
        self.assertIn("Moss\\a.safetensors: 0.800 x 0.50 -> 0.400",
                      format_normalizer_report(blend_plan))

        zero_plan = build_normalizer_plan(stack, "normalize", 1.0, keys,
                                          excluded_multipliers={keys[0]: 0.0})
        zero_by = {item["name"]: item for item in zero_plan["items"]}
        self.assertEqual(zero_by["Moss\\a.safetensors"]["applied"], 0.0)
        self.assertEqual(zero_plan["excluded_final_total"], 0.0)

    def test_resolve_exclude_plan_duplicate_rows_keep_first_multiplier(self):
        keys, names, multipliers, unknown = resolve_exclude_plan(
            [(1, "moss/accel_4step.safetensors", 0.5),
             (2, "Moss\\ACCEL_4STEP.safetensors", 2.0),
             (3, "Moss\\missing.safetensors", 0.5)],
            stack=self.stack,
        )
        self.assertEqual(names, [self.accel])
        self.assertEqual(len(keys), 1)
        self.assertEqual(multipliers[keys[0]], 0.5)
        self.assertEqual(unknown, ["Moss\\missing.safetensors"])

    def test_report_header_counts_above_target_lines(self):
        keys, _, _ = resolve_exclusions([self.accel], stack=self.stack)
        plan = build_normalizer_plan(self.stack, "normalize", 2.0, keys)
        self.assertEqual(plan["total_count"], 3)
        self.assertEqual(plan["included_count"], 2)
        self.assertEqual(plan["excluded_count"], 1)
        report = format_normalizer_report(plan)
        lines = report.splitlines()
        i_total = lines.index("Total LoRAs: 3")
        i_included = lines.index("Normalizing LoRAs: 2")
        i_excluded = lines.index("Excluded LoRAs: 1")
        i_target = next(i for i, line in enumerate(lines) if line.startswith("Target Total Weight:"))
        self.assertLess(i_total, i_target)
        self.assertLess(i_included, i_target)
        self.assertLess(i_excluded, i_target)
        self.assertEqual(lines[i_total + 1], "Normalizing LoRAs: 2")
        self.assertEqual(lines[i_included + 1], "Excluded LoRAs: 1")

        blend_plan = build_normalizer_plan(self.stack, "blend", 2.0, keys)
        blend_report = format_normalizer_report(blend_plan).splitlines()
        j_target = next(i for i, line in enumerate(blend_report) if line.startswith("Target Weight:"))
        self.assertEqual(blend_report[j_target - 3:j_target],
                         ["Total LoRAs: 3", "Normalizing LoRAs: 2", "Excluded LoRAs: 1"])

    def test_xy_normalizer_config_extraction_and_user_sweep_examples(self):
        figz = "Moss\\figz_style-Moss.safetensors"
        cine = "Moss\\cinevivid_mossV1.safetensors"
        anchor = "Moss\\anchor_style.safetensors"
        prompt = {
            "1553": {"class_type": "Power Lora Loader 💬ED (LORA_STACK)", "inputs": {}},
            "1596": {
                "class_type": "LoRA Weight Normalizer 💬ED",
                "inputs": {
                    "lora_pipe": ["1553", 1],
                    "mode": "normalize",
                    "min_strength_map": 0.2,
                    "target_weight": 5.0,
                    "rounding_normalize": "关闭",
                    "rounding_exclude": "关闭",
                    "exclude_count": 1,
                    "exclude_lora_1": figz,
                    "exclude_lora_1_toggle": True,
                    "exclude_lora_1_strength": 0.5,
                },
            },
        }
        cfg = extract_normalizer_config(prompt)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["source_node"], "1596")
        self.assertEqual(cfg["mode"], "normalize")
        self.assertEqual(cfg["min_strength_map"], 0.2)
        self.assertEqual(cfg["target_weight"], 5.0)
        self.assertEqual(cfg["rounding_normalize"], "关闭")
        self.assertEqual(cfg["rounding_exclude"], "关闭")
        self.assertEqual(cfg["exclude_rows"], [(1, figz, 0.5)])
        self.assertIsNone(extract_normalizer_config({}))

        base_stack = [(figz, 0.8, 1.0), (cine, 0.4, 1.0), (anchor, 0.4, 1.0)]
        bound = bind_normalizer_config(
            cfg, stack=base_stack, available_loras=[row[0] for row in base_stack]
        )
        self.assertEqual(bound["excluded_names"], [figz])
        self.assertEqual(bound["excluded_multipliers"], {self._key(figz): 0.5})

        # 排除 LoRA 扫描：0.2~0.8，倍率 0.5 -> 0.1 / 0.4
        cell_s = [(figz, 0.2, 1.0), (cine, 0.4, 1.0), (anchor, 0.4, 1.0)]
        cell_e = [(figz, 0.8, 1.0), (cine, 0.6, 1.0), (anchor, 0.4, 1.0)]
        plan_s = build_cell_normalizer_plan(cell_s, bound)
        plan_e = build_cell_normalizer_plan(cell_e, bound)
        eff_s = {name: model for name, model, _clip in normalized_cell_stack(cell_s, plan_s)}
        eff_e = {name: model for name, model, _clip in normalized_cell_stack(cell_e, plan_e)}
        self.assertAlmostEqual(eff_s[figz], 0.1)
        self.assertAlmostEqual(eff_e[figz], 0.4)
        # Normalize LoRA：最小 0.4 映射到 0.2 -> factor 0.5；0.4->0.2、0.6->0.3
        self.assertAlmostEqual(eff_s[cine], 0.2)
        self.assertAlmostEqual(eff_e[cine], 0.3)
        self.assertAlmostEqual(eff_s[anchor], 0.2)
        self.assertAlmostEqual(plan_s["min_source_strength"], 0.4)
        self.assertAlmostEqual(plan_s["factor"], 0.5)
        self.assertAlmostEqual(plan_e["factor"], 0.5)
        # CLIP strengths stay untouched from the cell stack
        self.assertTrue(all(clip == 1.0 for _n, _m, clip in normalized_cell_stack(cell_s, plan_s)))

        # legacy single rounding in prompt is mapped to the split pair
        legacy_prompt = {
            "9": {"class_type": "LoRA Weight Normalizer 💬ED", "inputs": {
                "mode": "normalize", "rounding": "保留2位小数点（含排除）",
                "target_weight": 3.0, "exclude_count": 0,
            }},
        }
        legacy_cfg = extract_normalizer_config(legacy_prompt)
        self.assertEqual(legacy_cfg["rounding_normalize"], "保留2位小数点")
        self.assertEqual(legacy_cfg["rounding_exclude"], "保留2位小数点")
        self.assertEqual(legacy_cfg["min_strength_map"], 0.0)

    @staticmethod
    def _key(name):
        return str(name).replace("/", "\\").casefold()

    def test_xy_sweep_and_plot_nodes_expose_apply_normalizer_before_batch_count(self):
        try:
            from efficiency_nodes_ED import EDLoraSweep
            from xy_legacy_ed import LegacyXYLoraPlotED
            from xy_lora_ed import EDLoraPipe
        except ImportError as exc:  # pragma: no cover
            self.skipTest(f"ComfyUI modules unavailable: {exc}")
        sweep_types = EDLoraSweep.INPUT_TYPES()
        self.assertEqual(list(sweep_types["required"]),
                         ["lora_pipe", "apply_normalizer", "batch_count", "lora_count", "axis"])
        self.assertEqual(sweep_types["required"]["apply_normalizer"][0], "BOOLEAN")
        self.assertFalse(sweep_types["required"]["apply_normalizer"][1]["default"])
        self.assertIn("prompt", sweep_types["hidden"])
        plot_types = LegacyXYLoraPlotED.INPUT_TYPES()
        self.assertEqual(list(plot_types["required"]),
                         ["apply_normalizer", "batch_count", "lora_count", "axis"])
        self.assertEqual(plot_types["required"]["apply_normalizer"][0], "BOOLEAN")
        self.assertFalse(plot_types["required"]["apply_normalizer"][1]["default"])
        self.assertIn("prompt", plot_types["hidden"])

        # Sweep plan attaches bound normalizer config only when enabled.
        figz = "Moss\\figz_style-Moss.safetensors"
        cine = "Moss\\cinevivid_mossV1.safetensors"
        anchor = "Moss\\anchor_style.safetensors"
        pipe = EDLoraPipe(object(), object(), object(), object(), [
            (figz, 0.8, 1.0), (cine, 0.4, 1.0), (anchor, 0.4, 1.0),
        ])
        prompt = {"1596": {"class_type": "LoRA Weight Normalizer 💬ED", "inputs": {
            "mode": "normalize", "min_strength_map": 0.2, "target_weight": 5.0,
            "rounding_normalize": "关闭", "rounding_exclude": "关闭",
            "exclude_count": 1, "exclude_lora_1": figz,
            "exclude_lora_1_toggle": True, "exclude_lora_1_strength": 0.5,
        }}}
        row_kwargs = {
            "scan_lora_name_1": figz, "scan_lora_1_toggle": True,
            "scan_lora_first_strength_1": 0.2, "scan_lora_last_strength_1": 0.8,
            "scan_lora_clip_first_strength_1": 1.0, "scan_lora_clip_last_strength_1": 1.0,
        }
        sweep = EDLoraSweep()
        _, plan_on, _axis, _names = sweep.build_plan(
            pipe, apply_normalizer=True, batch_count=2, lora_count=1,
            axis="X Model", prompt=prompt, **row_kwargs,
        )
        self.assertIsNotNone(plan_on.normalizer_config)
        self.assertEqual(plan_on.normalizer_config["excluded_names"], [figz])
        cells = plan_on.stack_for_value(plan_on.axis_values()[0].value)
        self.assertAlmostEqual(cells[0][1], 0.2)
        eff = {n: m for n, m, _c in normalized_cell_stack(
            plan_on.stack_for_value(plan_on.axis_values()[0].value),
            build_cell_normalizer_plan(
                plan_on.stack_for_value(plan_on.axis_values()[0].value),
                plan_on.normalizer_config,
            ),
        )}
        self.assertAlmostEqual(eff[figz], 0.1)

        _, plan_off, _axis_off, _names_off = sweep.build_plan(
            pipe, apply_normalizer=False, batch_count=2, lora_count=1,
            axis="X Model", prompt=prompt, **row_kwargs,
        )
        self.assertIsNone(getattr(plan_off, "normalizer_config", None))

    def test_node_contract(self):
        try:
            from efficiency_nodes_ED import LoRAWeightNormalizerED, NODE_CLASS_MAPPINGS
        except ImportError as exc:  # pragma: no cover - requires ComfyUI modules
            self.skipTest(f"ComfyUI modules unavailable: {exc}")
        self.assertIs(NODE_CLASS_MAPPINGS.get("LoRA Weight Normalizer 💬ED"), LoRAWeightNormalizerED)
        types = LoRAWeightNormalizerED.INPUT_TYPES()
        self.assertEqual(list(types["required"]),
                         ["lora_pipe", "mode", "min_strength_map", "target_weight",
                          "rounding_normalize", "rounding_exclude", "exclude_count"])
        self.assertEqual(types["required"]["lora_pipe"][0], "ED_LORA_PIPE")
        self.assertEqual(types["required"]["mode"][0], ["normalize", "blend"])
        self.assertEqual(types["required"]["min_strength_map"][0], "FLOAT")
        self.assertEqual(types["required"]["min_strength_map"][1]["default"], 0.0)
        self.assertEqual(types["required"]["min_strength_map"][1]["min"], 0.0)
        for rounding_key in ("rounding_normalize", "rounding_exclude"):
            self.assertEqual(types["required"][rounding_key][0],
                             ["关闭", "保留1位小数点", "保留2位小数点"])
            self.assertEqual(types["required"][rounding_key][1]["default"], "关闭")
        self.assertEqual(LoRAWeightNormalizerED.RETURN_TYPES,
                         ("MODEL", "STRING", "ED_LORA_PIPE"))
        self.assertEqual(LoRAWeightNormalizerED.RETURN_NAMES,
                         ("MODEL", "INFO", "LORA_PIPE"))
        self.assertIn("my_unique_id", types["hidden"])
        # optional wildcard accepts dynamically submitted exclude_lora_N rows
        self.assertIn("exclude_lora_7", types["optional"])
        self.assertIn("exclude_lora_7_toggle", types["optional"])
        self.assertIn("exclude_lora_7_strength", types["optional"])

    def test_normalizer_pipe_stack_and_locks_helpers(self):
        from ed_lora_normalizer import normalizer_pipe_stack, normalizer_pipe_locks
        plan = build_normalizer_plan(
            self.stack, mode="normalize", target_weight=5.0,
            excluded_keys={ "moss\\accel_4step.safetensors" },
            rounding_normalize="关闭", rounding_exclude="关闭",
            excluded_multipliers={"moss\\accel_4step.safetensors": 0.5},
        )
        pipe_stack = normalizer_pipe_stack(plan, self.stack)
        self.assertEqual(pipe_stack, [
            ("Moss\\accel_4step.safetensors", 0.5, 1.0),  # 1.0 x 0.5
            ("Moss\\style_a.safetensors", 3.0, 1.0),      # 0.6 / 1.0 * 5.0
            ("Moss\\style_b.safetensors", 2.0, 1.0),      # 0.4 / 1.0 * 5.0
        ])
        locks = normalizer_pipe_locks(plan, source_node="1596")
        self.assertEqual(locks["source_node"], "1596")
        self.assertEqual(locks["mode"], "normalize")
        self.assertEqual(locks["excluded_keys"], ["moss\\accel_4step.safetensors"])
        self.assertEqual(locks["excluded_names"], ["Moss\\accel_4step.safetensors"])
        self.assertEqual(locks["excluded_strengths"],
                         {"moss\\accel_4step.safetensors": 0.5})
        self.assertEqual(locks["source_strengths"], {
            "moss\\accel_4step.safetensors": 1.0,
            "moss\\style_a.safetensors": 0.6,
            "moss\\style_b.safetensors": 0.4,
        })

        # blend mode: included rows are merged into the blended LoRA, so the
        # emitted pipe only carries the fixed excluded rows.
        blend_plan = build_normalizer_plan(
            self.stack, mode="blend", target_weight=1.0,
            excluded_keys={"moss\\accel_4step.safetensors"},
            excluded_multipliers={"moss\\accel_4step.safetensors": 0.5},
        )
        self.assertEqual(normalizer_pipe_stack(blend_plan, self.stack), [
            ("Moss\\accel_4step.safetensors", 0.5, 1.0),
        ])
        blend_locks = normalizer_pipe_locks(blend_plan)
        self.assertEqual(blend_locks["mode"], "blend")
        self.assertIsNone(blend_locks["source_node"])

    def test_normalizer_node_emits_pipe_with_locks(self):
        try:
            from efficiency_nodes_ED import LoRAWeightNormalizerED
            from xy_lora_ed import EDLoraPipe
        except ImportError as exc:  # pragma: no cover - requires ComfyUI modules
            self.skipTest(f"ComfyUI modules unavailable: {exc}")
        node = LoRAWeightNormalizerED()
        node._apply_one = lambda model, name, strength: f"{model}+{name}:{strength}"
        pipe = EDLoraPipe("BASE", "CLIP", "M", "C", self.stack,
                          available_loras=[row[0] for row in self.stack])
        applied = []
        def fake_apply(model, name, strength):
            applied.append((name, strength))
            return "MODEL+" + name
        node._apply_one = fake_apply
        model_out, report, new_pipe = node.apply_normalized(
            pipe, mode="normalize", min_strength_map=0.0, target_weight=5.0,
            rounding_normalize="关闭", rounding_exclude="关闭", exclude_count=1,
            exclude_lora_1="Moss\\accel_4step.safetensors",
            exclude_lora_1_toggle=True, exclude_lora_1_strength=0.5,
            my_unique_id="1596",
        )
        self.assertTrue(model_out.startswith("MODEL+"))
        self.assertIn("=== NORMALIZE MODE ===", report)
        self.assertIsInstance(new_pipe, EDLoraPipe)
        self.assertIs(new_pipe.base_model, pipe.base_model)
        self.assertEqual(new_pipe.stack, [
            ("Moss\\accel_4step.safetensors", 0.5, 1.0),
            ("Moss\\style_a.safetensors", 3.0, 1.0),
            ("Moss\\style_b.safetensors", 2.0, 1.0),
        ])
        self.assertEqual(applied, [
            ("Moss\\accel_4step.safetensors", 0.5),
            ("Moss\\style_a.safetensors", 3.0),
            ("Moss\\style_b.safetensors", 2.0),
        ])
        self.assertEqual(new_pipe.ed_locks["source_node"], "1596")
        self.assertEqual(new_pipe.ed_locks["excluded_keys"],
                         ["moss\\accel_4step.safetensors"])
        # 预归一化原强度随锁元数据传给下游 Selector 的 apply_normalizer。
        self.assertEqual(new_pipe.ed_locks["source_strengths"], {
            "moss\\accel_4step.safetensors": 1.0,
            "moss\\style_a.safetensors": 0.6,
            "moss\\style_b.safetensors": 0.4,
        })


if __name__ == "__main__":
    unittest.main()
