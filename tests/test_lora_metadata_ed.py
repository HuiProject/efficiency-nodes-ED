import os
import tempfile
import types
import unittest

from PIL import Image

from ed_lora_metadata import (
    ED_ALL_KEY, ED_INFO_KEY, ED_SEED_KEY, ED_SELECTED_KEY,
    build_metadata, format_lora_lines, format_strength, parameters_lora_rows,
    pipe_lora_rows, prompt_lora_rows, prompt_seed, read_metadata_from_info,
    resolve_image_metadata, seed_from_parameters, selected_from_info_text,
    synthesize_image_info,
)
from xy_lora_ed import EDLoraPipe


class TestEDLoraMetadataPure(unittest.TestCase):
    def test_format_strength_trims_zeros(self):
        self.assertEqual(format_strength(1.0), "1")
        self.assertEqual(format_strength(0.5), "0.5")
        self.assertEqual(format_strength(0.125), "0.125")
        self.assertEqual(format_strength(0.0), "0")
        self.assertEqual(format_strength(2.5), "2.5")
        self.assertEqual(format_strength(1.23456), "1.2346")
        self.assertEqual(format_strength("bad"), "bad")

    def test_pipe_rows_and_lines(self):
        pipe = EDLoraPipe("B", "C", "M", "C", [
            ("Moss\\a.safetensors", 0.5, 0.0),
            ("Moss\\b.safetensors", 1.0, 0.0),
        ])
        self.assertEqual(pipe_lora_rows(pipe),
                         [("Moss\\a.safetensors", 0.5), ("Moss\\b.safetensors", 1.0)])
        self.assertEqual(format_lora_lines(pipe_lora_rows(pipe)),
                         ["Moss\\a.safetensors: 0.5", "Moss\\b.safetensors: 1"])
        self.assertEqual(pipe_lora_rows(None), [])
        self.assertEqual(pipe_lora_rows({"stack": [("X", "0.25", 0.0)]}),
                         [("X", 0.25)])

    def test_build_metadata_all_fields(self):
        pipe = EDLoraPipe("B", "C", "M", "C", [
            ("Moss\\a.safetensors", 0.5, 0.0),
            ("Moss\\b.safetensors", 1.0, 0.0),
        ])
        chunks, has_meta = build_metadata(
            seed=364974507,
            selected_loras="Moss\\a.safetensors: 0.5\n",
            lora_pipe=pipe,
            info="=== NORMALIZE MODE ===\nTotal LoRAs: 2",
            width=1024, height=768,
        )
        self.assertTrue(has_meta)
        self.assertEqual(chunks[ED_SEED_KEY], "364974507")
        self.assertEqual(chunks[ED_SELECTED_KEY], "Moss\\a.safetensors: 0.5")
        self.assertEqual(chunks[ED_ALL_KEY],
                         "Moss\\a.safetensors: 0.5\nMoss\\b.safetensors: 1")
        self.assertEqual(chunks[ED_INFO_KEY],
                         "=== NORMALIZE MODE ===\nTotal LoRAs: 2")
        params = chunks["parameters"]
        self.assertIn("Selected LoRAs:", params)
        self.assertIn("All LoRAs:", params)
        self.assertIn("LoRA Info:", params)
        self.assertIn("Seed: 364974507", params)
        self.assertIn("Size: 1024x768", params)
        # settings line last, A1111 style
        last_line = params.splitlines()[-1]
        self.assertTrue(last_line.startswith("Steps: 0, Sampler: N/A"))
        self.assertIn("Seed: 364974507", last_line)

    def test_build_metadata_seed_only_and_empty(self):
        chunks, has_meta = build_metadata(seed=42)
        self.assertTrue(has_meta)
        self.assertEqual(chunks, {
            ED_SEED_KEY: "42",
            "parameters": ("Steps: 0, Sampler: N/A, CFG scale: 1.0, Seed: 42, "
                           "Size: 0x0, Model: Efficiency Nodes ED, Version: ComfyUI"),
        })
        self.assertEqual(build_metadata(), ({}, False))
        self.assertEqual(build_metadata(seed=-1, selected_loras="  \n ", info=""), ({}, False))

    def test_build_metadata_without_seed_omits_ed_seed_but_writes_parameters(self):
        chunks, has_meta = build_metadata(selected_loras="Moss\\a.safetensors: 0.5")
        self.assertTrue(has_meta)
        self.assertNotIn(ED_SEED_KEY, chunks)
        self.assertIn("Seed: 0", chunks["parameters"])
        self.assertEqual(read_metadata_from_info(chunks)["seed"], 0)

    def test_read_metadata_from_info_and_parameters_seed_fallback(self):
        meta = read_metadata_from_info({
            ED_SEED_KEY: "123",
            ED_SELECTED_KEY: "A: 0.5",
            ED_ALL_KEY: "A: 0.5\nB: 1",
            ED_INFO_KEY: "info",
        })
        self.assertEqual(meta, {
            "seed": 123,
            "selected_loras": "A: 0.5",
            "all_loras": "A: 0.5\nB: 1",
            "lora_info": "info",
        })
        # No ed_seed -> read Seed from A1111 parameters (Image Saver / A1111 images).
        self.assertEqual(seed_from_parameters(
            "prompt\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 987654, Size: 512x512"
        ), 987654)
        self.assertEqual(read_metadata_from_info({
            "parameters": "p\nSteps: 20, Seed: 555, Size: 64x64",
        }), {
            "seed": 555, "selected_loras": "", "all_loras": "", "lora_info": "",
        })
        self.assertEqual(read_metadata_from_info({}), {
            "seed": -1, "selected_loras": "", "all_loras": "", "lora_info": "",
        })


class TestEDImageMetadataFallbacks(unittest.TestCase):
    def test_selected_from_selector_info_text(self):
        report = (
            "=== LoRA RANDOM SELECTOR ===\n"
            "Seed: 123 (fresh random; input seed=0)\n"
            "Selected (strength overridden by random):\n"
            "  [1] Moss\\figz_style-Moss.safetensors: 0.5 (Model1S~Model1E 0.2~1)\n"
            "  [2] Moss\\cinevivid_mossV1.safetensors: 1.0 (Model2S~Model2E 0.2~1)\n"
            "Preserved Other LoRAs (not randomized): 38\n"
            "  [kept] Moss\\realistic_v1.safetensors: 0.200\n"
        )
        self.assertEqual(selected_from_info_text(report),
                         "Moss\\figz_style-Moss.safetensors: 0.5\n"
                         "Moss\\cinevivid_mossV1.safetensors: 1.0")
        self.assertEqual(selected_from_info_text("no marker"), "")
        self.assertEqual(selected_from_info_text(
            "Selected (strength overridden by random):\nSelected: (none)\n"), "")

    def test_prompt_lora_rows_power_loader_loraloader_and_stacker(self):
        prompt = {
            "1": {"class_type": "Power Lora Loader 💬ED (LORA_STACK)", "inputs": {
                "lora_1": {"on": True, "lora": "Moss\\a.safetensors", "strength": 1.0},
                "lora_2": {"on": False, "lora": "Moss\\off.safetensors", "strength": 0.5},
                "lora_3": {"on": True, "lora": "Moss\\b.safetensors", "strength": 0.4},
            }},
            "2": {"class_type": "LoraLoader", "inputs": {
                "lora_name": "Moss\\c.safetensors", "strength_model": 0.7,
            }},
            "3": {"class_type": "LoRA Stacker 💬ED", "inputs": {
                "lora_name_1": "Moss\\d.safetensors", "lora_strength_1": 0.2,
            }},
        }
        self.assertEqual(prompt_lora_rows(prompt), [
            ("Moss\\a.safetensors", 1.0),
            ("Moss\\b.safetensors", 0.4),
            ("Moss\\c.safetensors", 0.7),
            ("Moss\\d.safetensors", 0.2),
        ])
        self.assertEqual(prompt_lora_rows("not json"), [])
        self.assertEqual(prompt_lora_rows(None), [])

    def test_prompt_seed(self):
        prompt = {"1": {"class_type": "EmptyLatentImage", "inputs": {}},
                  "2": {"class_type": "KSampler (Efficient) 💬ED",
                        "inputs": {"seed": 987654}}}
        self.assertEqual(prompt_seed(prompt), 987654)
        self.assertEqual(prompt_seed({"1": {"class_type": "KSampler",
                                            "inputs": {"noise_seed": "42"}}}), 42)
        self.assertEqual(prompt_seed({"1": {"class_type": "KSampler",
                                            "inputs": {"seed": 0}}}), -1)
        self.assertEqual(prompt_seed(None), -1)

    def test_parameters_lora_tags_and_synthesize(self):
        params = ("masterpiece, <lora:Moss\\a.safetensors:0.6>, "
                  "<lora:Moss\\b:0.3>, <lora:Moss\\a.safetensors:0.9>\n"
                  "Steps: 20, Seed: 12")
        self.assertEqual(parameters_lora_rows(params), [
            ("Moss\\a.safetensors", 0.6), ("Moss\\b", 0.3),
        ])
        summary = synthesize_image_info(
            777, "Moss\\a.safetensors: 0.5", "Moss\\a.safetensors: 0.5\nMoss\\b: 1")
        self.assertEqual(summary, (
            "=== IMAGE LORA INFO ===\n"
            "Seed: 777\n"
            "Selected LoRAs: 1\n"
            "  Moss\\a.safetensors: 0.5\n"
            "All LoRAs: 2\n"
            "  Moss\\a.safetensors: 0.5\n"
            "  Moss\\b: 1"
        ))
        self.assertEqual(synthesize_image_info(-1, "", ""), "")

    def test_resolve_image_metadata_from_prompt_only_image(self):
        import json as _json
        info = {
            "prompt": _json.dumps({
                "4": {"class_type": "Power Lora Loader 💬ED (LORA_STACK)", "inputs": {
                    "lora_1": {"on": True, "lora": "Moss\\a.safetensors", "strength": 0.8},
                    "lora_2": {"on": True, "lora": "Moss\\b.safetensors", "strength": 0.4},
                }},
                "10": {"class_type": "KSampler (Efficient) 💬ED", "inputs": {"seed": 555}},
                "1598": {"class_type": "LoRA Random Selector 💬ED", "inputs": {"selector_info": "ignored"}},
            }),
            "parameters": "p\nSteps: 4, Seed: 555, Size: 64x64",
        }
        meta = resolve_image_metadata(info)
        self.assertEqual(meta["seed"], 555)
        self.assertEqual(meta["selected_loras"], "")
        self.assertEqual(meta["all_loras"],
                         "Moss\\a.safetensors: 0.8\nMoss\\b.safetensors: 0.4")
        self.assertIn("=== IMAGE LORA INFO ===", meta["lora_info"])
        self.assertIn("Seed: 555", meta["lora_info"])

    def test_resolve_image_metadata_selected_recovered_from_info_and_parameters_first(self):
        info = {
            "prompt": __import__("json").dumps({
                "10": {"class_type": "KSampler", "inputs": {"seed": 999}},
            }),
            ED_INFO_KEY: (
                "=== LoRA RANDOM SELECTOR ===\n"
                "Seed: 1 (fresh random; input seed=0)\n"
                "Selected (strength overridden by random):\n"
                "  [1] Moss\\a.safetensors: 0.5 (Model1S~Model1E 0.2~1)\n"
                "Preserved Other LoRAs (not randomized): 1\n"
            ),
            "parameters": "<lora:Moss\\x.safetensors:0.2>\nSteps: 4, Seed: 321",
        }
        meta = resolve_image_metadata(info)
        # A1111 parameters Seed wins over prompt sampler seed
        self.assertEqual(meta["seed"], 321)
        self.assertEqual(meta["selected_loras"], "Moss\\a.safetensors: 0.5")
        # all_loras falls back to parameters <lora:...> tags
        self.assertEqual(meta["all_loras"], "Moss\\x.safetensors: 0.2")
        # raw INFO text is preserved as-is
        self.assertIn("Selected (strength overridden by random):", meta["lora_info"])

    def test_resolve_image_metadata_prefers_ed_chunks(self):
        meta = resolve_image_metadata({
            ED_SEED_KEY: "42", ED_SELECTED_KEY: "A: 0.5",
            ED_ALL_KEY: "A: 0.5\nB: 1", ED_INFO_KEY: "RAW INFO",
            "parameters": "Seed: 999",
        })
        self.assertEqual(meta, {
            "seed": 42, "selected_loras": "A: 0.5",
            "all_loras": "A: 0.5\nB: 1", "lora_info": "RAW INFO",
        })
        self.assertEqual(resolve_image_metadata({}), {
            "seed": -1, "selected_loras": "", "all_loras": "", "lora_info": "",
        })


class TestEDImageMetadataNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import efficiency_nodes_ED as module
        except ImportError as exc:  # pragma: no cover - requires ComfyUI modules
            raise unittest.SkipTest(f"ComfyUI modules unavailable: {exc}")
        cls.module = module

    def _fake_server(self):
        return types.SimpleNamespace(send_sync=lambda *args, **kwargs: None)

    def test_save_image_ed_contract_and_metadata_round_trip(self):
        import torch
        cls = self.module.SaveImage_ED
        self.assertEqual(cls.INPUT_TYPES()["required"], {})
        self.assertEqual(cls.RETURN_TYPES, ("IMAGE",))
        self.assertEqual(cls.RETURN_NAMES, ("IMAGE",))
        self.assertTrue(cls.OUTPUT_NODE)
        types_map = cls.INPUT_TYPES()
        opts = types_map["optional"]
        self.assertIn("used_seed", opts)
        self.assertNotIn("seed", opts)
        self.assertEqual(opts["used_seed"][0], "STRING")
        self.assertEqual(opts["used_seed"][1]["default"], "-1")
        self.assertIn("lora_pipe", opts)
        self.assertIn("selected_loras", opts)
        self.assertTrue(opts["selected_loras"][1].get("forceInput"))
        self.assertIn("info", opts)
        self.assertTrue(opts["info"][1].get("forceInput"))
        # widget order must keep filename_prefix first for old saved workflows
        widget_names = [k for k, v in opts.items()
                        if len(v) > 1 and isinstance(v[1], dict)
                        and not v[1].get("forceInput")
                        and v[0] in ("STRING", "INT", "FLOAT", "BOOLEAN")]
        self.assertEqual(widget_names, ["filename_prefix", "used_seed", "output_folder"])
        self.assertNotIn("seed", opts)

        import ed_civitai_metadata as civitai_module
        node = cls()
        old_server = getattr(self.module.PromptServer, "instance", None)
        self.module.PromptServer.instance = self._fake_server()
        old_model_hash = civitai_module.model_hash_for_name
        old_lora_hashes = civitai_module.lora_hashes_for_rows
        civitai_module.model_hash_for_name = lambda name: "ABCDEF123456" if name else ""
        civitai_module.lora_hashes_for_rows = lambda rows: [
            (str(row[0]).replace("\\", "/").split("/")[-1].rsplit(".", 1)[0],
             f"00000000000{index}"[:12].upper())
            for index, row in enumerate(rows or [], start=1)
        ]
        try:
            pipe = EDLoraPipe("B", "C", "M", "C", [
                ("Moss\\figz_style-Moss.safetensors", 0.5, 0.0),
                ("Moss\\cinevivid_mossV1.safetensors", 1.0, 0.0),
            ])
            with tempfile.TemporaryDirectory() as tmp:
                node.output_dir = tmp
                result = node.save_images(
                    image_opt=torch.rand(1, 8, 8, 3),
                    filename_prefix="ed_meta_test",
                    used_seed="364974507",
                    lora_pipe=pipe,
                    selected_loras="Moss\\figz_style-Moss.safetensors: 0.5",
                    info="=== LoRA RANDOM SELECTOR ===",
                    prompt={"1": {"class_type": "Save Image 🔔ED", "inputs": {}}},
                    extra_pnginfo={"workflow": {"nodes": []}},
                    unique_id="99",
                )
                images = result["ui"]["images"]
                self.assertEqual(len(images), 1)
                path = os.path.join(tmp, images[0]["subfolder"], images[0]["filename"])
                self.assertTrue(os.path.exists(path))
                with Image.open(path) as img:
                    info = dict(img.info)
                self.assertEqual(info.get(ED_SEED_KEY), "364974507")
                self.assertEqual(info.get(ED_SELECTED_KEY),
                                 "Moss\\figz_style-Moss.safetensors: 0.5")
                self.assertEqual(info.get(ED_ALL_KEY),
                                 "Moss\\figz_style-Moss.safetensors: 0.5\n"
                                 "Moss\\cinevivid_mossV1.safetensors: 1")
                self.assertIn("=== LoRA RANDOM SELECTOR ===", info.get(ED_INFO_KEY, ""))
                params = info.get("parameters", "")
                self.assertIn("Steps: 0", params)
                self.assertIn("Sampler: Euler", params)
                self.assertIn("Seed: 364974507", params)
                self.assertIn("Size: 8x8", params)
                self.assertIn("Model: Unknown", params)
                self.assertIn('Lora hashes: "figz_style-Moss: 000000000001, cinevivid_mossV1: 000000000002"', params)
                self.assertIn('Hashes: {"LORA:figz_style-Moss":"000000000001","LORA:cinevivid_mossV1":"000000000002"}', params)
                self.assertIn("Negative prompt:", params)
                self.assertIn("prompt", info)
                self.assertIn("workflow", info)
                meta = self.module.read_lora_metadata_from_info(info)
                self.assertEqual(meta["seed"], 364974507)
                self.assertEqual(meta["selected_loras"],
                                 "Moss\\figz_style-Moss.safetensors: 0.5")
                self.assertEqual(meta["all_loras"],
                                 "Moss\\figz_style-Moss.safetensors: 0.5\n"
                                 "Moss\\cinevivid_mossV1.safetensors: 1")

                # Without any metadata inputs the legacy behaviour is kept.
                node2 = cls()
                node2.output_dir = tmp
                result2 = node2.save_images(
                    image_opt=torch.rand(1, 8, 8, 3),
                    filename_prefix="ed_meta_test_plain",
                    used_seed=None,
                    lora_pipe=None,
                    selected_loras=None,
                    info=None,
                    prompt={"1": {"class_type": "Save Image 🔔ED", "inputs": {}}},
                    extra_pnginfo={"workflow": {"nodes": []}},
                    unique_id="100",
                )
                path2 = os.path.join(
                    tmp, result2["ui"]["images"][0]["subfolder"],
                    result2["ui"]["images"][0]["filename"],
                )
                with Image.open(path2) as img:
                    plain_info = dict(img.info)
                for key in (ED_SEED_KEY, ED_SELECTED_KEY, ED_ALL_KEY, ED_INFO_KEY, "parameters"):
                    self.assertNotIn(key, plain_info)
                self.assertIn("prompt", plain_info)
                self.assertIn("workflow", plain_info)
        finally:
            civitai_module.model_hash_for_name = old_model_hash
            civitai_module.lora_hashes_for_rows = old_lora_hashes
            self.module.PromptServer.instance = old_server

    def test_new_load_image_info_ed_contract_and_metadata(self):
        import folder_paths
        from PIL.PngImagePlugin import PngInfo
        mapping = self.module.NODE_CLASS_MAPPINGS
        cls = mapping.get("Load Image with LoRA Info 💬ED")
        self.assertIsNotNone(cls)
        self.assertEqual(cls.RETURN_TYPES,
                         ("IMAGE", "MASK", "STRING", "INT", "STRING", "STRING"))
        self.assertEqual(cls.RETURN_NAMES,
                         ("IMAGE", "MASK", "INFO", "SEED",
                          "SELECTED_LORAS", "ALL_LORAS"))
        self.assertIn("image", cls.INPUT_TYPES()["required"])
        input_dir = folder_paths.get_input_directory()
        os.makedirs(input_dir, exist_ok=True)
        name = f"_tmp_ed_loadinfo_test_{os.getpid()}.png"
        path = os.path.join(input_dir, name)
        img = Image.new("RGB", (8, 8), (64, 64, 64))
        pnginfo = PngInfo()
        pnginfo.add_text(ED_SEED_KEY, "2024")
        pnginfo.add_text(ED_SELECTED_KEY, "Moss\\a.safetensors: 0.5")
        pnginfo.add_text(ED_ALL_KEY, "Moss\\a.safetensors: 0.5\nMoss\\b.safetensors: 1")
        pnginfo.add_text(ED_INFO_KEY, "=== LoRA RANDOM SELECTOR ===\nraw")
        pnginfo.add_text("parameters", "test prompt\nNegative prompt: \nSteps: 4, Seed: 2024")
        img.save(path, pnginfo=pnginfo)
        try:
            output_image, output_mask, info_text, seed, selected, all_rows = cls().load_image_info(name)
            self.assertEqual(output_image.shape[0], 1)
            self.assertEqual(seed, 2024)
            self.assertEqual(selected, "Moss\\a.safetensors: 0.5")
            self.assertEqual(all_rows, "Moss\\a.safetensors: 0.5\nMoss\\b.safetensors: 1")
            self.assertIn("=== LoRA RANDOM SELECTOR ===", info_text)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

        # Parameters-only image (e.g. saved by another tool): INFO synthesized, Seed parsed.
        name2 = f"_tmp_ed_loadinfo_params_test_{os.getpid()}.png"
        path2 = os.path.join(input_dir, name2)
        pnginfo2 = PngInfo()
        pnginfo2.add_text("parameters", (
            "<lora:Moss\\x.safetensors:0.25> a photo\n"
            "Negative prompt: bad\n"
            "Steps: 8, Sampler: Euler, CFG scale: 2, Seed: 333, Size: 32x32"
        ))
        Image.new("RGB", (8, 8), (32, 32, 32)).save(path2, pnginfo=pnginfo2)
        try:
            _img, _mask, info_text2, seed2, selected2, all_rows2 = cls().load_image_info(name2)
            self.assertEqual(seed2, 333)
            self.assertEqual(selected2, "")
            self.assertEqual(all_rows2, "Moss\\x.safetensors: 0.25")
            self.assertIn("=== IMAGE LORA INFO ===", info_text2)
            self.assertIn("Seed: 333", info_text2)
        finally:
            try:
                os.remove(path2)
            except OSError:
                pass

    def test_save_image_ed_output_folder_and_filename_separation(self):
        import torch
        node_cls = self.module.SaveImage_ED
        self.assertEqual(node_cls.resolve_output_target("ComfyUI", ""), ("", "ComfyUI"))
        folder, name = node_cls.resolve_output_target("a/b/c", "")
        self.assertEqual((folder, name), ("a/b", "c"))
        folder, name = node_cls.resolve_output_target("legacy/name", "MOSS/sub")
        self.assertEqual((folder, name), ("MOSS/sub", "name"))
        folder, name = node_cls.resolve_output_target(
            "%date:yyyy-MM-dd%/%date:MM-dd%", "")
        self.assertRegex(folder, r"^\d{4}-\d{2}-\d{2}$")
        self.assertRegex(name, r"^\d{2}-\d{2}$")
        self.assertEqual(self.module.expand_ed_date_tokens("x/%date:yyyy%/%date:MM%/%date:dd%"),
                         __import__("datetime").datetime.now().strftime("x/%Y/%m/%d"))

        node = node_cls()
        old_server = getattr(self.module.PromptServer, "instance", None)
        self.module.PromptServer.instance = self._fake_server()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                node.output_dir = tmp
                input_images = torch.rand(1, 8, 8, 3)
                result = node.save_images(
                    image_opt=input_images,
                    filename_prefix="avatar",
                    output_folder="chars/hero",
                    prompt={"1": {"class_type": "Save Image 🔔ED", "inputs": {}}},
                    unique_id="10",
                )
                # Save Image 🔔ED also outputs the saved IMAGE for downstream nodes.
                self.assertIn("result", result)
                self.assertIs(result["result"][0], input_images)
                image = result["ui"]["images"][0]
                self.assertEqual(image["filename"].split("_")[0], "avatar")
                path = os.path.join(tmp, image["subfolder"], image["filename"])
                self.assertTrue(os.path.exists(path))
                self.assertIn("hero", image["subfolder"].replace("\\", "/"))

                # Legacy saved filename_prefix with slash and empty output_folder keeps old split.
                node2 = node_cls()
                node2.output_dir = tmp
                result2 = node2.save_images(
                    image_opt=torch.rand(1, 8, 8, 3),
                    filename_prefix="legacy/sub/oldname",
                    prompt={"1": {"class_type": "Save Image 🔔ED", "inputs": {}}},
                    unique_id="11",
                )
                image2 = result2["ui"]["images"][0]
                path2 = os.path.join(tmp, image2["subfolder"], image2["filename"])
                self.assertTrue(os.path.exists(path2))
                self.assertIn("legacy", path2.replace("\\", "/"))
                self.assertEqual(image2["filename"].split("_")[0], "oldname")
        finally:
            self.module.PromptServer.instance = old_server

    def test_save_image_auto_civitai_parameters_without_metadata_inputs(self):
        import torch
        node = self.module.SaveImage_ED()
        old_server = getattr(self.module.PromptServer, "instance", None)
        self.module.PromptServer.instance = self._fake_server()
        prompt = {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "a red fox, masterpiece"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry"}},
            "3": {"class_type": "KSampler", "inputs": {
                "seed": 424242, "steps": 20, "cfg": 7.0,
                "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0,
                "positive": ["1", 0], "negative": ["2", 0],
            }},
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                node.output_dir = tmp
                result = node.save_images(
                    image_opt=torch.rand(1, 8, 8, 3),
                    filename_prefix="auto_meta",
                    prompt=prompt,
                    unique_id="20",
                )
                image = result["ui"]["images"][0]
                path = os.path.join(tmp, image["subfolder"], image["filename"])
                with Image.open(path) as img:
                    info = dict(img.info)
                self.assertIn("parameters", info)
                params = info["parameters"]
                self.assertTrue(params.startswith("a red fox, masterpiece\nNegative prompt: blurry"))
                self.assertIn("Steps: 20", params)
                self.assertIn("Sampler: DPM++ 2M Karras", params)
                self.assertIn("Schedule type: karras", params)
                self.assertIn("CFG scale: 7", params)
                self.assertIn("Seed: 424242", params)
                self.assertIn("Size: 8x8", params)
                self.assertIn("Model: Unknown", params)
                for key in (ED_SEED_KEY, ED_SELECTED_KEY, ED_ALL_KEY, ED_INFO_KEY):
                    self.assertNotIn(key, info)
        finally:
            self.module.PromptServer.instance = old_server

    def test_load_image_ed_contract_and_metadata_reader(self):
        import folder_paths
        cls = self.module.LoadImage_ED
        self.assertEqual(cls.RETURN_TYPES,
                         ("IMAGE", "MASK", "STRING", "INT", "STRING", "STRING", "STRING"))
        self.assertEqual(cls.RETURN_NAMES,
                         ("IMAGE", "MASK", "PROMPT_TEXT", "SEED",
                          "SELECTED_LORAS", "ALL_LORAS", "INFO"))
        input_dir = folder_paths.get_input_directory()
        os.makedirs(input_dir, exist_ok=True)
        name = f"_tmp_ed_meta_test_{os.getpid()}.png"
        path = os.path.join(input_dir, name)
        img = Image.new("RGB", (8, 8), (128, 128, 128))
        from PIL.PngImagePlugin import PngInfo
        pnginfo = PngInfo()
        pnginfo.add_text(ED_SEED_KEY, "777")
        pnginfo.add_text(ED_SELECTED_KEY, "Moss\\a.safetensors: 0.4")
        pnginfo.add_text(ED_ALL_KEY, "Moss\\a.safetensors: 0.4\nMoss\\b.safetensors: 1")
        pnginfo.add_text(ED_INFO_KEY, "info text")
        img.save(path, pnginfo=pnginfo)
        try:
            meta = cls.get_lora_metadata(name)
            self.assertEqual(meta, {
                "seed": 777,
                "selected_loras": "Moss\\a.safetensors: 0.4",
                "all_loras": "Moss\\a.safetensors: 0.4\nMoss\\b.safetensors: 1",
                "lora_info": "info text",
            })
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()
