"""ED 安装入口：自检插件必需文件，不修改其他 custom_nodes 或第三方插件。"""
from pathlib import Path

REQUIRED_FILES = (
    "__init__.py",
    "efficiency_nodes_ED.py",
    "server_ED.py",
    "ed_context_contract.py",
    "ed_civitai_metadata.py",
    "ed_lora_metadata.py",
    "ed_lora_normalizer.py",
    "ed_lora_randomizer.py",
    "xy_lora_ed.py",
    "xy_lora_compat.py",
    "xy_inputs_ed.py",
    "xy_plot_ed.py",
    "xy_legacy_ed.py",
    "legacy_compat_ed.py",
    "legacy_pipeline_ed.py",
    "krea2_nag_ed.py",
    "krea2_nag_ed_core.py",
    "krea2_nag_math_ed.py",
    "core/tsc_utils.py",
    "js",
)


def main() -> int:
    root = Path(__file__).resolve().parent
    missing = [name for name in REQUIRED_FILES if not (root / name).exists()]
    if missing:
        print("[ED-INSTALL] 缺少 ED 自带文件:\n" + "\n".join(missing))
        return 1
    print("[ED-INSTALL] 独立模式就绪：仅使用 efficiency-nodes-ED 自身文件。")
    print("[ED-INSTALL] 不会修改 efficiency-nodes-comfyui、rgthree-comfy 或 Impact Pack。")
    print('[ED-INSTALL] 可选自测：在插件目录运行 python -m unittest discover -s tests -t . -p "test_*.py"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
