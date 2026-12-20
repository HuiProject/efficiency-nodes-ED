"""efficiency-nodes-ED 单元测试包：把插件根目录与 ComfyUI 根目录加入导入路径。"""
from pathlib import Path
import sys

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
_COMFY_ROOT = _PLUGIN_ROOT.parents[1]
for _path in (_PLUGIN_ROOT, _COMFY_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
