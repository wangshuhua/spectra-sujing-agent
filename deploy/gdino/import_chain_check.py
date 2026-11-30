# -*- coding: utf-8 -*-
"""构建期 import 链自检：把"起服务才发现缺包 → 容器无限重启"提前到 build 阶段失败。"""
import sys

sys.path.insert(0, "/work")

import addict  # noqa: F401
import termcolor  # noqa: F401
import matplotlib  # noqa: F401
import pycocotools  # noqa: F401
import yapf  # noqa: F401
import transformers

from groundingdino.datasets import transforms  # noqa: E402
from groundingdino.models import build_model  # noqa: E402,F401
from groundingdino.util.inference import load_image, predict  # noqa: E402,F401
from groundingdino.util.misc import clean_state_dict  # noqa: E402,F401
from groundingdino.util.slconfig import SLConfig  # noqa: E402,F401
from groundingdino.util.utils import get_phrases_from_posmap  # noqa: E402,F401

print("transformers", transformers.__version__)
print("groundingdino import chain OK")
