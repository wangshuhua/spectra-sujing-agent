# -*- coding: utf-8 -*-
"""把 GroundingDINO 的可变形注意力钉在纯 PyTorch 实现上（仅在 CUDA 扩展缺失时启用）。

背景（实测，不是猜的）：
  ModelScope 上 AI-ModelScope/GroundingDINO 镜像的 ms_deform_attn.py 第 31 行
      try: from GroundingDINO.groundingdino import _C
      except: warnings.warn('Failed to load custom C++ ops. Running on CPU mode Only!')
  这句 import 必然失败（该目录结构不存在），但只 warn 不 raise；随后第 324 行
      if torch.cuda.is_available() and value.is_cuda:  → 走 _C / MultiScaleDeformableAttnFunction
  于是 GPU 上直接 NameError: name '_C' is not defined —— 警告说"退回 CPU 模式"，
  代码却在 GPU 上强行走 CUDA 分支，两句话互相矛盾。

处置（择一评估过）：
  A. 编译官方 CUDA 扩展：需要 nvcc + 与 torch2.8/cu128 匹配的源码，且本机拿不到上游仓库
  B. 走同文件自带的 multi_scale_deformable_attn_pytorch()：Deformable-DETR/mmcv 的标准
     grid_sample 实现，与 CUDA 版数学等价（前向），推理场景够用
  → 选 B，并在此显式记录：本服务的可变形注意力是 PyTorch 参考实现，不是 CUDA 融合算子。
     代价是显存/延迟略高，收益是可复现、无编译依赖。数值正确性由 gd_verify.py 的
     IoU 阈值兜底（若实现错了，IoU 不可能达标）。

实现纪律（已连撞三次 TypeError 换来的）：
  1. 不猜参数名。forward 的入参名是 query/value/spatial_shapes/level_start_index…，
     而内部函数 multi_scale_deformable_attn_pytorch 的入参名才叫 value_spatial_shapes，
     两者不同名 —— 上一版正是混淆了这两者才取不到参数。
  2. 不提前 raise。先绑定真实签名，只有 CUDA 分支真的不可用时才接管，
     否则原样交回官方 forward（CPU 场景仍可用）。
  3. 接管后完整复刻官方 forward 到 else 分支的全部计算
     （value_proj / key_padding_mask / sampling_offsets / attention_weights /
     reference_points 2or4 分支），只替换最后的算子调用。
"""
from __future__ import annotations

import inspect


def _c_ext_available() -> bool:
    try:
        from GroundingDINO.groundingdino import _C  # noqa: F401
        return True
    except Exception:
        return False


def probe() -> dict:
    """如实报告扩展是否存在，供 /healthz 暴露，避免假装在用 CUDA 融合算子。"""
    if _c_ext_available():
        return {"custom_C_ext_available": True}
    try:
        from GroundingDINO.groundingdino import _C  # noqa: F401
        reason = "importable"
    except Exception as e:
        reason = "%s: %s" % (type(e).__name__, str(e)[:80])
    return {"custom_C_ext_available": False, "reason": reason}


def install() -> dict:
    from groundingdino.models.GroundingDINO import ms_deform_attn as M

    cls = M.MultiScaleDeformableAttention
    orig_forward = cls.forward
    if getattr(orig_forward, "_spectra_pytorch_fallback", False):
        return {"already_installed": True, "fallback": "pytorch(grid_sample)"}

    # 官方 else 分支用的内部函数名在不同版本里可能是
    # multi_scale_deformable_attn_pytorch 或 _multi_scale_deformable_attn_pytorch
    pytorch_op = getattr(M, "multi_scale_deformable_attn_pytorch", None)
    if pytorch_op is None:
        pytorch_op = getattr(M, "_multi_scale_deformable_attn_pytorch", None)
    if pytorch_op is None:
        raise RuntimeError("ms_deform_attn 模块里找不到纯 PyTorch 参考实现，无法安全回退")

    # 按真实签名绑定，绝不硬编码参数名顺序
    sig = inspect.signature(orig_forward)
    names = list(sig.parameters)  # self, query, key, value, query_pos, ...
    required = ("value", "spatial_shapes", "reference_points")
    for p in required:
        if p not in names:
            raise RuntimeError("官方 forward 签名与预期不符，缺少 %s；got=%s" % (p, names))
    has_cuda_branch = "is_cuda" in inspect.getsource(orig_forward)

    def wrapper(self, *args, **kwargs):
        bound = sig.bind_partial(self, *args, **kwargs)
        b = dict(bound.arguments)
        b.pop("self", None)
        # 缺省值补齐：value is None → query；query_pos 可选
        value = b.get("value")
        if value is None:
            value = b.get("query")
            if value is None:
                raise TypeError("既没有 value 也没有 query，无法计算注意力")
        # CUDA 扩展可用时不接管，保留原路径
        if has_cuda_branch and _c_ext_available() and value.is_cuda:
            return orig_forward(self, *args, **kwargs)
        return _forward_pytorch(self, M, pytorch_op, b, value)

    wrapper._spectra_pytorch_fallback = True
    cls.forward = wrapper
    info = probe()
    info.update({
        "already_installed": False,
        "fallback": "pytorch(grid_sample)",
        "wrapped_signature": str(sig),
        "note": "强制纯 PyTorch 可变形注意力：该镜像的 CUDA 分支引用了不存在的 _C",
    })
    return info


def _forward_pytorch(self, M, pytorch_op, b, value):
    """复刻官方 forward 到 else 分支的全部计算，只替换最后的算子。"""
    import torch

    query = b["query"]
    query_pos = b.get("query_pos", None)
    key_padding_mask = b.get("key_padding_mask", None)
    reference_points = b["reference_points"]
    spatial_shapes = b["spatial_shapes"]
    batch_first = getattr(self, "batch_first", False)

    if query_pos is not None:
        query = query + query_pos
    if not batch_first:
        query = query.permute(1, 0, 2)
        value = value.permute(1, 0, 2)

    bs, num_value, _ = value.shape
    value = self.value_proj(value)
    if key_padding_mask is not None:
        value = value.masked_fill(key_padding_mask[..., None], float(0))
    value = value.view(bs, num_value, self.num_heads, -1)
    sampling_offsets = self.sampling_offsets(query).view(
        bs, -1, self.num_heads, self.num_levels, self.num_points, 2)
    attention_weights = self.attention_weights(query).view(
        bs, -1, self.num_heads, self.num_levels * self.num_points)
    attention_weights = attention_weights.softmax(-1).view(
        bs, -1, self.num_heads, self.num_levels, self.num_points)

    if reference_points.shape[-1] == 2:
        offset_normalizer = torch.stack(
            [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
        sampling_locations = (
            reference_points[:, :, None, :, None, :] + sampling_offsets
            / offset_normalizer[None, None, None, :, None, :])
    elif reference_points.shape[-1] == 4:
        sampling_locations = (
            reference_points[:, :, None, :, None, :2]
            + sampling_offsets / self.num_points
            * reference_points[:, :, None, :, None, 2:] * 0.5)
    else:
        raise ValueError(
            "Last dim of reference_points must be 2 or 4, but get {} instead.".format(
                reference_points.shape[-1]))

    output = pytorch_op(value, spatial_shapes, sampling_locations, attention_weights)
    output = self.output_proj(output)
    if not batch_first:
        output = output.permute(1, 0, 2)
    return output
