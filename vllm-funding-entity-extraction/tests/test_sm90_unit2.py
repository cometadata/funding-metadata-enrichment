from __future__ import annotations

import ast
import inspect
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import types
from typing import Any

import pytest

from funding_entity_extractor.sm90 import (
    ENV_FORCE_SM90_FOR_TESTS,
    ENV_SM90_ACTIVE_DIGEST,
    ENV_SM90_PATCHED_PID,
    ENV_SM90_PATCH_SPEC,
    SM90_ACTIVE_LOG_PREFIX,
    Sm90PatchSpec,
    build_bootstrap_env,
)
from funding_entity_extractor.sm90 import attention_sm90, logits_dspark


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16_round(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    exp = (bits >> 23) & 0xFF
    if exp == 0xFF:
        if bits & 0x7FFFFF:
            return float("nan")
        return x
    rbits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rbits))[0]


def _stock_plan_decode_attention(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    rel_extent: int,
    *,
    num_sms: int = 132,
) -> int:
    if max_query_len > 64 // (num_heads // num_kv_heads):
        return 0
    work = num_reqs * num_kv_heads
    if is_local:
        if work <= (16 if max_query_len <= 2 else 8):
            return (rel_extent - 1 + 127) // 128 + 1
        return 5 if work <= 16 else 3 if work <= 32 else 2 if work <= 64 else 1
    return max(num_sms // work, min(num_sms // 8, 6 * num_sms // work))


def test_plan_decode_attention_sm90_matrix():
    num_sms = 132
    num_heads = 24
    num_kv_heads = 8
    rel_extent = 1024

    for is_local in (True, False):
        for num_reqs in (1, 16, 64, 99, 100, 192, 512, 768):
            for max_q in (1, 8, 21, 22, 128):
                got = attention_sm90.plan_decode_attention_sm90(
                    is_local,
                    num_reqs,
                    max_q,
                    num_heads,
                    num_kv_heads,
                    rel_extent,
                    num_sms=num_sms,
                )
                stock = _stock_plan_decode_attention(
                    is_local,
                    num_reqs,
                    max_q,
                    num_heads,
                    num_kv_heads,
                    rel_extent,
                    num_sms=num_sms,
                )
                # Prefill guard (max_query_len > 64 // 3 == 21) must ALWAYS return 0.
                if max_q > 21:
                    assert got == 0
                    assert stock == 0
                elif is_local:
                    assert got == stock
                    assert got >= 1
                else:
                    if num_reqs < 100:
                        assert got == stock
                        assert got >= 1
                    else:
                        # Stock bug returned 0 for num_reqs >= 100 on 132 SMs (6 * 132 // 800 == 0).
                        assert stock == 0
                        assert got == 1

    # Verify exact expected small-batch values on H200.
    assert attention_sm90.plan_decode_attention_sm90(False, 1, 8, 24, 8, 1024, num_sms=132) == 16
    assert attention_sm90.plan_decode_attention_sm90(False, 16, 8, 24, 8, 1024, num_sms=132) == 6
    assert attention_sm90.plan_decode_attention_sm90(True, 1, 1, 24, 8, 1024, num_sms=132) == 9
    assert attention_sm90.plan_decode_attention_sm90(True, 2, 1, 24, 8, 1024, num_sms=132) == 9
    assert attention_sm90.plan_decode_attention_sm90(True, 2, 8, 24, 8, 1024, num_sms=132) == 5

    # Exact 6-arg signature on patched function (required for functools.partial in nvidia/attention.py).
    sig = inspect.signature(attention_sm90._patched_plan_decode_attention)
    assert list(sig.parameters.keys()) == [
        "is_local",
        "num_reqs",
        "max_query_len",
        "num_heads",
        "num_kv_heads",
        "rel_extent",
    ]


def test_apply_fix_decode_attention_plan_patches_all_value_imported_modules(monkeypatch):
    def _stock_placeholder(
        is_local: bool,
        num_reqs: int,
        max_query_len: int,
        num_heads: int,
        num_kv_heads: int,
        rel_extent: int,
    ) -> int:
        return 0

    platform_utils = types.ModuleType("vllm.utils.platform_utils")
    platform_utils.num_compute_units = lambda: 132  # type: ignore[attr-defined]
    ops_attn = types.ModuleType("vllm.models.inkling2.nvidia.ops.attention")
    ops_attn.plan_decode_attention = _stock_placeholder  # type: ignore[attr-defined]
    nv_attn = types.ModuleType("vllm.models.inkling2.nvidia.attention")
    nv_attn.plan_decode_attention = _stock_placeholder  # type: ignore[attr-defined]
    nv_dspark = types.ModuleType("vllm.models.inkling2.nvidia.dspark")
    nv_dspark.plan_decode_attention = _stock_placeholder  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm.utils.platform_utils", platform_utils)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.ops.attention", ops_attn)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.attention", nv_attn)

    assert attention_sm90.apply_fix_decode_attention_plan() is True
    # Second call with same modules loaded is idempotent.
    assert attention_sm90.apply_fix_decode_attention_plan() is False

    assert ops_attn.plan_decode_attention(False, 512, 8, 24, 8, 1024) == 1
    assert nv_attn.plan_decode_attention(False, 512, 8, 24, 8, 1024) == 1
    assert nv_attn.plan_decode_attention(False, 512, 22, 24, 8, 1024) == 0

    # Later load of dspark also gets patched without re-patching ops/attention.
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.dspark", nv_dspark)
    assert attention_sm90.apply_fix_decode_attention_plan() is True
    assert nv_dspark.plan_decode_attention(False, 512, 8, 24, 8, 1024) == 1


def test_unlock_sm90_fp8_kv_attention_and_speculator_config(monkeypatch):
    platform_state = {"sm90": True, "sm120": False}

    class _FakePlatform:
        def is_device_capability_family(self, cap: int) -> bool:
            if cap == 90:
                return platform_state["sm90"]
            if cap == 120:
                return platform_state["sm120"]
            return False

        def is_device_capability(self, cap: int) -> bool:
            return cap == 90 and platform_state["sm90"]

        def has_device_capability(self, cap: int) -> bool:
            return cap <= (120 if platform_state["sm120"] else 90)

    fake_platform = _FakePlatform()
    vllm_cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="fp8_e4m3"),
    )

    # Mock Inkling2DSparkSpeculatorConfig matching stock vllm/models/inkling2/speculator_config.py.
    class _BaseDSparkConfig:
        @classmethod
        def adapt_draft_model_config(cls, spec: Any) -> None:
            spec.super_called = True

    class _Inkling2DSparkSpeculatorConfig(_BaseDSparkConfig):
        @classmethod
        def adapt_draft_model_config(cls, spec: Any) -> None:
            super().adapt_draft_model_config(spec)
            if fake_platform.is_device_capability_family(120):
                if spec.kv_cache_dtype is None:
                    spec.kv_cache_dtype = "auto"
                elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
                    raise ValueError("Inkling2 DSpark on SM12 requires BF16 draft KV")

    # Mock Inkling2Attention matching stock vllm/models/inkling2/nvidia/attention.py:291-299.
    class _Inkling2Attention:
        def __init__(self, *, fail_after_check: bool = False) -> None:
            cache_dtype = vllm_cfg.cache_config.cache_dtype
            supported: tuple[str, ...] = ("auto", "bfloat16")
            if fake_platform.is_device_capability_family(120):
                supported += ("float16", "fp8", "fp8_e4m3")
            if cache_dtype not in supported:
                raise ValueError(f"Inkling2 KV cache dtype must be one of {supported}")
            self.seen_cache_dtype = cache_dtype
            self.fp8_kv = cache_dtype in ("fp8", "fp8_e4m3")
            if fail_after_check:
                raise RuntimeError("simulated init failure")

    spec_mod = types.ModuleType("vllm.models.inkling2.speculator_config")
    spec_mod.current_platform = fake_platform  # type: ignore[attr-defined]
    spec_mod.Inkling2DSparkSpeculatorConfig = _Inkling2DSparkSpeculatorConfig  # type: ignore[attr-defined]

    attn_mod = types.ModuleType("vllm.models.inkling2.nvidia.attention")
    attn_mod.current_platform = fake_platform  # type: ignore[attr-defined]
    attn_mod.get_current_vllm_config = lambda: vllm_cfg  # type: ignore[attr-defined]
    attn_mod.Inkling2Attention = _Inkling2Attention  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.speculator_config", spec_mod)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.attention", attn_mod)

    assert attention_sm90.apply_unlock_sm90_fp8_kv() is True
    assert attention_sm90.apply_unlock_sm90_fp8_kv() is False  # idempotent

    # Target attention on SM90 unlocks fp8_e4m3 and fp8, restores cache_dtype, sets fp8_kv=True.
    for fp8_dtype in ("fp8_e4m3", "fp8"):
        vllm_cfg.cache_config.cache_dtype = fp8_dtype
        layer = _Inkling2Attention()
        assert layer.seen_cache_dtype == "bfloat16"
        assert layer.fp8_kv is True
        assert vllm_cfg.cache_config.cache_dtype == fp8_dtype

    # Exception during __init__ still restores cache_dtype in finally.
    vllm_cfg.cache_config.cache_dtype = "fp8_e4m3"
    with pytest.raises(RuntimeError, match="simulated init failure"):
        _Inkling2Attention(fail_after_check=True)
    assert vllm_cfg.cache_config.cache_dtype == "fp8_e4m3"

    # bfloat16 keeps fp8_kv=False; unsupported fp8_e5m2 still raises.
    vllm_cfg.cache_config.cache_dtype = "bfloat16"
    layer_bf16 = _Inkling2Attention()
    assert layer_bf16.fp8_kv is False
    vllm_cfg.cache_config.cache_dtype = "fp8_e5m2"
    with pytest.raises(ValueError, match="Inkling2 KV cache dtype"):
        _Inkling2Attention()

    # Speculator config on SM90 protects draft KV cache as BF16.
    s_none = types.SimpleNamespace(kv_cache_dtype=None)
    _Inkling2DSparkSpeculatorConfig.adapt_draft_model_config(s_none)
    assert s_none.super_called is True
    assert s_none.kv_cache_dtype == "auto"

    s_bf16 = types.SimpleNamespace(kv_cache_dtype="bfloat16")
    _Inkling2DSparkSpeculatorConfig.adapt_draft_model_config(s_bf16)
    assert s_bf16.kv_cache_dtype == "bfloat16"

    s_fp8 = types.SimpleNamespace(kv_cache_dtype="fp8_e4m3")
    with pytest.raises(ValueError, match="SM90 requires BF16 draft KV"):
        _Inkling2DSparkSpeculatorConfig.adapt_draft_model_config(s_fp8)

    # On SM120, stock SM12 path stays intact and does not raise SM90 error.
    platform_state["sm90"] = False
    platform_state["sm120"] = True
    s_sm120 = types.SimpleNamespace(kv_cache_dtype="fp8_e4m3")
    with pytest.raises(ValueError, match="SM12 requires BF16 draft KV"):
        _Inkling2DSparkSpeculatorConfig.adapt_draft_model_config(s_sm120)


def test_fast_logit_softcap_and_dspark_markov_argmax_hooks(monkeypatch):
    # 1. Test Inkling2LogitsProcessor 1-pass softcap hook.
    softcap_calls: list[tuple[Any, float]] = []
    parent_softcap_seen: list[Any] = []

    class _BaseLogitsProcessor:
        def __init__(self, vocab_size: int, org_vocab_size: int | None = None, soft_cap: float | None = None) -> None:
            self.vocab_size = vocab_size
            self.org_vocab_size = org_vocab_size
            self.soft_cap = soft_cap

        def forward(self, lm_head: Any, hidden_states: Any) -> list[float]:
            parent_softcap_seen.append(self.soft_cap)
            return list(hidden_states)

    class _Inkling2LogitsProcessor(_BaseLogitsProcessor):
        pass

    preexisting = _Inkling2LogitsProcessor(201024, org_vocab_size=200058, soft_cap=30.0)
    model_mod = types.ModuleType("vllm.models.inkling2.nvidia.model")
    model_mod.Inkling2LogitsProcessor = _Inkling2LogitsProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.model", model_mod)

    def _fake_softcap_(logits: list[float], sc: float) -> list[float]:
        softcap_calls.append((list(logits), sc))
        for i, v in enumerate(logits):
            logits[i] = math.tanh(v / sc) * sc
        return logits

    assert logits_dspark.apply_fast_logit_softcap(softcap_fn=_fake_softcap_) is True
    assert logits_dspark.apply_fast_logit_softcap(softcap_fn=_fake_softcap_) is False  # idempotent

    # New instance clears self.soft_cap at __init__ so forward never mutates self.
    lp = _Inkling2LogitsProcessor(201024, org_vocab_size=200058, soft_cap=30.0)
    assert lp.soft_cap is None
    assert lp._sm90_soft_cap == 30.0  # type: ignore[attr-defined]
    out = lp.forward(None, [0.0, 30.0, -60.0])
    assert parent_softcap_seen[-1] is None
    assert len(softcap_calls) == 1
    assert out == pytest.approx([0.0, math.tanh(1.0) * 30.0, math.tanh(-2.0) * 30.0])

    # Pre-existing instance constructed prior to patching also migrates cleanly.
    out_pre = preexisting.forward(None, [15.0])
    assert preexisting.soft_cap is None
    assert out_pre == pytest.approx([math.tanh(0.5) * 30.0])

    # None soft_cap does not invoke softcap kernel.
    lp_none = _Inkling2LogitsProcessor(201024, soft_cap=None)
    assert lp_none.forward(None, [100.0]) == [100.0]
    assert len(softcap_calls) == 2

    # 2. Test Inkling2DSparkModel.markov_argmax hook.
    tp_state = {"world_size": 1}
    fused_calls: list[tuple[Any, Any, float | None, int]] = []
    orig_calls: list[str] = []

    class _FakeTensor2D:
        def __init__(self, shape: tuple[int, int], strides: tuple[int, int]) -> None:
            self.shape = shape
            self._strides = strides
            self.ndim = 2

        def stride(self, dim: int) -> int:
            return self._strides[dim]

    class _Inkling2DSparkModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(
                vocab_size=200058,
                final_logit_softcapping=30.0,
            )

        def markov_argmax(self, base_logits: Any, bias: Any) -> str:
            orig_calls.append("orig")
            return "orig_result"

    dspark_mod = types.ModuleType("vllm.models.inkling2.nvidia.dspark")
    dspark_mod.Inkling2DSparkModel = _Inkling2DSparkModel  # type: ignore[attr-defined]
    dspark_mod.get_tensor_model_parallel_world_size = lambda: tp_state["world_size"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.dspark", dspark_mod)

    def _fake_fused(base: Any, bias: Any, sc: float | None, vocab_size: int) -> str:
        fused_calls.append((base, bias, sc, vocab_size))
        return "fused_result"

    assert logits_dspark.apply_fuse_dspark_markov_argmax(fused_argmax_fn=_fake_fused) is True
    assert logits_dspark.apply_fuse_dspark_markov_argmax(fused_argmax_fn=_fake_fused) is False

    dm = _Inkling2DSparkModel()
    # Strided row dim (base_logits[:, i] view of [B, 7, 201024]) with unit col stride -> fused!
    base_strided = _FakeTensor2D((16, 201024), (7 * 201024, 1))
    bias_contig = _FakeTensor2D((16, 201024), (201024, 1))
    assert dm.markov_argmax(base_strided, bias_contig) == "fused_result"
    assert len(fused_calls) == 1
    assert fused_calls[0][2:] == (30.0, 200058)
    assert orig_calls == []

    # Non-unit column stride -> fallback to original.
    bad_col = _FakeTensor2D((16, 201024), (201024, 2))
    assert dm.markov_argmax(bad_col, bias_contig) == "orig_result"
    assert len(orig_calls) == 1

    # TP > 1 -> fallback to original.
    tp_state["world_size"] = 2
    assert dm.markov_argmax(base_strided, bias_contig) == "orig_result"
    assert len(orig_calls) == 2


def _create_full_fake_vllm_tree(root: Path) -> Path:
    (root / "torch").mkdir(parents=True)
    (root / "torch" / "__init__.py").write_text(
        "float32 = 'float32'\nbfloat16 = 'bfloat16'\nint64 = 'int64'\nint32 = 'int32'\n"
        "class Tensor: pass\n"
        "def empty(*a, **kw): return None\n",
        encoding="utf-8",
    )

    vllm_dir = root / "vllm"
    for rel in (
        "compilation",
        "utils",
        "models/inkling2/nvidia/ops",
    ):
        (vllm_dir / rel).mkdir(parents=True, exist_ok=True)

    (vllm_dir / "__init__.py").write_text("__version__ = '0.34.1rc1.dev353'\n", encoding="utf-8")
    (vllm_dir / "platforms.py").write_text(
        "class _Platform:\n"
        "    def is_device_capability_family(self, cap): return cap == 90\n"
        "    def is_device_capability(self, cap): return cap == 90\n"
        "    def has_device_capability(self, cap): return cap <= 90\n"
        "    def is_arch_support_pdl(self): return False\n"
        "current_platform = _Platform()\n",
        encoding="utf-8",
    )
    (vllm_dir / "config.py").write_text(
        "from types import SimpleNamespace\n"
        "_CFG = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype='fp8_e4m3'))\n"
        "def get_current_vllm_config(): return _CFG\n",
        encoding="utf-8",
    )
    (vllm_dir / "forward_context.py").write_text(
        "def get_forward_context(): return None\n", encoding="utf-8"
    )
    (vllm_dir / "distributed.py").write_text(
        "def get_tensor_model_parallel_world_size(): return 1\n", encoding="utf-8"
    )
    (vllm_dir / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (vllm_dir / "utils" / "platform_utils.py").write_text(
        "def num_compute_units(): return 132\n", encoding="utf-8"
    )
    (vllm_dir / "triton_utils.py").write_text(
        "class _TL:\n"
        "    constexpr = object\n"
        "class _Triton:\n"
        "    @staticmethod\n"
        "    def jit(fn=None, **kw):\n"
        "        return fn if fn is not None else (lambda f: f)\n"
        "    @staticmethod\n"
        "    def cdiv(a, b): return (a + b - 1) // b\n"
        "    @staticmethod\n"
        "    def next_power_of_2(n):\n"
        "        p = 1\n"
        "        while p < n: p <<= 1\n"
        "        return p\n"
        "tl = _TL()\n"
        "tldevice = object()\n"
        "triton = _Triton()\n",
        encoding="utf-8",
    )
    (vllm_dir / "compilation" / "__init__.py").write_text("", encoding="utf-8")
    (vllm_dir / "compilation" / "breakable_cudagraph.py").write_text(
        "import functools\n"
        "def eager_break_during_capture(fn):\n"
        "    @functools.wraps(fn)\n"
        "    def wrapper(*args, **kwargs):\n"
        "        return fn(*args, **kwargs)\n"
        "    wrapper._eager_break_decorated = True\n"
        "    return wrapper\n",
        encoding="utf-8",
    )

    ink = vllm_dir / "models" / "inkling2"
    (vllm_dir / "models" / "__init__.py").write_text("", encoding="utf-8")
    (ink / "__init__.py").write_text("PACKAGE_LOADED = True\n", encoding="utf-8")
    (ink / "speculator_config.py").write_text(
        "from vllm.platforms import current_platform\n"
        "class Inkling2DSparkSpeculatorConfig:\n"
        "    @classmethod\n"
        "    def adapt_draft_model_config(cls, spec):\n"
        "        if current_platform.is_device_capability_family(120):\n"
        "            if spec.kv_cache_dtype is None:\n"
        "                spec.kv_cache_dtype = 'auto'\n"
        "            elif spec.kv_cache_dtype not in ('auto', 'bfloat16'):\n"
        "                raise ValueError('Inkling2 DSpark on SM12 requires BF16 draft KV')\n",
        encoding="utf-8",
    )

    nv = ink / "nvidia"
    ops = nv / "ops"
    (nv / "__init__.py").write_text("", encoding="utf-8")
    (ops / "__init__.py").write_text("def use_sm100_kernels(): return False\n", encoding="utf-8")
    (ops / "norm.py").write_text("def _l2_clip(*a, **kw): pass\n", encoding="utf-8")
    (ops / "sconv.py").write_text(
        "def _kv_conv_tile(*a, **kw): pass\n"
        "def _prologue_block_t(n): return 8 if n >= 2048 else 4\n"
        "def _prologue_qr_tokens(n): return 8 if n >= 2048 else 0\n",
        encoding="utf-8",
    )
    (ops / "attention_sm90.py").write_text(
        "MODE_OUT_LSE = 0\nMODE_GATED = 1\nMODE_PARTIAL = 2\n"
        "def _block_m(q, g): return 16 if q * g <= 16 else 32\n"
        "def _load_fp8_kv(*a, **kw): pass\n"
        "def _sigmoid(x): return x\n",
        encoding="utf-8",
    )
    (ops / "attention.py").write_text(
        "_VERIFY_BLOCK_M = 64\n"
        "def _rel_decode_combine_kernel(*a, **kw): pass\n"
        "def gate_sink(*a, **kw): pass\n"
        "def plan_decode_attention(is_local, num_reqs, max_query_len, num_heads, num_kv_heads, rel_extent):\n"
        "    return 0\n",
        encoding="utf-8",
    )
    (nv / "sconv.py").write_text("def conv_metadata(cs): return None\n", encoding="utf-8")
    (nv / "attention.py").write_text(
        "from vllm.compilation.breakable_cudagraph import eager_break_during_capture\n"
        "from vllm.config import get_current_vllm_config\n"
        "from vllm.platforms import current_platform\n"
        "from .ops.attention import plan_decode_attention\n"
        "class Inkling2Attention:\n"
        "    def __init__(self):\n"
        "        cache_dtype = get_current_vllm_config().cache_config.cache_dtype\n"
        "        supported = ('auto', 'bfloat16')\n"
        "        if cache_dtype not in supported:\n"
        "            raise ValueError(f'Inkling2 KV cache dtype must be one of {supported}')\n"
        "        self.fp8_kv = cache_dtype in ('fp8', 'fp8_e4m3')\n"
        "    @eager_break_during_capture\n"
        "    def _attention(self, *a, **kw):\n"
        "        return 'stock'\n",
        encoding="utf-8",
    )
    (nv / "model.py").write_text(
        "from .attention import Inkling2Attention\n"
        "class _BaseLP:\n"
        "    def __init__(self, vocab_size, org_vocab_size=None, soft_cap=None):\n"
        "        self.vocab_size = vocab_size\n"
        "        self.org_vocab_size = org_vocab_size\n"
        "        self.soft_cap = soft_cap\n"
        "    def forward(self, lm_head, hidden_states):\n"
        "        return hidden_states\n"
        "class Inkling2LogitsProcessor(_BaseLP):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (nv / "dspark.py").write_text(
        "from vllm.distributed import get_tensor_model_parallel_world_size\n"
        "from ..speculator_config import Inkling2DSparkSpeculatorConfig\n"
        "from .ops.attention import plan_decode_attention\n"
        "class Inkling2DSparkModel:\n"
        "    def markov_argmax(self, base_logits, bias):\n"
        "        return 'stock_argmax'\n",
        encoding="utf-8",
    )
    return root


def test_unit2_default_spec_roundtrip_and_subprocess_bootstrap(tmp_path: Path):
    spec = Sm90PatchSpec.unit2_default()
    assert spec.enabled is True
    assert spec.fix_decode_attention_plan is True
    assert spec.unlock_sm90_fp8_kv is True
    assert spec.onthefly_rel_bias is True
    assert spec.fast_logit_softcap is True
    assert spec.fuse_dspark_markov_argmax is True
    assert spec.has_unit2_flags is True
    assert spec.has_unit3_flags is False
    assert Sm90PatchSpec.from_json(spec.to_json()) == spec
    assert Sm90PatchSpec.from_dict(spec.to_dict()) == spec
    assert len(spec.digest()) == 16
    assert spec.digest() == Sm90PatchSpec.from_json(spec.to_json()).digest()
    assert spec.digest() != Sm90PatchSpec.unit1_default().digest()

    fake_root = _create_full_fake_vllm_tree(tmp_path / "fake_env")
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", ENV_SM90_PATCH_SPEC, ENV_SM90_PATCHED_PID, ENV_SM90_ACTIVE_DIGEST)
    }
    base_env["PYTHONPATH"] = str(fake_root)
    base_env[ENV_FORCE_SM90_FOR_TESTS] = "1"
    boot_env = build_bootstrap_env(spec, base_env)

    probe = (
        "import json, logging, os, sys, types\n"
        "records = []\n"
        "class H(logging.Handler):\n"
        "    def emit(self, rec): records.append(rec.getMessage())\n"
        "logging.getLogger('vllm').setLevel(logging.INFO)\n"
        "logging.getLogger('vllm').addHandler(H())\n"
        "import vllm.models.inkling2.speculator_config as sc\n"
        "nvidia_loaded_after_sc = any(m.startswith('vllm.models.inkling2.nvidia') for m in sys.modules)\n"
        "draft_spec = types.SimpleNamespace(kv_cache_dtype=None)\n"
        "sc.Inkling2DSparkSpeculatorConfig.adapt_draft_model_config(draft_spec)\n"
        "import vllm.models.inkling2.nvidia.model as nv_model\n"
        "import vllm.models.inkling2.nvidia.attention as nv_attn\n"
        "import vllm.models.inkling2.nvidia.ops.attention as ops_attn\n"
        "attn_obj = nv_attn.Inkling2Attention()\n"
        "lp_obj = nv_model.Inkling2LogitsProcessor(201024, org_vocab_size=200058, soft_cap=30.0)\n"
        "import vllm.models.inkling2.nvidia.dspark as nv_dspark\n"
        "print(json.dumps({\n"
        "    'digest': os.environ.get('INKLING_SM90_ACTIVE_DIGEST'),\n"
        "    'nvidia_loaded_after_sc': nvidia_loaded_after_sc,\n"
        "    'draft_kv_after_adapt': draft_spec.kv_cache_dtype,\n"
        "    'sc_patched': getattr(sc.Inkling2DSparkSpeculatorConfig, '_sm90_patched_adapt_draft_model_config', False),\n"
        "    'ops_plan_512': ops_attn.plan_decode_attention(False, 512, 8, 24, 8, 1024),\n"
        "    'attn_plan_512': nv_attn.plan_decode_attention(False, 512, 8, 24, 8, 1024),\n"
        "    'dspark_plan_512': nv_dspark.plan_decode_attention(False, 512, 8, 24, 8, 1024),\n"
        "    'attn_plan_prefill': nv_attn.plan_decode_attention(False, 512, 22, 24, 8, 1024),\n"
        "    'attn_fp8_kv': attn_obj.fp8_kv,\n"
        "    'attn_onthefly_patched': getattr(nv_attn.Inkling2Attention, '_sm90_patched_onthefly_rel_bias', False),\n"
        "    'attn_eager_break': getattr(nv_attn.Inkling2Attention._attention, '_eager_break_decorated', False),\n"
        "    'lp_patched': getattr(nv_model.Inkling2LogitsProcessor, '_sm90_patched_fast_logit_softcap', False),\n"
        "    'lp_soft_cap_cleared': lp_obj.soft_cap is None and getattr(lp_obj, '_sm90_soft_cap', None) == 30.0,\n"
        "    'dspark_argmax_patched': getattr(nv_dspark.Inkling2DSparkModel, '_sm90_patched_markov_argmax', False),\n"
        "    'active_log_count': sum(1 for m in records if '" + SM90_ACTIVE_LOG_PREFIX + "' in m),\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=boot_env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["digest"] == spec.digest()
    assert data["nvidia_loaded_after_sc"] is False
    assert data["draft_kv_after_adapt"] == "auto"
    assert data["sc_patched"] is True
    assert data["ops_plan_512"] == 1
    assert data["attn_plan_512"] == 1
    assert data["dspark_plan_512"] == 1
    assert data["attn_plan_prefill"] == 0
    assert data["attn_fp8_kv"] is True
    assert data["attn_onthefly_patched"] is True
    assert data["attn_eager_break"] is True
    assert data["lp_patched"] is True
    assert data["lp_soft_cap_cleared"] is True
    assert data["dspark_argmax_patched"] is True
    assert data["active_log_count"] == 1


def _ref_shift_rel_proj(
    rel_proj: list[list[float]],
    is_local: bool,
) -> list[list[list[float]]]:
    """Pure-Python exact mirror of `ops/sconv.py:shift_rel_proj`."""
    d_rel = len(rel_proj)
    extent = len(rel_proj[0])
    width = extent + 512
    out: list[list[list[float]]] = []
    for s in range(8):
        rows: list[list[float]] = [[0.0] * width for _ in range(d_rel + 1)]
        for y in range(width):
            dist = s + extent + 256 - y
            outside = dist < 0 or dist >= extent
            if not outside:
                for d in range(d_rel):
                    rows[d][y] = rel_proj[d][dist]
            pad_neg_inf = (dist < 0) or (is_local and dist >= extent)
            rows[d_rel][y] = float("-inf") if pad_neg_inf else 0.0
        out.append(rows)
    return out


def _ref_stock_sheared_bias(
    clipped_r: list[list[list[float]]],
    rel_proj: list[list[float]],
    *,
    q_len: int,
    seqlen_k: int,
    is_local: bool,
) -> list[list[list[float]]]:
    """Stock sheared `qr_clip_rel_tokens` -> `_rel_attention_kernel` bias lookup `[q_len][H][seqlen_k]`."""
    d_rel = len(rel_proj)
    extent = len(rel_proj[0])
    e_pad = extent + 256
    num_heads = len(clipped_r[0])
    past = seqlen_k - q_len
    shifted = _ref_shift_rel_proj(rel_proj, is_local)
    window = extent if is_local else 0

    # Materialize sheared RelOut[t][h][c] matching ops/norm.py:150-185.
    rel_out: list[list[list[float]]] = []
    for q_idx in range(q_len):
        pos = past + q_idx
        tile_end = min((q_idx // 128 + 1) * 128, q_len)
        diag = pos + e_pad - ((pos - q_idx + tile_end + 127) // 128) * 128
        diag = min(max(diag, extent + 1), e_pad - 1)
        diag8 = (diag // 8) * 8
        shift_idx = diag - diag8
        table = shifted[shift_idx]
        tok_heads: list[list[float]] = []
        for h in range(num_heads):
            cols_vals: list[float] = []
            for c in range(e_pad):
                y = c + extent + 256 - diag8
                acc = _f32(0.0)
                for d in range(d_rel):
                    acc = _f32(acc + _f32(clipped_r[q_idx][h][d] * table[d][y]))
                acc = _f32(acc + table[d_rel][y])
                cols_vals.append(_bf16_round(acc))
            tok_heads.append(cols_vals)
        rel_out.append(tok_heads)

    # Read sheared RelOut inside _rel_attention_kernel (ops/attention_sm90.py:143-177).
    result: list[list[list[float]]] = []
    for q_idx in range(q_len):
        pos = past + q_idx
        tile_end = min((q_idx // 128 + 1) * 128, q_len)
        rel_base = ((past + tile_end + 127) // 128) * 128 - e_pad
        row_h: list[list[float]] = []
        for h in range(num_heads):
            vals: list[float] = []
            for key in range(seqlen_k):
                dist = pos - key
                visible = dist >= 0 and (window == 0 or dist < window)
                in_extent = visible and dist < extent
                if in_extent:
                    col = key - rel_base
                    assert 0 <= col < e_pad
                    vals.append(rel_out[q_idx][h][col])
                else:
                    vals.append(0.0)
            row_h.append(vals)
        result.append(row_h)
    return result


def _ref_onthefly_bias(
    clipped_r: list[list[list[float]]],
    rel_proj: list[list[float]],
    *,
    q_len: int,
    seqlen_k: int,
    is_local: bool,
    block_n: int,
    tokens_per_tile: int,
) -> list[list[list[float]]]:
    """Pure-Python mirror of `_rel_attention_onthefly_kernel` bias + block-skip guard."""
    d_rel = len(rel_proj)
    extent = len(rel_proj[0])
    num_heads = len(clipped_r[0])
    past = seqlen_k - q_len
    window = extent if is_local else 0
    result = [[[0.0] * seqlen_k for _ in range(num_heads)] for _ in range(q_len)]

    num_tiles = (q_len + tokens_per_tile - 1) // tokens_per_tile
    for m_tile in range(num_tiles):
        first_tok = m_tile * tokens_per_tile
        end_tok = min(first_tok + tokens_per_tile, q_len)
        pos_lo = past + first_tok
        pos_hi = past + end_tok - 1
        n_lo = max(pos_lo - (window - 1), 0) // block_n if window > 0 else 0
        n_hi = (min(pos_hi + 1, seqlen_k) + block_n - 1) // block_n
        for n in range(n_lo, n_hi):
            # Exact CTA-uniform block-skip inequality used in _rel_attention_onthefly_kernel.
            if not (pos_lo < (n + 1) * block_n - 1 + extent):
                # Prove no element in this block could ever have dist < extent.
                for q_idx in range(first_tok, end_tok):
                    pos = past + q_idx
                    for key in range(n * block_n, min((n + 1) * block_n, seqlen_k)):
                        assert pos - key >= extent
                continue
            for q_idx in range(first_tok, end_tok):
                pos = past + q_idx
                for key in range(n * block_n, min((n + 1) * block_n, seqlen_k)):
                    dist = pos - key
                    visible = dist >= 0 and (window == 0 or dist < window)
                    in_extent = visible and dist < extent
                    if not in_extent:
                        continue
                    for h in range(num_heads):
                        acc = _f32(0.0)
                        for d in range(d_rel):
                            acc = _f32(acc + _f32(clipped_r[q_idx][h][d] * rel_proj[d][dist]))
                        result[q_idx][h][key] = _bf16_round(acc)
    return result


@pytest.mark.parametrize(
    ("q_len", "seqlen_k", "is_local", "extent", "block_n", "tokens_per_tile"),
    [
        # Decode (SINGLE_TOKEN=True), local window.
        (1, 96, True, 64, 32, 1),
        # Decode (SINGLE_TOKEN=True), full attention with seqlen_k > extent (exercises block-skip).
        (1, 200, False, 64, 32, 1),
        # DSpark verify (q_len=8, SINGLE_TOKEN=False), local window.
        (8, 120, True, 64, 32, 10),
        # DSpark verify (q_len=8, SINGLE_TOKEN=False), full attention past extent.
        (8, 210, False, 64, 32, 10),
        # Multi-tile prefill crossing _SHEAR_TILE=128 boundary, full attention.
        (135, 160, False, 64, 32, 42),
        # Multi-tile prefill crossing _SHEAR_TILE=128 boundary, local window.
        (135, 160, True, 64, 32, 42),
    ],
)
def test_reference_onthefly_rel_bias_exact_equivalence(
    q_len: int,
    seqlen_k: int,
    is_local: bool,
    extent: int,
    block_n: int,
    tokens_per_tile: int,
):
    rng = random.Random(1000 + q_len * 7 + seqlen_k + int(is_local))
    d_rel = 16
    num_heads = 3  # one GQA group
    clipped_r = [
        [[_bf16_round(rng.uniform(-2.0, 2.0)) for _ in range(d_rel)] for _ in range(num_heads)]
        for _ in range(q_len)
    ]
    rel_proj = [
        [_bf16_round(rng.uniform(-1.5, 1.5)) for _ in range(extent)]
        for _ in range(d_rel)
    ]

    stock = _ref_stock_sheared_bias(
        clipped_r, rel_proj, q_len=q_len, seqlen_k=seqlen_k, is_local=is_local
    )
    onthefly = _ref_onthefly_bias(
        clipped_r,
        rel_proj,
        q_len=q_len,
        seqlen_k=seqlen_k,
        is_local=is_local,
        block_n=block_n,
        tokens_per_tile=tokens_per_tile,
    )
    assert onthefly == stock


def _ref_stock_markov_argmax_row(
    base_row: list[float],
    bias_row: list[float],
    softcap: float | None,
    vocab_size: int,
) -> int:
    """Exact mirror of `greedy_argmax(add_softcap(base, bias, softcap)[:, :vocab_size])`."""
    best_val = float("-inf")
    best_idx = 0
    for idx in range(vocab_size):
        x = _bf16_round(_f32(_f32(base_row[idx]) + _f32(bias_row[idx])))
        if softcap is not None and softcap > 0.0:
            sc = _f32(softcap)
            val = _bf16_round(_f32(math.tanh(_f32(x / sc)) * sc))
        else:
            val = x
        if math.isnan(val):
            val = float("-inf")
        if val > best_val:
            best_val = val
            best_idx = idx
    return best_idx


def _ref_fused_two_stage_argmax_row(
    base_row: list[float],
    bias_row: list[float],
    softcap: float | None,
    vocab_size: int,
    *,
    block_v: int = 8,
) -> int:
    """Exact mirror of `_fused_add_softcap_argmax_stage1_kernel` + `stage2_kernel`."""
    num_chunks = (vocab_size + block_v - 1) // block_v
    apply_sc = softcap is not None and softcap > 0.0
    sc = _f32(softcap) if apply_sc else _f32(1.0)
    inv_sc = _f32(1.0 / sc) if apply_sc else _f32(1.0)

    chunk_vals: list[float] = []
    chunk_idxs: list[int] = []
    for chunk_id in range(num_chunks):
        chunk_start = chunk_id * block_v
        vals: list[float] = []
        for lane in range(block_v):
            col = chunk_start + lane
            if col >= vocab_size:
                vals.append(float("-inf"))
                continue
            x = _bf16_round(_f32(_f32(base_row[col]) + _f32(bias_row[col])))
            if apply_sc:
                v = _bf16_round(_f32(math.tanh(_f32(x * inv_sc)) * sc))
            else:
                v = x
            if math.isnan(v):
                v = float("-inf")
            vals.append(v)
        # Leftmost tie-break argmax (Triton tl.argmax(..., tie_break_left=True)).
        c_max = vals[0]
        c_local = 0
        for lane in range(1, block_v):
            if vals[lane] > c_max:
                c_max = vals[lane]
                c_local = lane
        chunk_vals.append(c_max)
        chunk_idxs.append(chunk_start + c_local)

    # Stage 2 across chunks with leftmost tie-break.
    best_chunk = 0
    best_val = chunk_vals[0]
    for c in range(1, num_chunks):
        if chunk_vals[c] > best_val:
            best_val = chunk_vals[c]
            best_chunk = c
    return chunk_idxs[best_chunk]


def test_reference_fused_add_softcap_argmax_exact_equivalence_and_edge_cases():
    rng = random.Random(42)
    vocab_size = 37  # non-multiple of block_v=8 -> 5 chunks with padded tail
    padded_vocab = 48

    # 1. Random rows with huge values in padded tail [vocab_size:padded_vocab] that must be ignored.
    for _ in range(30):
        base = [_bf16_round(rng.uniform(-40.0, 40.0)) for _ in range(padded_vocab)]
        bias = [_bf16_round(rng.uniform(-40.0, 40.0)) for _ in range(padded_vocab)]
        for p in range(vocab_size, padded_vocab):
            base[p] = 1000.0
            bias[p] = 1000.0
        for sc in (30.0, None):
            stock = _ref_stock_markov_argmax_row(base, bias, sc, vocab_size)
            fused = _ref_fused_two_stage_argmax_row(base, bias, sc, vocab_size, block_v=8)
            assert fused == stock
            assert 0 <= fused < vocab_size

    # 2. Saturated softcap tie across chunks: index 9 (chunk 1) and index 29 (chunk 3) both saturate to 30.0.
    base_tie = [0.0] * padded_vocab
    bias_tie = [0.0] * padded_vocab
    base_tie[9] = 180.0   # saturates to bf16(30.0)
    base_tie[29] = 250.0  # also saturates to bf16(30.0); lower index 9 MUST win!
    assert _ref_stock_markov_argmax_row(base_tie, bias_tie, 30.0, vocab_size) == 9
    assert _ref_fused_two_stage_argmax_row(base_tie, bias_tie, 30.0, vocab_size, block_v=8) == 9

    # 3. Within-chunk tie: index 3 and index 6 both equal 12.5 -> index 3 wins.
    base_inner = [-5.0] * padded_vocab
    bias_inner = [0.0] * padded_vocab
    base_inner[3] = 12.5
    base_inner[6] = 12.5
    assert _ref_stock_markov_argmax_row(base_inner, bias_inner, 30.0, vocab_size) == 3
    assert _ref_fused_two_stage_argmax_row(base_inner, bias_inner, 30.0, vocab_size, block_v=8) == 3

    # 4. NaN handling (+inf + -inf = NaN, explicit NaN) treated as -inf; finite negative wins.
    base_nan = [float("nan")] * padded_vocab
    bias_nan = [0.0] * padded_vocab
    base_nan[2] = float("inf")
    bias_nan[2] = float("-inf")
    base_nan[19] = -25.0
    assert _ref_stock_markov_argmax_row(base_nan, bias_nan, 30.0, vocab_size) == 19
    assert _ref_fused_two_stage_argmax_row(base_nan, bias_nan, 30.0, vocab_size, block_v=8) == 19

    # 5. All-NaN / all--inf row deterministically returns index 0 (never out of bounds).
    all_nan = [float("nan")] * padded_vocab
    zeros = [0.0] * padded_vocab
    assert _ref_stock_markov_argmax_row(all_nan, zeros, 30.0, vocab_size) == 0
    assert _ref_fused_two_stage_argmax_row(all_nan, zeros, 30.0, vocab_size, block_v=8) == 0


def test_triton_kernel_modules_parse_cleanly_without_future_annotations():
    sm90_dir = (
        Path(__file__).resolve().parents[1] / "src" / "funding_entity_extractor" / "sm90"
    )
    expected_top_level = {
        "_attention_triton.py": {
            "_qr_clip_only_tokens",
            "_attn_prologue_compact_r_kernel",
            "_qr_clip_only_kernel",
            "_rel_attention_onthefly_kernel",
            "attention_prologue_compact_r",
            "rel_attention_onthefly",
            "rel_decode_attention_onthefly",
        },
        "_logits_triton.py": {
            "_inplace_fp32_softcap_kernel",
            "_fused_add_softcap_argmax_stage1_kernel",
            "_fused_add_softcap_argmax_stage2_kernel",
            "inplace_fp32_softcap_",
            "fused_add_softcap_argmax",
        },
    }
    for filename, required_defs in expected_top_level.items():
        source = (sm90_dir / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                names = [alias.name for alias in node.names]
                assert "annotations" not in names, (
                    f"{filename} must not use `from __future__ import annotations` "
                    "because @triton.jit inspects live tl.constexpr annotations"
                )
        top_defs = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        assert required_defs <= top_defs
