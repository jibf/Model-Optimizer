# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Mix-algorithm quantization: apply DIFFERENT quantization algorithms to
DIFFERENT layers in a single model in one library call.

Complements :func:`auto_quantize` by handling the **apply** side of mix-algo
quantization with a user-prescribed per-module assignment, instead of an
LP-driven search over recipes. Reuses the same machinery — ``QuantRecipeHparam``
from :mod:`modelopt.torch.quantization.algorithms`, deferred-fold semantics,
and ``mtq.calibrate`` dispatch — but with a per-pass mask that ensures each
algorithm's calibration only touches its own assigned modules. This matters
for algorithms that destructively modify ``weight.data`` (e.g. GPTQ's OBQ
rounding): without masking, a GPTQ pass would also round the attention
weights even if those layers are assigned to SmoothQuant.


## Public API

* :func:`mix_algo_quantize` — single entry point.
* :func:`make_gptq_int4_format` — convenience builder for an INT4 GPTQ
  blockwise format with paper-faithful defaults.


## Supported algorithms

Method strings accepted in a recipe's ``"algorithm": {"method": ...}`` field
mirror :data:`modelopt.torch.quantization.model_quant._AUTO_QUANTIZE_SUPPORTED_ALGORITHMS`
(minus ``local_hessian``):

  - ``None``         — no calibration; layer stays FP16 (built-in NONE recipe)
  - ``"max"``        — per-tensor / per-channel weight max calibration
  - ``"mse"``        — minimize MSE between FP and quantized output
  - ``"smoothquant"``— W8A8 channel-wise scale migration
  - ``"awq_lite"``   — Activation-aware Weight Quant (lite search)
  - ``"awq_full"``   — AWQ with full search (slower)
  - ``"awq_clip"``   — AWQ with clip-based search
  - ``"gptq"``       — paper-faithful GPTQ; **requires** ``actorder=True`` for
    INT4 group quantization (see Caveats)


## Quick examples

### 2-algo: attn=SmoothQuant INT8, mlp=GPTQ INT4

    import modelopt.torch.quantization as mtq

    mtq.mix_algo_quantize(
        model,
        quantization_formats=[
            ("SQ_INT8",   "INT8_SMOOTHQUANT_CFG"),       # preset string
            ("GPTQ_INT4", mtq.make_gptq_int4_format()),  # helper
        ],
        per_module_assignment={
            "*self_attn*": "SQ_INT8",
            "*mlp*":       "GPTQ_INT4",
            # lm_head defaults to FP16 (see disabled_layers)
        },
        forward_loop=fl,
    )

### 3-algo: SQ on attn, AWQ on mlp gate/up, GPTQ on mlp down

    mtq.mix_algo_quantize(
        model,
        quantization_formats=[
            ("SQ_INT8",   "INT8_SMOOTHQUANT_CFG"),
            ("AWQ_INT4",  "INT4_AWQ_CFG"),
            ("GPTQ_INT4", mtq.make_gptq_int4_format()),
        ],
        per_module_assignment={
            "*self_attn*":      "SQ_INT8",
            "*mlp.gate_proj":   "AWQ_INT4",
            "*mlp.up_proj":     "AWQ_INT4",
            "*mlp.down_proj":   "GPTQ_INT4",
        },
        forward_loop=fl,
    )

### Custom format dict (override block size / percdamp)

    import copy
    custom_gptq = {
        **copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG),
        "algorithm": {"method": "gptq", "actorder": True,
                      "block_size": 64, "percdamp": 0.005},
    }
    mtq.mix_algo_quantize(
        model,
        quantization_formats=[("MY_GPTQ", custom_gptq)],
        per_module_assignment={"*mlp*": "MY_GPTQ"},
        forward_loop=fl,
    )


## Pattern matching rules (``per_module_assignment``)

* Patterns are :mod:`fnmatch` globs — ``*`` is a multi-segment wildcard
  (matches dots).
* Evaluated in **dict insertion order**; **first match wins**. Put specifics
  BEFORE catch-alls. ``{"*": "FOO", "*self_attn*": "BAR"}`` makes BAR
  unreachable.
* Map a pattern to a format name (str) → that format applies.
* Map a pattern to ``None`` → matched layers stay FP16.
* Modules not matched by any pattern → also FP16.


## Defaults

* ``disabled_layers=["*lm_head*"]`` — matches lm_head (and variants whose
  names contain "lm_head"). Pass an explicit list to override.
* ``grouping_rules=None`` — no grouping; each linear gets its own per-recipe
  choice (recommended for research). Pass ``[]`` to be explicit, or pass a
  list of regex strings to enable grouping (e.g.
  ``[r"^(.*?)\\.(q_proj|k_proj|v_proj)$", r"^(.*?)\\.(gate_proj|up_proj)$"]``
  for TRTLLM q/k/v + gate/up fusion at deploy).
* ``verbose=True`` — prints per-format calibration progress + final
  assignment counts.


## Caveats / hard requirements

1. **GPTQ + INT4 group quantization requires ``actorder=True``.**
   ``actorder=False`` with ``block_sizes={-1: N}`` is a known degenerate
   regime in modelopt (PPL ~140 vs ~14 on Llama-3.2-1B INT4). The library
   raises :class:`ValueError` if you set actorder=False with group quant.

2. **AWQ + SmoothQuant on the same layer is mechanically incompatible.**
   Both fold a per-channel scale into ``weight.data`` (via the same
   :func:`apply_pre_quant_scale_and_smooth` path). Double-folding corrupts.
   The pattern API enforces "one format per module" by construction.

3. **GPTQ destructively modifies ``weight.data``** via OBQ rounding. The
   per-pass mask ensures GPTQ only touches modules assigned to its format;
   other modules' weights are untouched.

4. **Pattern misses do not raise** — they default to FP16. Watch the
   profiler's ``compute_quantization_coverage`` output to surface
   unintended fallbacks.

5. **``forward_loop`` is invoked once per format.** It must be deterministic
   (same data each invocation).

6. **Save/load**: ``mto.save(model, path)`` + ``mto.restore(fresh_model, path)``
   round-trips bit-exactly (verified on 3-algo mix on Llama-3.2-1B). The
   saved file contains FP16 weights + ``_amax`` + ``_pre_quant_scale`` + the
   auto_quantize mode chain.


## Internal mechanism

  1. ``apply_mode(model, mode="auto_quantize")`` — wraps each linear with
     ``input_quantizer`` / ``weight_quantizer`` / ``output_quantizer`` slots.
  2. For each declared format, instantiate a :class:`QuantRecipeHparam` per
     linear via :meth:`AutoQuantizeGradientSearcher.insert_hparams_after_merge_rules`.
     This pre-creates per-recipe :class:`TensorQuantizer` instance sets and
     stores them in ``hparam._all_quantizer_choices[recipe][module]``.
  3. **Per-pass mask calibration** — for each format, set ``hparam.active``
     to that format ONLY for modules assigned to it; other hparams are set
     to NONE (disabled). Then call :func:`calibrate`. The algorithm runs
     only on its assigned modules.
  4. **Final assignment** — set each hparam.active to its assigned format,
     swapping in the pre-calibrated quantizer instances. Tag each module
     with ``_mca_algo`` so downstream tools (e.g. MSE-aware profilers) can
     identify per-layer algorithms.
  5. **Global fold** — :meth:`QuantRecipe.fold_pqs_to_weights` folds
     ``pre_quant_scale`` from input/weight quantizer into ``weight.data``
     for SmoothQuant/AWQ-style layers. Idempotent on layers that have no
     pre_quant_scale (e.g. GPTQ-only layers).

The per-pass mask is the key correctness mechanism that distinguishes this
from :func:`auto_quantize`'s ``before_search``. The latter sets ALL hparams
to the same recipe per pass — fine for max-calibration algorithms, but for
GPTQ this means OBQ-rounds attention weights too, which the final
``hparam.active = chosen`` swap can't undo (the weight buffer is already
modified). Per-pass masking respects the layout from the start, matching
paper-faithful "sequential-prefix Hessian" semantics for GPTQ.
"""
from __future__ import annotations

import copy
import fnmatch
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from modelopt.torch.opt.conversion import apply_mode
from modelopt.torch.opt.utils import named_hparams

from . import config as _config
from .algorithms import (
    AutoQuantizeGradientSearcher,
    QuantRecipe,
    QuantRecipeHparam,
)
from .conversion import set_quantizer_by_cfg
from .mode import QuantizeModeRegistry
from .model_quant import calibrate

__all__ = [
    "make_gptq_int4_format",
    "mix_algo_quantize",
]

_SUPPORTED_ALGORITHMS = {
    None, "max", "mse", "smoothquant",
    "awq_lite", "awq_full", "awq_clip", "gptq",
}
_DEFAULT_DISABLED_LAYERS = ["*lm_head*"]


def _algo_method(recipe: QuantRecipe) -> str | None:
    algo = recipe.config.algorithm
    if isinstance(algo, dict):
        return algo.get("method")
    return algo


def _validate_format(name: str, recipe: QuantRecipe) -> None:
    method = _algo_method(recipe)
    if method not in _SUPPORTED_ALGORITHMS:
        raise ValueError(
            f"Format {name!r} has unsupported algorithm {method!r}. "
            f"Supported: {sorted(_SUPPORTED_ALGORITHMS, key=str)}"
        )
    # GPTQ + group quantization needs actorder=True (mandatory; actorder=False
    # is a degenerate regime).
    if method == "gptq":
        algo = recipe.config.algorithm
        if isinstance(algo, dict):
            actorder = algo.get("actorder")
            quant_cfg = recipe.config.quant_cfg
            has_groups = any(
                isinstance(getattr(v, "block_sizes", None), dict)
                for v in quant_cfg.values()
            )
            if has_groups and not actorder:
                raise ValueError(
                    f"Format {name!r}: GPTQ with block_sizes (group quantization) "
                    f"requires actorder=True. actorder=False is a known degenerate "
                    f"regime in modelopt (PPL ~140 vs ~14 on Llama-1B INT4)."
                )


def _build_recipes(
    quantization_formats: list[tuple[str, str | dict[str, Any]]]
) -> dict[str, QuantRecipe]:
    name_to_recipe: dict[str, QuantRecipe] = {}
    for name, spec in quantization_formats:
        if not isinstance(name, str) or not name:
            raise ValueError(f"Format name must be a non-empty str, got {name!r}")
        if name in name_to_recipe:
            raise ValueError(f"Duplicate format name {name!r}")
        if isinstance(spec, str):
            recipe = QuantRecipe(quant_cfg=spec)
        elif isinstance(spec, dict):
            recipe = QuantRecipe(quant_cfg=spec, name=name)
        else:
            raise ValueError(
                f"Format {name!r}: spec must be a preset name (str) or a config "
                f"dict, got {type(spec).__name__}"
            )
        _validate_format(name, recipe)
        name_to_recipe[name] = recipe
    if not name_to_recipe:
        raise ValueError("`quantization_formats` must not be empty")
    return name_to_recipe


def _resolve_pattern(name: str, assignment: dict[str, str | None]) -> str | None:
    """Find first fnmatch pattern in assignment matching `name`. Returns
    the format name (or None for FP16) if matched, else sentinel '__unmatched__'.
    """
    for pattern, fmt_name in assignment.items():
        if fnmatch.fnmatch(name, pattern):
            return fmt_name
    return "__unmatched__"


def _module_name_from_hparam_name(hp_name: str) -> str:
    """`named_hparams` returns names like 'model.layers.0.mlp.gate_proj.quant_recipe';
    strip the trailing '.quant_recipe' to get the module path."""
    suffix = ".quant_recipe"
    if hp_name.endswith(suffix):
        return hp_name[: -len(suffix)]
    return hp_name


def mix_algo_quantize(
    model: nn.Module,
    *,
    quantization_formats: list[tuple[str, str | dict[str, Any]]],
    per_module_assignment: dict[str, str | None],
    forward_loop: Callable[[nn.Module], None],
    disabled_layers: list[str] | None = None,
    grouping_rules: list[str] | None = None,
    verbose: bool = True,
) -> nn.Module:
    """Apply per-module mixed-algorithm quantization.

    Args:
        model: An unquantized HuggingFace-style model. Must be on a CUDA
            device for calibration to work.
        quantization_formats: List of (name, preset_or_dict). Each entry
            declares one quantization recipe addressable by `name`.
            preset_or_dict is either a preset string from
            :mod:`modelopt.torch.quantization.config`
            (e.g. "INT8_SMOOTHQUANT_CFG", "INT4_AWQ_CFG",
            "INT4_BLOCKWISE_WEIGHT_ONLY_CFG", "FP8_DEFAULT_CFG") or a full
            quant config dict (typically ``copy.deepcopy(preset)`` with the
            ``"algorithm"`` key overridden — e.g. switch INT4_BLOCKWISE to
            GPTQ via ``algorithm={"method": "gptq", ...}``).
            Each format's algorithm must be in the supported set
            (smoothquant / awq_lite / awq_full / awq_clip / gptq / max / mse).
        per_module_assignment: Map fnmatch pattern → format name. Patterns
            evaluated in dict insertion order; first match wins. Map a
            pattern to None to leave matched modules in FP16. Modules not
            matched by any pattern are also FP16. NOTE: pattern misses do
            NOT raise; combine with a profiler that lists unquantized
            layers to surface unintended FP16 fallbacks.
        forward_loop: Calibration callable, signature ``(model) -> None``.
            Invoked once per format. Must be deterministic across calls
            (same data each invocation).
        disabled_layers: Extra fnmatch patterns to force FP16 (default
            ``["*lm_head*"]``). These layers get a NONE recipe (no
            quantization candidates) regardless of `per_module_assignment`.
        grouping_rules: Regex patterns that group linears so they share a
            recipe choice. Default None = no grouping (fully per-module
            flexibility). Pass ``[]`` to be explicit, or pass a list of
            regex strings to enable grouping for TRTLLM fusion at deploy.
        verbose: Print per-format calibration progress + final assignment
            counts.

    Returns:
        The quantized model (modified in place; also returned for chaining).
        State is compatible with ``mto.save`` / ``mto.restore`` for offline
        eval.

    Raises:
        ValueError: if a format references an unsupported algorithm, if
            GPTQ + group quantization is configured with actorder=False,
            if `per_module_assignment` references a non-existent format
            name, or if `quantization_formats` is empty.

    Example (3 algorithms, save/load verified):
        import modelopt.torch.quantization as mtq
        import modelopt.torch.opt as mto

        mtq.mix_algo_quantize(
            model,
            quantization_formats=[
                ("SQ_INT8",   "INT8_SMOOTHQUANT_CFG"),
                ("AWQ_INT4",  "INT4_AWQ_CFG"),
                ("GPTQ_INT4", mtq.make_gptq_int4_format(actorder=True)),
            ],
            per_module_assignment={
                "*self_attn*":      "SQ_INT8",
                "*mlp.gate_proj":   "AWQ_INT4",
                "*mlp.up_proj":     "AWQ_INT4",
                "*mlp.down_proj":   "GPTQ_INT4",
            },
            forward_loop=fl,
        )
        mto.save(model, "/path/to/state.pt")  # round-trips bit-exactly
    """
    if disabled_layers is None:
        disabled_layers = list(_DEFAULT_DISABLED_LAYERS)

    name_to_recipe = _build_recipes(quantization_formats)
    recipe_none = QuantRecipe(quant_cfg=None)

    for pattern, fmt_name in per_module_assignment.items():
        if fmt_name is None:
            continue
        if fmt_name not in name_to_recipe:
            raise ValueError(
                f"Pattern {pattern!r} → format {fmt_name!r} is not declared in "
                f"`quantization_formats`. Declared: {list(name_to_recipe)}"
            )

    if verbose:
        print("[mix_algo] Wrapping model with auto_quantize mode")
    model = apply_mode(model, mode="auto_quantize", registry=QuantizeModeRegistry)
    set_quantizer_by_cfg(model, {"*": {"enable": False}})

    # `None` means "no grouping" (per docstring). We must explicitly set
    # `[]` here, because the class default `quant_grouping_rules` is a list
    # of 6 modelopt regexes (q/k/v share, gate/up share, etc.) — leaving the
    # attribute unset would silently inherit those, breaking per-module
    # flexibility AND silently dropping `_mca_algo` tags on the non-canonical
    # member of each group (e.g. up_proj when gate_proj is the canonical key).
    searcher = AutoQuantizeGradientSearcher()
    searcher.quant_grouping_rules = grouping_rules if grouping_rules is not None else []
    searcher.model = model
    searcher.insert_hparams_after_merge_rules(
        model,
        quant_recipes=list(name_to_recipe.values()),
        disabled_layers=disabled_layers,
    )

    def get_recipe_for(hp_name: str) -> QuantRecipe:
        module_name = _module_name_from_hparam_name(hp_name)
        match = _resolve_pattern(module_name, per_module_assignment)
        if match == "__unmatched__" or match is None:
            return recipe_none
        return name_to_recipe[match]

    # Per-pass mask calibration ----------------------------------------------
    QuantRecipe.disable_folding_pqs_to_weights()

    for fmt_name, recipe in name_to_recipe.items():
        n_active = 0
        for hp_name, hparam in named_hparams(model, configurable=True):
            if not isinstance(hparam, QuantRecipeHparam):
                continue
            if get_recipe_for(hp_name) == recipe:
                hparam.active = recipe
                n_active += 1
            else:
                hparam.active = recipe_none

        if n_active == 0:
            if verbose:
                print(f"[mix_algo] Skipping {fmt_name}: no modules assigned")
            continue

        if verbose:
            print(f"[mix_algo] Calibrating {fmt_name} ({n_active} hparam attachments)")
        t0 = time.time()
        calibrate(model, algorithm=recipe.config.algorithm, forward_loop=forward_loop)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if verbose:
            print(f"[mix_algo]   took {time.time() - t0:.1f}s")

    # Final per-module assignment -------------------------------------------
    # Tag each module with `_mca_algo` (the algorithm method name) so
    # downstream tools (e.g. an MSE-aware profiler) can detect that a layer
    # was, say, GPTQ-quantized — relevant because GPTQ rounds weights onto
    # the quantization grid in place, making naive ``||W - fake_quant(W)||``
    # collapse to ~0 and lose its meaning as a sensitivity signal.
    counts: dict[str, int] = {}
    for hp_name, hparam in named_hparams(model, configurable=True):
        if not isinstance(hparam, QuantRecipeHparam):
            continue
        recipe = get_recipe_for(hp_name)
        hparam.active = recipe
        # Tag every underlying module in the group (when `grouping_rules` is
        # non-empty, one hparam covers multiple modules — `named_hparams`
        # yields it only under the first registered name, so iterating
        # `hparam.quant_modules` is the only way to reach all members).
        algo = _algo_method(recipe)
        for m in hparam.quant_modules:
            m._mca_algo = algo
        key = "FP16" if recipe == recipe_none else str(recipe)
        counts[key] = counts.get(key, 0) + 1

    if verbose:
        print("[mix_algo] Final assignment:")
        for k, v in sorted(counts.items()):
            print(f"[mix_algo]   {k}: {v}")

    if verbose:
        print("[mix_algo] Folding pre_quant_scale to weights")
    QuantRecipe.fold_pqs_to_weights(model)

    return model


def make_gptq_int4_format(
    *,
    block_size: int = 128,
    percdamp: float = 0.01,
    actorder: bool = True,
    true_sequential: bool = True,
) -> dict[str, Any]:
    """Build a GPTQ INT4 blockwise weight-only config dict.

    Convenience wrapper that takes :data:`INT4_BLOCKWISE_WEIGHT_ONLY_CFG`
    (which uses ``algorithm="max"``) and replaces the algorithm with GPTQ +
    paper-faithful defaults. Use directly as a `quantization_formats` entry:

        ("GPTQ_INT4", make_gptq_int4_format())

    Args:
        block_size: OBQ column-block size (default 128, matches IST-DASLab
            paper).
        percdamp: Percentage of avg Hessian diagonal for damping
            (default 0.01).
        actorder: Permute weight columns by Hessian-diagonal magnitude
            during OBQ. **MUST be True** for INT4 group quantization;
            False is a degenerate regime (PPL ~140 vs ~14 on Llama-1B).
            Exposed only to allow ablation studies.
        true_sequential: Reserved for future use; currently a no-op in
            modelopt (warns at calibration time). Leave True for
            forward-compat.

    Returns:
        A `quant_config` dict ready to pass as a format entry. Quant cfg
        is INT4 weight-only with ``block_sizes={-1: 128}``, all activations
        disabled, lm_head/output disabled by the underlying preset.
    """
    cfg = copy.deepcopy(_config.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    cfg["algorithm"] = {
        "method": "gptq",
        "percdamp": percdamp,
        "block_size": block_size,
        "actorder": actorder,
        "true_sequential": true_sequential,
    }
    return cfg
