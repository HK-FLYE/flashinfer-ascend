"""IRS optional GBSA outputs keep the legacy Torch and C contracts explicit."""

from dataclasses import replace

import pytest
import torch

from flashinfer.operators.attention.index_region_score.operator import infer, torch_declarations


def arguments(**options):
    values = dict(query=torch.empty((32, 1, 4, 256), dtype=torch.bfloat16),
                  weights=torch.empty((32, 1, 4), dtype=torch.float32),
                  key_summary=torch.empty((1024, 1, 256), dtype=torch.bfloat16),
                  actual_kv_lengths=torch.empty((8,), dtype=torch.int32),
                  block_table=None, cu_seq_lens=torch.empty((9,), dtype=torch.int32),
                  mask_mode=3, head_scale=1.0, cache_mode=0, max_region_len=-1,
                  region_size=8, top_k=512, sort_mode=0, return_score=True)
    values.update(options)
    return values


def test_gbsa_shape_and_empty_score_are_independent():
    original = infer(arguments(), None)
    assert [o.shape for o in original.outputs] == [(1, 32, 1024), (1, 32, 512), (0,), (0,)]
    fused = infer(arguments(return_indices=True, return_score=False), None)
    assert [o.shape for o in fused.outputs] == [(0,), (1,), (1, 32, 520), (1, 32)]
    assert "return_indices" not in fused.attributes
    # Partial K and multi-group cases use the same physical alignment rule.
    many = arguments(return_indices=True, top_k=7)
    many.update(query=torch.empty((32, 4, 4, 256), dtype=torch.bfloat16),
                weights=torch.empty((32, 4, 4), dtype=torch.float32))
    assert [o.shape for o in infer(many, None).outputs][-2:] == [(4, 32, 8), (4, 32)]


def test_gbsa_requires_causal_position_metadata():
    with pytest.raises(ValueError, match="mask_mode=3"):
        infer(arguments(return_indices=True, mask_mode=0, actual_kv_lengths=None), None)
    with pytest.raises(ValueError, match="must be bool"):
        infer(arguments(return_indices=1), None)


def test_gbsa_rejects_strided_index_output():
    storage = torch.empty((1, 32, 1040), dtype=torch.int32)
    with pytest.raises(ValueError, match="must be contiguous"):
        infer(arguments(return_indices=True, return_score=False, out=(
            torch.empty(0), storage[..., ::2], torch.empty((1, 32), dtype=torch.int32))), None)


def test_public_wrapper_routes_output_option(monkeypatch):
    from flashinfer.aclnn import _ops
    from flashinfer.attention.index_region_score import index_region_score

    monkeypatch.setattr(_ops, "ensure_registered", lambda: None)
    def dispatch(*args, return_indices, out, **kwargs):
        return args

    monkeypatch.setattr(torch.ops.flashinfer, "index_region_score", dispatch, raising=False)
    tensors = (object(), object(), object())
    assert index_region_score(*tensors) == tensors[:2]
    assert index_region_score(*tensors, return_indices=True) == tensors
    assert index_region_score(*tensors, return_indices=True, out=tensors) == tensors
    with pytest.raises(ValueError, match="return_indices must be bool"):
        index_region_score(*tensors, return_indices=1)
    with pytest.raises(ValueError, match="pair or triple"):
        index_region_score(*tensors, out=[])


def test_one_torch_schema_dispatches_both_output_contracts(monkeypatch):
    from flashinfer.operators import runtime

    (declaration,) = torch_declarations()
    assert declaration.name == "flashinfer::index_region_score"
    op = torch.library.custom_op("flashinfer_irs_test::index_region_score", declaration.device_impl,
                                 mutates_args=declaration.mutates_args, schema=declaration.schema)
    op.register_fake(declaration.meta_impl)
    monkeypatch.setattr(runtime, "allocate_output", lambda _: pytest.fail("fake out allocated a device buffer"))
    call = {name: value.to("meta") if isinstance(value, torch.Tensor) else value
            for name, value in arguments(return_score=False).items()}
    for enabled, shapes in ((False, [(0,), (1, 32, 512), (0,)]), (True, [(0,), (1, 32, 520), (1, 32)])):
        outputs = op(**call, return_indices=enabled, out=[])
        assert [tuple(t.shape) for t in outputs] == shapes
        provided = outputs if enabled else outputs[:2]
        placeholders = op(**call, return_indices=enabled, out=provided)
        assert [t.numel() for t in placeholders] == [0, 0, 0]
        with pytest.raises(ValueError, match="pair or triple"):
            op(**call, return_indices=enabled, out=provided[:-1])


def test_one_torch_schema_supports_functionalization(monkeypatch):
    from flashinfer.operators import runtime

    def fake_execution(name, arguments, **options):
        _, invocation = runtime.metadata(name, arguments)
        if arguments["out"] is None:
            return tuple(runtime.allocate_output(spec).zero_() for spec in invocation.outputs)
        for output in arguments["out"]:
            output.zero_()

    monkeypatch.setattr(runtime, "execute", fake_execution)
    (declaration,) = torch_declarations()
    op = torch.library.custom_op("flashinfer_irs_test::index_region_score_aot", declaration.device_impl,
                                 mutates_args=declaration.mutates_args, schema=declaration.schema)
    op.register_fake(declaration.meta_impl)
    call = arguments(return_score=False)
    for enabled, provided in ((False, []), (True, []),
                              (True, [torch.empty(0), torch.empty((1, 32, 520), dtype=torch.int32),
                                      torch.empty((1, 32), dtype=torch.int32)])):
        torch.library.opcheck(op, (), dict(call, return_indices=enabled, out=provided))


def test_fused_out_rejects_alias_overlapping_strided_score():
    (declaration,) = torch_declarations()
    storage = torch.empty(1, 32, 2048)
    score = storage[..., ::2]
    ids = storage.flatten().view(torch.int32)[32768:49408].view(1, 32, 520)
    counts = torch.empty((1, 32), dtype=torch.int32)
    with pytest.raises(ValueError, match="overlap"):
        declaration.device_impl(**arguments(), return_indices=True, out=(score, ids, counts))


def test_native_recipe_allows_paired_null_gbsa_outputs():
    from flashinfer.ascendc.attention.index_region_score.implementation import IMPLEMENTATION

    parameters = IMPLEMENTATION.native.tensors
    assert [p.name for p in parameters][-2:] == ["gbsa_idx", "gbsa_counts"]
    assert all(p.optional and p.role == "output" for p in parameters[-2:])
    from flashinfer.jit.tensor_adapter import _reject_output_overlap
    _reject_output_overlap(parameters[-2:], (None, None))


def test_admission_converts_disabled_optional_output_slots_to_none(monkeypatch):
    from flashinfer.ascendc.attention.index_region_score import runner

    observed = []
    monkeypatch.setattr(runner, "native_admission", lambda recipe, signature: observed.append(signature) or ())
    shapes = ((32, 1, 4, 256), (32, 1, 4), (1024, 1, 256), (8,), (), (9,),
              (0,), (1, 32, 512), (0,), (0,))
    # The adapter only uses dataclass replacement and tensor metadata here.
    from dataclasses import make_dataclass
    Signature = make_dataclass("Signature", ("shapes", "dtypes", "physical_layouts", "specializations"))
    signature = Signature(shapes, ("bfloat16", "float32", "bfloat16", "int32", "none", "int32",
                                    "float32", "int32", "int32", "int32"), ("ND",) * 10,
                          (("attribute.return_score", "False"),))
    assert runner.admission(None, signature) == ()
    assert observed[0].shapes[-4] == (1,)
    assert observed[0].dtypes[-2:] == ("none", "none")
    assert runner.admission(None, replace(signature, shapes=shapes[:-1] + ((1, 32),)))


def test_generated_cann_optional_output_names_are_checked_exactly(tmp_path):
    from csrc.cmake.operator.aclnn_adapter import workspace_signature

    recipe = dict(host_entry="aclnnFiIndexerRegionScoreV2", tensor_parameters=[
        dict(name="query", role="input"),
        dict(name="output", role="output"),
        dict(name="selected_region_ids", role="output"),
        dict(name="gbsa_idx", role="output", optional=True),
        dict(name="gbsa_counts", role="output", optional=True),
    ])
    header = tmp_path / "aclnn_fi_indexer_region_score_v2.h"
    content = """aclnnStatus aclnnFiIndexerRegionScoreV2GetWorkspaceSize(
        const aclTensor *query, aclTensor *outputOut,
        aclTensor *selectedRegionIdsOut, aclTensor *gbsaIdxOutOptional,
        aclTensor *gbsaCountsOutOptional, uint64_t *workspaceSize,
        aclOpExecutor **executor);"""
    header.write_text(content)
    assert workspace_signature(recipe, tmp_path)[0] == header
    header.write_text(content.replace("gbsaIdxOutOptional", "gbsaCountsOutOptional", 1))
    with pytest.raises(ValueError, match="does not match NativeBinding"):
        workspace_signature(recipe, tmp_path)
