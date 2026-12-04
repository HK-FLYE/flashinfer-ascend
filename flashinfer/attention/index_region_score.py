"""Public IRS entry with optional GBSA region indices and live counts."""


def index_region_score(query, weights, key_summary, *, actual_kv_lengths=None,
                       block_table=None, cu_seq_lens=None, mask_mode=0,
                       head_scale=1.0, cache_mode=0, max_region_len=-1,
                       region_size=8, top_k=512, sort_mode=0, return_score=True,
                       return_indices=False, out=None, backend=None, kernel_id=None):
    """Return Score and history IDs, or GBSA-ready indices and counts.

    ``return_indices=True`` requires ``mask_mode=3`` and returns ``(score, idx,
    counts)``. ``idx`` is contiguous int32 ``[G,T,align_up(top_k+1,8)]``.
    Each row holds ascending selected history IDs followed by its current
    region, with ``-1`` padding. ``counts[G,T]`` gives the live prefix length.
    ``return_score=False`` returns an empty Score Tensor in either mode.
    ``out`` supplies the returned pair or triple in the same order.
    """
    import torch
    from flashinfer.aclnn._ops import ensure_registered

    if type(return_indices) is not bool:
        raise ValueError("return_indices must be bool")
    ensure_registered()
    options = dict(actual_kv_lengths=actual_kv_lengths, block_table=block_table,
                   cu_seq_lens=cu_seq_lens, mask_mode=mask_mode, head_scale=head_scale,
                   cache_mode=cache_mode, max_region_len=max_region_len,
                   region_size=region_size, top_k=top_k, sort_mode=sort_mode,
                   return_score=return_score, backend=getattr(backend, "value", backend),
                   kernel_id=kernel_id)
    if out is not None and (not isinstance(out, (tuple, list)) or not out):
        raise ValueError("out must provide the returned pair or triple")
    outputs = torch.ops.flashinfer.index_region_score(
        query, weights, key_summary, return_indices=return_indices, out=[] if out is None else out, **options)
    if out is not None:
        return tuple(out)
    return outputs if return_indices else outputs[:2]


__all__ = ["index_region_score"]
