"""Compare retained multimodal batches with unpadded reference histories.

Visibility and rotary time are different quantities. Key comparisons use
chronological visible indices. Cursor comparisons use the native model's
next text coordinate, even when it differs from the number of keys.

https://arxiv.org/abs/2502.13923
https://arxiv.org/abs/2511.21631
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
"""

import torch


_TOL = 3e-5


def _error(actual, target):
    torch.testing.assert_close(actual, target, atol=_TOL, rtol=_TOL)
    return float((actual - target).abs().max())


def _check(batch, gold, suffix_mask=None):
    """Match all visible K and V at their chronological indices, including after compaction."""
    kv_error = logit_error = 0.
    recurrent = {}
    visited = []
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        for lane, row in enumerate(group.rows):
            logits, reference = gold[row]
            mask = cache.key_mask[lane]
            length = batch.plan.lengths[row]
            start = group.width - length if batch.padding_side == "left" else 0
            expected_mask = mask.new_zeros(group.width + batch.appended)
            expected_mask[start:start + length] = True
            if batch.appended:
                expected_mask[group.width:] = True if suffix_mask is None else suffix_mask[row]
            torch.testing.assert_close(mask, expected_mask)
            if int(mask.sum()) != reference.length:
                raise AssertionError("Visible history has an unexpected length")
            torch.testing.assert_close(cache.next_position[lane], reference.next_position[0])
            logit_error = max(logit_error, _error(batch.logits[row], logits[0]))
            for planes, expected in zip(cache.kv.layers, reference.kv.layers, strict=True):
                if planes.keys() != expected.keys():
                    raise AssertionError("State fields differ from the independent history")
                if "memory" in expected:
                    # There is no time axis in the FP32 state. The trailing
                    # convolution dimension is a fixed halo of valid samples.
                    for name in expected:
                        delta = _error(planes[name][lane], expected[name][0])
                        recurrent[name] = max(recurrent.get(name, 0.), delta)
                    continue
                for name in ("key", "value"):
                    delta = _error(planes[name][lane, :, mask], expected[name][0])
                    kv_error = max(kv_error, delta)
            visited.append(row)
    if sorted(visited) != list(range(len(gold))):
        raise AssertionError("Every request must be delivered exactly once")
    return {"kv": kv_error, "logits": logit_error, **recurrent}
