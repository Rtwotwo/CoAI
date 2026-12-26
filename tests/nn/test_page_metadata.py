"""Independent tables, ragged dispatch and atomic publication of private KV.

Compare every physical page ID to the authoritative host leases. Numerical
agreement alone cannot detect an alias that happens to store identical KV.
"""

from dataclasses import replace
import weakref

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Gemma3Processor
from coai.harness import MultimodalHarness
from coai.harness.branch_benchmark import _workload
from coai.nn import page_metadata
from coai.nn.branch_pages import PageHistory
from coai.nn.attention.autoregressive import shared_decode_backend
from coai.nn.page_metadata import profile_page_tables


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and not torch.version.hip else [])


def _session(device="cpu", *, width=37, requests=3, chunk_size=4):
    model, data, ids, sizes = _workload("qwen2_5_vl", device, 107, 11, requests, width)
    h = MultimodalHarness(model, chunk_size=chunk_size)
    return h, h.prepare(data), ids, sizes


def _inspect(batch):
    """Do not retain a loop variable holding a lease in the caller's scope."""
    saved = batch._deltas[0].tables
    assert saved.values.is_contiguous() and saved.values.dtype == torch.int32
    assert saved.values.nbytes == batch.table_bytes
    for depth in range(len(batch.parent.kv.layers)):
        table = saved.layer(depth)
        entries = []
        for index, delta in enumerate(batch._deltas):
            assert delta.index == index and delta.tables is saved
            row = delta.layers[depth]
            fields = [row.start, row.length] + [p.slot for p in row.pages]
            entries.append(fields + [0] * (table.size(1) - len(fields)))
        assert table.tolist() == entries


def _compare(model, expected, actual):
    assert actual.page_stats == expected.page_stats
    assert expected.table_bytes == 0 and actual.lengths == expected.lengths
    assert actual.owners == expected.owners
    _inspect(actual)
    torch.testing.assert_close(actual.logits, expected.logits, atol=0., rtol=0.)
    for i in range(len(expected.logits)):
        old = expected.materialize(model, i)
        new = actual.materialize(model, i)
        torch.testing.assert_close(new.kv.layers, old.kv.layers, atol=0., rtol=0.)
        assert torch.equal(old.key_mask, new.key_mask)
        assert torch.equal(old.next_position, new.next_position)


@pytest.mark.parametrize("device", DEVICES)
def test_stable_rows_transfer_only_commands_and_retire_previous_matrix(monkeypatch, device):
    h, prefix, ids, sizes = _session(device, requests=1)
    options = dict(page_size=4, max_pages=24, table_mode="incremental")
    with shared_decode_backend("cuda" if device == "cuda" else "torch"):
        root = h.fork(prefix, ids, sizes, **options)
        old = weakref.ref(root._deltas[0].tables.values)
        layers = len(prefix.cache.kv.layers)
        # All 10 slots stay live, the 38th token extends the last page.
        def forbidden(*args, **kwargs):
            raise AssertionError("Unexpected full table rebuild")

        with monkeypatch.context() as patch:
            patch.setattr(page_metadata, "_full_payload", forbidden)
            if device == "cuda":
                patch.setattr(page_metadata, "_apply_torch", forbidden)
            with profile_page_tables() as counts:
                child = h.advance(root, ids[:, :1])
        assert counts["transfers"] == 1
        assert counts["encoded_ids"] == 0 and counts["reused_ids"] == 10 * layers
        assert counts["encoded_bytes"] == 4 * (6 * layers + 1) < root.table_bytes
        assert counts["milliseconds"]["patch"] > 0
        _inspect(child)
        del root
        assert old() is None
        assert child.page_stats.live_pages == 10 * layers


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("window", [1, 9, 17])
def test_mixed_owners_shifted_windows_and_ragged_group_order(device, window):
    torch.manual_seed(109)
    cfg = AutoConfig.for_model("gemma3")
    cfg = replace(cfg, text_config=replace(cfg.text_config, sliding_window=window))
    model = AutoModelForImageTextToText.from_config(cfg).eval().to(device)
    image = torch.randn(3, 16, 16, device=device)
    data = Gemma3Processor(cfg)([[[2], image, [8, 9]], [[4, 5]]], device=device)
    h = MultimodalHarness(model, chunk_size=2)
    prefix = h.prepare(data)
    ids = torch.randint(9, 80, (4, 51), device=device)
    options = dict(owners=[1, 0, 0, 1], page_size=3, max_pages=164)
    root = tuple(h.fork(prefix, ids, [48, 47, 51, 43], table_mode=mode, **options)
                 for mode in ("rebuild", "incremental"))
    _compare(model, *root)
    current = root
    with shared_decode_backend("cuda" if device == "cuda" else "torch"):
        for parents, sizes in [
            ([3, 2, 2, 0, 1], [1] * 5),
            ([0, 1, 2, 3], [6, 2, 5, 1]),
            ([2, 1, 0, 0], [1] * 4),
            ([3, 2, 1], [15, 3, 7]),
            ([1, 0, 0], [1] * 3),
        ]:
            extra = torch.randint(7, 87, (len(sizes), max(sizes)), device=device)
            with profile_page_tables() as stats:
                children = tuple(h.advance(b, extra, sizes, parents=parents) for b in current)
            _compare(model, *children)
            assert stats["reused_ids"] > 0
            current = children
        # Return to a snapshot from before any of the local evictions.
        restored = tuple(h.advance(b, ids[:2, :1], parents=[1, 1]) for b in root)
        _compare(model, *restored)
        _compare(model, *current)
        _compare(model, *root)


def test_publish_exception_releases_new_pages_and_restores_parent(monkeypatch):
    h, prefix, ids, sizes = _session(width=39, requests=1)
    root = h.fork(prefix, ids, sizes, page_size=4, max_pages=13, table_mode="incremental")
    before = root.page_stats
    snapshot = root._deltas[0].tables.values.clone()
    apply = page_metadata._apply

    def fail(*args):
        apply(*args)
        raise RuntimeError("failure after table update")

    with monkeypatch.context() as patch:
        patch.setattr(page_metadata, "_apply", fail)
        with pytest.raises(RuntimeError, match="after table") as error:
            h.advance(root, ids.expand(2, -1)[:, :2], parents=[0, 0])
    assert error.value.__traceback__ is not None and root.page_stats == before
    assert torch.equal(root._deltas[0].tables.values, snapshot)
    retry = h.advance(root, ids.expand(2, -1)[:, :2], parents=[0, 0])
    _inspect(retry)
    assert retry.page_stats.live_pages == 13 * len(prefix.cache.kv.layers)


def test_a_retained_row_keeps_only_its_leases_alive():
    h, prefix, ids, sizes = _session(requests=2)
    root = h.fork(prefix, ids, sizes, page_size=4, max_pages=24, table_mode="incremental")
    layer = root._deltas[1].layers[0]
    result = h.advance(root, ids[:1, :1], parents=[0])
    del root
    assert result.page_stats.live_pages == result.page_stats.batch_pages + len(layer.pages)
    del layer
    assert result.page_stats.live_pages == result.page_stats.batch_pages


def test_bad_layer_span_rejected_before_attention():
    h, prefix, ids, sizes = _session(requests=2)
    batch = h.fork(prefix, ids, sizes, page_size=4, max_pages=24, table_mode="incremental")
    rows = [d.layers[0] for d in batch._deltas]
    table = batch._deltas[0].tables
    for values in (table.values.long(), table.values[:1], table.values[:, :1], table.values[:, ::2]):
        view = replace(table, values=values)
        with pytest.raises(ValueError, match="resident page table"):
            PageHistory(rows, tables=view, depth=0).table()


def test_adaptive_short_history_and_scoped_accounting():
    h, prefix, ids, sizes = _session(width=1, requests=1)
    options = dict(page_size=4, max_pages=6, table_mode="incremental")
    root = h.fork(prefix, ids, sizes, **options)
    with profile_page_tables() as first:
        current = h.advance(root, ids)
        with profile_page_tables() as inner:
            h.advance(current, ids)
    assert first["encoded_bytes"] == inner["encoded_bytes"] == root.table_bytes
    assert first["reused_ids"] == first["milliseconds"]["patch"] == 0
    assert first["transfers"] == 1
    assert first["milliseconds"]["transfer"] == 0
    assert first["milliseconds"]["attention"] > 0 and first["milliseconds"]["append"] > 0
    assert current.table_bytes == len(prefix.cache.kv.layers) * 3 * 4
    with pytest.raises(ValueError, match="table_mode"):
        h.fork(prefix, ids, table_mode="unknown")
    with pytest.raises(ValueError, match="page_size"):
        h.generate_branches(prefix, 0, table_mode="incremental")
    with pytest.raises(ValueError, match="storage policy"):
        h.generate_branches(root, 0, **options)
    result = h.generate_branches(prefix, [2, 3], owners=[0, 0], eos_token_id=[], **options)
    normal = h.generate_branches(prefix, [2, 3], owners=[0, 0], eos_token_id=[])
    assert torch.equal(result.tokens, normal.tokens)
    torch.testing.assert_close(result.log_probs, normal.log_probs)
