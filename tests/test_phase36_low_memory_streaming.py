"""Regression checks for bounded projection and staged shard leases."""

from contextlib import contextmanager
from copy import deepcopy
import json
import weakref

import pytest
import torch

from nexus_expanse import cli
from nexus_expanse import shard_stream_assimilation as streaming
from nexus_expanse.donor_assimilation import graft_dense_to_monarch, graft_dense_to_monarch_blockwise
from nexus_expanse.substrate import DirectMonarchLinear


def test_monarch_and_sliced_projections_match_legacy_bits():
    generator = torch.Generator().manual_seed(4701)
    original = DirectMonarchLinear(24, 48, n_blocks=8)
    bounded = deepcopy(original)
    weight = torch.randn((48, 24), generator=generator)
    graft_dense_to_monarch(weight, original)
    graft_dense_to_monarch_blockwise(weight, bounded)
    assert torch.equal(original.b1, bounded.b1)
    assert torch.equal(original.b2, bounded.b2)

    large = torch.randn((263, 269), generator=generator).bfloat16()
    rows = torch.randn((263, 17), generator=generator)
    columns = torch.randn((269, 19), generator=generator)
    assert torch.equal(streaming._right_project(large, columns),
                       streaming._right_project(large, columns, bounded=True))
    assert torch.equal(streaming._left_project(large, rows),
                       streaming._left_project(large, rows, bounded=True))


@pytest.mark.parametrize("fail", [False, True])
def test_staged_lease_frees_tensor_and_shard_before_next_download(tmp_path, monkeypatch, capsys, fail):
    mappings = {"one.weight": "one.safetensors", "two.weight": "two.safetensors"}
    paths, tensor_refs = [], []

    def download(name, directory):
        out = directory / name
        if name == streaming.HF_INDEX:
            out.write_text(json.dumps({"weight_map": mappings}))
        elif name == streaming.HF_TOKENIZER:
            out.write_text("{}")
        else:
            assert all(not path.exists() for path in paths)
            assert all(ref() is None for ref in tensor_refs)
            paths.append(out)
            out.write_bytes(b"offline tensor")
        return out

    class Reader:
        def get_tensor(self, _key):
            value = torch.ones(2, 3)
            tensor_refs.append(weakref.ref(value))
            return value

    @contextmanager
    def reader(_path):
        yield Reader()

    def transform(weight):
        assert torch.isfinite(weight).all()
        if fail:
            raise RuntimeError("projection failed")

    monkeypatch.setattr(streaming, "_hf_source", lambda _repo: (download, "a" * 40))
    monkeypatch.setattr(streaming, "_safetensor_reader", reader)
    stream = streaming.ShardStream(tmp_path, hf_repo="offline/fixture", evict_shards=True)
    transforms = {"one.weight": lambda _value: None, "two.weight": transform}
    if fail:
        with pytest.raises(RuntimeError, match="projection failed"):
            stream.consume(transforms, read_config=dict)
    else:
        stream.consume(transforms, read_config=dict)
    receipt = stream.receipt()
    assert receipt["peak_disk_shards"] == receipt["peak_loaded_shards"] == 1
    assert receipt["leftover_staged_shards"] == 0
    assert receipt["peak_staged_bytes"] == len(b"offline tensor")
    assert receipt["staged_bytes_freed"] == 2 * len(b"offline tensor")
    assert all(ref() is None for ref in tensor_refs)
    assert all(not path.exists() for path in paths)
    log = capsys.readouterr().err
    assert "shard 1/2 one.safetensors evicted" in log
    assert f"shard 2/2 two.safetensors {'failed' if fail else 'evicted'}" in log
    assert "staged_bytes_freed=14 peak_rss_bytes=" in log


def test_evict_cli_propagates_options_and_rejects_unowned_sources(tmp_path):
    args = cli.parser().parse_args(["assimilate-zero-exec", "--hf-repo", "offline/fixture", "--out", "out.pt",
                                   "--evict-shards", "--staging-dir", str(tmp_path)])
    assert args.evict_shards and args.staging_dir == tmp_path
    with pytest.raises(ValueError, match="requires --hf-repo"):
        streaming.assimilate_zero_exec(tmp_path, evict_shards=True)
    with pytest.raises(ValueError, match="requires --evict-shards"):
        streaming.assimilate_zero_exec(hf_repo="offline/fixture", staging_dir=tmp_path)
