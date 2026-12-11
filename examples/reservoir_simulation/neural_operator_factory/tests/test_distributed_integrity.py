# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check collective admission of shared field trajectories from a single-node launch."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
from nof.data import prepared_artifact
from nof.data.prepare import prepare_reservoir_corpus
from nof.field import open_field_dataset

from .reservoir_cli_fixture import FIELD_OVERRIDES, write_simulation_cases
from .test_prepared_field import _compose


def _check_integrity(rank, root, rendezvous):
    from nof.distributed import matching_workers

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=60),
    )
    try:
        manifest = prepared_artifact.load_prepared_manifest(root / "manifest.json")
        paths = {
            case.case_id: (root / case.artifact).resolve() for case in manifest.cases
        }
        with patch.object(
            prepared_artifact, "file_sha256", wraps=prepared_artifact.file_sha256
        ) as hash_file:
            for split in ("train", "val", "test"):
                with matching_workers("field checksum") as receipt:
                    data = open_field_dataset(
                        root,
                        "dense",
                        split=split,
                        verify_split_only=True,
                        shared_verification=True,
                    )
                    receipt["manifest_digest"] = data.manifest.fingerprint
            counts = [
                call.args[0]
                for call in hash_file.call_args_list
                if call.args[0] in paths.values()
            ]

        # The ordinary loader remains safe to call independently on a single rank.
        train_id = manifest.splits["train"][0]
        if rank == 1:
            with patch.object(
                prepared_artifact, "file_sha256", wraps=prepared_artifact.file_sha256
            ) as checked:
                open_field_dataset(root, "dense", split="train", verify_split_only=True)
            assert paths[train_id] in [call.args[0] for call in checked.call_args_list]
        dist.barrier()
        if rank == 0:
            # A harmless trailer changes the SHA256 while leaving the payload readable.
            with paths[manifest.splits["train"][1]].open("ab") as stream:
                stream.write(b"changed")
        dist.barrier()
        with pytest.raises(ValueError, match="artifact digest does not match"):
            with matching_workers("field checksum"):
                open_field_dataset(
                    root,
                    "dense",
                    split="train",
                    verify_split_only=True,
                    shared_verification=True,
                )
        assert sorted(counts) == (sorted(paths.values()) if rank == 0 else [])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo"
)
def test_shared_trajectory_integrity(tmp_path):
    """Visit each case once in split admission and propagate a shared checksum failure."""
    raw, prepared = tmp_path / "sources", tmp_path / "prepared"
    write_simulation_cases(raw, False, count=4)
    prepare_reservoir_corpus(
        _compose(
            "prepare_oil_water",
            [
                *FIELD_OVERRIDES,
                f"case.simulation_root={raw}",
                f"case.corpus_root={prepared}",
                "case.report_steps=[0,1,2,3,4,5]",
                "case.split_sizes=[2,1,1]",
            ],
        )
    )
    mp.spawn(_check_integrity, (prepared, (tmp_path / "rendezvous").as_uri()), nprocs=2)

    # Workers trust the shared digest result only; they still require safe local paths.
    manifest = prepared_artifact.load_prepared_manifest(prepared / "manifest.json")
    record = next(c for c in manifest.cases if c.case_id == manifest.splits["test"][0])
    path = prepared / record.artifact
    outside = path.rename(tmp_path / "external.pt")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        prepared_artifact.verify_prepared_case_artifacts(
            prepared, manifest, split="test", verify_hashes=False
        )
    try:
        path.symlink_to(outside)
    except OSError:
        return  # The filesystem does not allow symlinks.
    with pytest.raises(ValueError, match="outside the artifact root"):
        prepared_artifact.verify_prepared_case_artifacts(
            prepared, manifest, split="test", verify_hashes=False
        )
