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

"""Read selected ECLIPSE binary record arrays without scanning their payloads for keys."""

import re
import struct

import numpy as np

_DTYPES = {"INTE": "i4", "REAL": "f4", "DOUB": "f8", "LOGI": "i4", "CHAR": "S8"}


def read_ecl_records(path, wanted, *, reject=()):
    """Read requested binary keywords and seek past unrelated data chunks."""
    with path.open("rb") as stream:
        marker = stream.read(4)
        if marker not in (b"\x00\x00\x00\x10", b"\x10\x00\x00\x00"):
            raise ValueError(f"{path.name}: expected unformatted ECLIPSE binary")
        endian = ">" if marker[0] == 0 else "<"
        stream.seek(0)
        while header := stream.read(24):
            if len(header) != 24:
                raise ValueError(f"{path.name}: truncated keyword header")
            start, key, count, kind, end = struct.unpack(endian + "i8si4si", header)
            key, kind = key.decode("ascii").strip(), kind.decode("ascii")
            if start != 16 or end != 16 or count < 0:
                raise ValueError(f"{path.name}: malformed header for {key}")
            if key in reject:
                raise ValueError(
                    f"{path.name}: unsupported keyword {key} (locally refined grid)"
                )
            if kind in _DTYPES:
                dtype = np.dtype(endian + _DTYPES[kind])
                width = dtype.itemsize
            elif re.fullmatch(r"C\d{3}", kind) and kind != "C000":
                width = int(kind[1:])
                dtype = np.dtype(f"S{width}")
            elif kind == "MESS" and count == 0:
                dtype = np.dtype("u1")
                width = 0
            else:
                raise ValueError(f"{key}: unsupported binary type {kind!r}")
            remaining = count * width
            keep = key in wanted
            if keep and not (
                kind == wanted[key]
                or (wanted[key] == "text" and dtype.kind == "S")
                or (wanted[key] == "float" and dtype.kind == "f")
            ):
                raise ValueError(f"{key}: expected {wanted[key]}, got {kind}")
            data = bytearray() if keep else None
            while remaining:
                begin = stream.read(4)
                size = int.from_bytes(
                    begin, "big" if endian == ">" else "little", signed=True
                )
                if len(begin) != 4 or size <= 0 or size > remaining or size % width:
                    raise ValueError(f"{key}: invalid or truncated data chunk")
                if data is None:
                    stream.seek(size, 1)
                else:
                    data.extend(stream.read(size))
                if stream.read(4) != begin:
                    raise ValueError(f"{key}: truncated or mismatched chunk footer")
                remaining -= size
            if data is not None:
                yield key, np.frombuffer(data, dtype=dtype)


def read_restart_reports(path, split_id, wanted):
    """Yield each report exactly once with its simulator sequence number."""
    records = None
    seqnum = split_id
    for key, array in read_ecl_records(path, wanted, reject={"LGR", "LGRHEADI"}):
        if key == "SEQNUM":
            if array.size != 1 or (split_id is not None and array[0] != split_id):
                raise ValueError(f"{path.name}: inconsistent SEQNUM")
            if records is not None:
                if split_id is not None:
                    raise ValueError(f"{path.name}: multiple reports in split restart")
                yield seqnum, records
            seqnum, records = int(array[0]), {}
        else:
            if records is None:
                if split_id is None:
                    raise ValueError(f"{path.name}: missing unified restart SEQNUM")
                records = {}
            if key in records:
                raise ValueError(f"{path.name}: duplicate {key} in one report")
            records[key] = array
    if records is None:
        raise ValueError(f"{path.name}: no restart reports")
    yield seqnum, records
