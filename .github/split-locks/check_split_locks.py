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

"""Fail a PR that changes files a split-out library now owns.

Each ``*.toml`` in ``.github/split-locks/`` is a physicsnemo-splitter manifest.
Its ``[[map]]`` ``from`` paths (a trailing ``/`` means a directory) have moved to
``NVIDIA/physicsnemo-<library>``; changes to them belong there. Locks are read
from the base commit, so a PR cannot unlock paths for itself.

Usage: check_split_locks.py BASE HEAD
       check_split_locks.py --self-test
"""

import subprocess
import sys
import tomllib

LOCK_DIR = ".github/split-locks"


def git(*args: str) -> str:
    """Run git and return stdout."""
    return subprocess.run(  # noqa: S603 -- fixed git argv, no shell
        ["git", *args],  # noqa: S607 -- git from the runner's PATH
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def parse_lock(text: str) -> tuple[str, list[str]]:
    """Return ``(library, from_paths)`` from a splitter manifest."""
    data = tomllib.loads(text)
    return data["library"], [m["from"] for m in data["map"]]


def owner(path: str, locks: dict[str, list[str]]) -> str | None:
    """Return the library that owns ``path``, or None."""
    for library, paths in locks.items():
        for p in paths:
            if path == p or (p.endswith("/") and path.startswith(p)):
                return library
    return None


def locks_at(rev: str) -> dict[str, list[str]]:
    """Read every lock manifest as it is at ``rev``."""
    names = git("ls-tree", "--name-only", f"{rev}:{LOCK_DIR}").split()
    locks = {}
    for name in names:
        if name.endswith(".toml"):
            library, paths = parse_lock(git("show", f"{rev}:{LOCK_DIR}/{name}"))
            locks[library] = paths
    return locks


def self_test() -> None:
    """Check the path matching on a small example."""
    library, paths = parse_lock(
        'library = "core"\n'
        '[[map]]\nfrom = "physicsnemo/__init__.py"\nto = "src/physicsnemo/__init__.py"\n'
        '[[map]]\nfrom = "physicsnemo/core/"\nto = "src/physicsnemo/core/"\n'
    )
    locks = {library: paths}
    assert owner("physicsnemo/core/module.py", locks) == "core"  # noqa: S101
    assert owner("physicsnemo/__init__.py", locks) == "core"  # noqa: S101
    assert owner("physicsnemo/core_extra.py", locks) is None  # noqa: S101
    assert owner("physicsnemo/__init__.pyi", locks) is None  # noqa: S101
    assert owner("physicsnemo/mesh/mesh.py", locks) is None  # noqa: S101
    print("self-test passed")


def main() -> int:
    """Compare BASE...HEAD against the locks at BASE."""
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    base, head = sys.argv[1:3]
    try:
        locks = locks_at(base)
    except subprocess.CalledProcessError:
        locks = {}
    if not locks:
        print("No split locks at the base commit.")
        return 0
    # --no-renames reports both sides of a move, so moving a file out of a
    # locked path is caught too.
    changed = git("diff", "--no-renames", "--name-only", f"{base}...{head}").split()
    hits = [(p, lib) for p in changed if (lib := owner(p, locks))]
    if not hits:
        print(f"No changes under locked paths ({', '.join(sorted(locks))}).")
        return 0
    print("This PR changes files that have moved to their own repository:\n")
    for p, lib in hits:
        print(f"  {p}  ->  NVIDIA/physicsnemo-{lib}")
    print("\nOpen the change in that repository instead.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
