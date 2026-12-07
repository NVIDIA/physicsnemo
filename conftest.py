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

import sys
from pathlib import Path

# physicsnemo.testing is kept outside the physicsnemo/ package directory so it
# is never built into the nvidia-physicsnemo wheel. Put its source root on
# sys.path; the namespace anchor in physicsnemo/__init__.py merges it in.
sys.path.insert(0, str(Path(__file__).parent / "physicsnemo-testing" / "src"))

# Shared pytest setup (options, markers, fixtures, hooks) for the test suite.
# pytest only accepts pytest_plugins in the root conftest.py.
pytest_plugins = ["physicsnemo.testing.pytest_plugin"]
