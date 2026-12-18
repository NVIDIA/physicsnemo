# PhysicsNeMo Contribution Guide

## Introduction

Welcome to Project PhysicsNeMo! We're excited you're here and want to contribute.
This documentation is intended for individuals and institutions interested in
contributing to PhysicsNeMo. PhysicsNeMo is an open-source project and, as such, its
success relies on its community of contributors willing to keep improving it.
Your contribution will be a valued addition to the code base; we simply ask
that you read this page and understand our contribution process, whether you
are a seasoned open-source contributor or whether you are a first-time
contributor.

### Communicate with Us

We are happy to talk with you about your needs for PhysicsNeMo and your ideas for
contributing to the project. One way to do this is to create an issue discussing
your thoughts. It might be that a very similar feature is under development or
already exists, so an issue is a great starting point. If you are looking for an
issue to resolve that will help, refer to the
[issue](https://github.com/NVIDIA/physicsnemo/issues) section.
If you are considering collaborating with NVIDIA PhysicsNeMo team to enhance PhysicsNeMo,
fill this [proposal form](https://forms.gle/fYsbZEtgRWJUQ3oQ9) and
we will get back to you.

### External Issues and Pull Requests are Encouraged

You are encouraged to open real issues regarding your usage of PhysicsNeMo,
request features, discuss items with the maintainers, or other topics.
You do not need to open a corresponding Pull Request to open an issue, though you
are welcome to do so.  Please follow the issue templates as much as you can,
within reason.

Usage of automated bots to find and open issues
(that is, those NOT encountered naturally in the course of development and usage),
and submit corresponding Pull Requests,
is discouraged strongly.  Issues or Pull Requests that the maintainers
deem are submitted entirely by bots,
without human review, will be closed without review.

## Contribute to PhysicsNeMo-Core

### Codebase Structure

- [physicsnemo](physicsnemo) The core python components of the framework live
here.  They are listed below not alphabetically but in hierarchical order
(foundational layers first)
  - `core`, `distributed` and `utils` (`physicsnemo.core`,
  `physicsnemo.distributed`, `physicsnemo.utils`) are not in this repository.
  They ship in the `nvidia-physicsnemo-core` package, developed in
  [NVIDIA/physicsnemo-core](https://github.com/NVIDIA/physicsnemo-core), which
  is a git submodule at `libs/physicsnemo-core`. That package also owns `physicsnemo/__init__.py`.
  See [Working on physicsnemo-core](#working-on-physicsnemo-core).
  - [nn](physicsnemo/nn) `physicsnemo` offers a number of GPU-optimized,
  standalone layers and functions through `physicsnemo.nn` and
  `physicsnemo.nn.functional`, with a similar interface to `torch.nn`.
  These layers are meant to be compatible with `torch` modules and you
  should feel free to mix and match them into your models.  We offer,
  for several functional calls, highly optimized and custom backends with
  significant speedups over pytorch - see our documentation to learn more.
  - [models](physicsnemo/models) Our model repository contains a set of
  popular scientific AI models implemented with performance enhancements or
  other features not easily available elsewhere. Many models are also
  featured in training recipes in [examples](examples).
  - [datapipes](physicsnemo/datapipes) offers GPU-accelerated datapipes for
  scientific AI datasets.  We offer both bespoke datapipes for specific
  problems, as well as a generic, GPU-focused data pipe abstraction similar
  to `torchvision`.  This is designed to enable GPU preprocessing of high
  resolution scientific data needed for AI for Science.
  - [metrics](physicsnemo/metrics) A collection of general as well as domain
  specific metrics for AI for Science model training and inference.
  - [domain_parallel](physicsnemo/domain_parallel) Unique to PhysicsNeMo, the
  `ShardTensor` abstraction provides a generic interface for domain
  parallelism enabling extremely high resolution data training on batch size
  per GPU < 1.  Read our
  [documentation](https://docs.nvidia.com/physicsnemo/latest/user-guide/domain_parallelism_entry_point.html)
  to find out more.
  - [active_learning](physicsnemo/active_learning) The Active Learning module
  provides scaffolding for building automated and end-to-end workflows using
  active learning techniques.
  - [diffusion](physicsnemo/diffusion) `physicsnemo` diffusion offers a
  powerful, yet abstracted, collection of diffusion tools to build, train,
  and inference a diffusion workflow for scientific problems.
  - [experimental](physicsnemo/experimental) New functionality that may not
  yet be API-stable is introduced through the experimental layer.  The
  experimental folder mimics the physicsnemo structure under it's own
  namespace, though only in places actively under development.  Models
  especially are always introduced through experimental.
- [test](test) `physicsnemo` tests live here.  New functionality in the core
repository must include test coverage here.  Example code can not be tested
from this folder but must be tested in examples.
- [benchmarks](benchmarks) We have automated benchmarking tools for several
components in the library - it's not expected that external contributions will
need to know what's in this folder, though you're welcome to explore and
investigate as you like.
- [docs](docs) Our core documentation folder for the `physicsnemo` API.
If you submit changes to the API, we welcome you to update the docs as well.
- [examples](examples) We have a variety of examples to demonstrate the
functionality of `physicsnemo` to explore.  Please visit the examples folder
and README to learn more.

### Working on physicsnemo-core

`physicsnemo.core`, `physicsnemo.distributed` and `physicsnemo.utils` come from
the `nvidia-physicsnemo-core` package. Its repository,
[NVIDIA/physicsnemo-core](https://github.com/NVIDIA/physicsnemo-core), is a git
submodule of this one at `libs/physicsnemo-core`, and `uv sync` installs it from
there as an editable install. Both packages install into the same `physicsnemo`
namespace, so imports do not change.

Get the submodule when you clone, and keep it in step when you pull:

```bash
git clone --recurse-submodules https://github.com/NVIDIA/physicsnemo
git config submodule.recurse true   # once per clone: pull and checkout update it
```

In an existing clone, run `git submodule update --init`. Without the submodule,
`uv sync` fails and says `libs/physicsnemo-core` is not a Python project.

If your change touches only this repository, nothing else is different.

To change core and this repository together:

1. Edit core in `libs/physicsnemo-core/src/physicsnemo/`. The edits take
   effect here at once. Core's tests are in `libs/physicsnemo-core/test`; this
   repository's are in `test`.

2. `libs/physicsnemo-core` is a clone of the core repository. Commit there on a
   branch, push it, and open the core pull request first.

3. To run this repository's CI before the core pull request merges, commit
   the submodule at your core branch's head (`git add libs/physicsnemo-core`)
   and open this repository's pull request as a draft.

4. After the core pull request merges, move the submodule to the resulting
   commit on core's `main` (core squashes on merge, so this is a new hash),
   commit it, and mark the pull request ready. A pull request here must not
   merge while the submodule points at a commit that is not on core's `main`.

`git status` shows `libs/physicsnemo-core` as modified when its checkout differs
from the commit this repository records; `git submodule update` puts it back.

Changes to `physicsnemo/core/`, `physicsnemo/distributed/`, `physicsnemo/utils/`
or `physicsnemo/__init__.py` in this repository fail the "Split locks" check.
The version of this package is in `physicsnemo/_framework_version.py`;
`physicsnemo.__version__` is core's.

Each library has its own repository, and only this one has submodules. Until
the libraries are released (the first release is 3.0.0), a library depends on
the others by git commit pin, and `pyproject.toml` here overrides those pins
with the `libs/` copies. See the "PhysicsNeMo libraries" comment there.

### Coding Style

Beyond using standard tools for formatting and linting, we document and enforce
guidelines for how the PhysicsNeMo codebase is organized. Please consult the
`CODING_STANDARDS` directory for details on how and where to contribute code,
including a "ruleset" for developing models.

### Pull Requests

Developer workflow for code contributions is as follows:

1. Developers must first [fork](https://help.github.com/en/articles/fork-a-repo)
the [upstream](https://github.com/NVIDIA/physicsnemo) PhysicsNeMo repository.

2. Git clone the forked repository and push changes to the personal fork.

3. Once the code changes are staged on the fork and ready for review, a
[Pull Request](https://help.github.com/en/articles/about-pull-requests) (PR)
can be [requested](https://help.github.com/en/articles/creating-a-pull-request)
to merge the changes from a branch of the fork into a selected branch of upstream.

    - Exercise caution when selecting the source and target branches for the PR.
    - Ensure that you update the [`CHANGELOG.md`](CHANGELOG.md) to reflect your contributions.
    - Creation of a PR creation kicks off CI and a code review process.
    - Atleast one PhysicsNeMo engineer will be assigned for the review.

4. The PR will be accepted and the corresponding issue closed after adequate review and
testing has been completed. Note that every PR should correspond to an open issue and
should be linked on Github.

### Licensing Information

All source code files should start with this paragraph:

```bash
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
```

Do not add this header to a file that is copied or adapted from a third-party
project. Keep the upstream copyright and license notice at the top of the file
unchanged. If you modify the file, add the NVIDIA header directly below the
upstream notice, and add the file to
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Start such a file with
`# ignore_header_test` so the license check skips it.

### Signing Your Work

- We require that all contributors "sign-off" on their commits. This certifies that the
contribution is your original work, or you have rights to submit it under the same
license, or a compatible license.

  - Any contribution which contains commits that are not Signed-Off will not be accepted.

- To sign off on a commit you simply use the `--signoff` (or `-s`) option when
committing your changes:

  ```bash
  git commit -s -m "Add cool feature."
  ```

  This will append the following to your commit message:

  ```text
  Signed-off-by: Your Name <your@email.com>
  ```

- Full text of the DCO:

  ```text
    Developer Certificate of Origin
    Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
    1 Letterman Drive
    Suite D4700
    San Francisco, CA, 94129

    Everyone is permitted to copy and distribute verbatim copies of this license 
    document, but changing it is not allowed.
  ```

  ```text
    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I have the right to 
    submit it under the open source license indicated in the file; or

    (b) The contribution is based upon previous work that, to the best of my knowledge,
    is covered under an appropriate open source license and I have the right under that
    license to submit that work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am permitted to submit under a
    different license), as indicated in the file; or

    (c) The contribution was provided directly to me by some other person who certified
    (a), (b) or (c) and I have not modified it.

    (d) I understand and agree that this project and the contribution are public and
    that a record of the contribution (including all personal information I submit with
    it, including my sign-off) is maintained indefinitely and may be redistributed
    consistent with this project or the open source license(s) involved.

  ```

### Pre-commit

For PhysicsNeMo development, [pre-commit](https://pre-commit.com/) is **required**.
This will not only help developers pass the CI pipeline, but also accelerate reviews.
Contributions that have not used pre-commit will *not be reviewed*.

`pre-commit` is installed as part of the `dev` optional dependencies defined in `pyproject.toml`.
To install `pre-commit` in an existing environment, follow the below steps inside the PhysicsNeMo
repository folder:

```bash
pip install pre-commit
pre-commit install
```

Once the above commands are executed, the pre-commit hooks will be activated and all
the commits will be checked for appropriate formatting.

### Continuous Integration (CI)

To ensure quality of the code, your merge request (MR) will pass through several CI checks.
It is mandatory for your MRs to pass these pipelines to ensure a successful merge.
Please keep checking this document for the latest guidelines on pushing code. Currently,
The pipeline has following stages:

1. `format`
    *Pre-commit will check this for you!* Checks for formatting of your
    Python code, using `ruff format` via [Ruff](https://docs.astral.sh/ruff/).
    If your MR fails this test, run `ruff format <script-name>.py` on
    problematic scripts and Ruff will take care of the rest.

2. `interrogate`
   *Pre-commit will check this for you!*
   Checks if the code being pushed is well documented. The goal is to make the
   documentation live inside code. Very few exceptions are made.
   Elements that are fine to have no documentation include `init-module`, `init-method`,
   `private` and `semiprivate` classes/functions and `dunder` methods. For definitions of
   these, refer [interrogate](https://interrogate.readthedocs.io/en/latest/). Meaning for
   some methods/functions is very explicit and exceptions for these are made. These
   include `forward`, `reset_parameters`, `extra_repr`, `MetaData`. If your MR fails this
   test, add the missing documentation. Take a look at the pipeline output for hints on
   which functions/classes need documentation.
   To test the documentation before making a commit, you can run the following during
   your development

    ```bash
    interrogate \
      --ignore-init-method \
      --ignore-init-module \
      --ignore-module \
      --ignore-private \
      --ignore-semiprivate \
      --ignore-magic \
      --fail-under 99 \
      --exclude '[setup.py]' \
      --ignore-regex forward \
      --ignore-regex reset_parameters \
      --ignore-regex extra_repr \
      --ignore-regex MetaData \
      -vv \
      --color \
      ./physicsnemo/
    ```

3. `lint`
    *Pre-commit will check this for you!*
    Linters will perform static analysis to check the style, complexity, errors
    and more. For markdown files `markdownlint` is used, its suggested to use
    the vscode, neovim or sublime
    [extensions](https://github.com/DavidAnson/markdownlint#related).
    PhysicsNeMo uses `ruff check` via[Ruff](https://docs.astral.sh/ruff/) for
    linting of various types. Currently we use flake8/pycodestyle (`E`),
    Pyflakes (`F`), flake8-bandit (`S`), isort (`I`), and performance 'PERF'
    rules. Many rule violations will be automatically fixed by Ruff; others may
    require manual changes.

4. `license`
    *Pre-commit will check this for you!*
    Checks for correct license headers of all files.
    To run this locally use `make license`.
    See the Licensing Information section above for details about the license header required.

5. `pytest`
    Checks if the test scripts from the `test` folder run and produce desired outputs. It
    is imperative that your changes don't break the existing tests. If your MR fails this
    test, you will have to review your changes and fix the issues.
    To run pytest locally you can simply run `pytest` inside the `test` folder.

    While writing these tests, we encourage you to make use of the [`@requires_module`](https://github.com/NVIDIA/physicsnemo-testing/blob/main/src/physicsnemo/testing/pytest_plugin.py)
    decorator to appropriately skip your tests for developers and users not having your
    test specific dependencies. This mechanism helps us provide a better developer and
    user experience when working with the unit tests.

    Some of the tests require test data to be run; otherwise, they will be skipped.
    To get the data (available to NVIDIANs only), set the `TEST_DATA_DIR` environment variable
    to a desired value and run make get-data. After that, pytest will use the same
    variable to find the test data. Alternatively, you can pass it explicitly using
    `pytest --nfs-data-dir=<path to test data>`.

6. `doctest`
    Checks if the examples in the docstrings run and produce desired outputs.
    It is highly recommended that you provide simple examples of your functions/classes
    in the code's docstring itself.
    Keep these examples simple and also add the expected outputs.
    Refer [doctest](https://docs.python.org/3/library/doctest.html) for more information.
    If your MR fails this test, check your changes and the docstrings.
    To run doctest locally, you can simply run `pytest --doctest-modules` inside the
    `physicsnemo` folder.

7. `coverage`
    Checks if your code additions have sufficient coverage.
    Refer [coverage](https://coverage.readthedocs.io/en/6.5.0/index.html#) for more details.
    If your MR fails this test, this means that you have not added enough tests to the `test`
    folder for your module/functions.
    Add extensive test scripts to cover different
    branches and lines of your additions.
    Aim for more than 80% code coverage.
    To test coverage locally, run the `get_coverage.sh` script from the `test` folder and
    check the coverage of the module that you added/edited.
    In CI, the overall coverage gate (`COVERAGE_FAIL_UNDER`) is enforced by the `Coverage`
    job and currently requires 70%. Every PR also gets an informational, non-blocking
    `Coverage %` check reporting the measured percentage, and uncovered lines are annotated
    inline in the PR's Files view once the Codecov integration is enabled.
