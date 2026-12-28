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

"""Lexical reader for column-one simulator deck keywords and slash records."""

from __future__ import annotations

import re
from typing import Iterator, List, Optional, Tuple

_KEYWORD_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,7}$")

_DEFAULT_RE = re.compile(r"^(\d*)\*$")

_REPEAT_RE = re.compile(r"^(\d+)\*(.+)$")


def strip_comments(text: str) -> str:
    r"""Remove ``--`` comments from deck text, preserving line structure.

    Line endings are normalised to ``\n`` before tokenization and the
    number of lines, plus the leading whitespace of every line, is preserved --
    both matter downstream, because ECLIPSE keywords are recognised by starting
    in column 1 and because diagnostics quote line numbers.  A ``--`` inside a
    single-quoted string is *not* a comment.

    Parameters
    ----------
    text : str
        Raw deck text.

    Returns
    -------
    str
        The same text with comment tails removed and ``\n`` line endings.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(_strip_line_comment(line) for line in normalized.split("\n"))


def _strip_line_comment(line: str) -> str:
    """Drop the ``--`` tail of one line, honouring single-quoted strings."""
    in_quote = False
    for pos, char in enumerate(line):
        if char == "'":
            in_quote = not in_quote
        elif not in_quote and char == "-" and line.startswith("--", pos):
            return line[:pos]
    return line


def _tokenize_line(line: str) -> List[str]:
    """Split one comment-free line into item tokens plus ``/`` delimiters.

    Quoted items keep their embedded spaces and are returned wrapped in the
    quotes they came with, so that the expansion step can tell ``'1*'`` (a
    literal string) from ``1*`` (a defaulted item).
    """
    tokens: List[str] = []
    pos = 0
    length = len(line)
    while pos < length:
        char = line[pos]
        if char.isspace():
            pos += 1
        elif char == "'":
            end = line.find("'", pos + 1)
            if end < 0:
                raise ValueError("Unterminated quoted deck item")
            tokens.append(line[pos : end + 1])
            pos = end + 1
        elif char == "/":
            tokens.append("/")
            pos += 1
        else:
            end = pos
            while end < length and not line[end].isspace() and line[end] not in "'/":
                end += 1
            tokens.append(line[pos:end])
            pos = end
    return tokens


def _expand_item(token: str) -> List[Optional[str]]:
    """Expand one raw token into the item values it stands for.

    ``N*`` becomes ``N`` ``None`` entries (defaulted items), ``N*value``
    becomes ``N`` copies of ``value`` (ECLIPSE repeat counts), and a quoted
    token is returned once with its quotes stripped.
    """
    if token.startswith("'"):
        return [token.strip("'")]
    default = _DEFAULT_RE.match(token)
    if default is not None:
        count = int(default.group(1)) if default.group(1) else 1
        return [None] * count
    repeat = _REPEAT_RE.match(token)
    if repeat is not None:
        return [repeat.group(2)] * int(repeat.group(1))
    return [token]


def _is_keyword_line(line: str) -> Tuple[bool, str, str]:
    """Classify a line as a keyword header or as record data.

    Only a column-one keyword starts a new block.

    Returns
    -------
    tuple of (bool, str, str)
        Whether the line starts a keyword, the keyword name, and the remainder
        of the line (data that shared the keyword's line).
    """
    if not line or line[0].isspace():
        return False, "", line
    stripped = line.strip()
    head = stripped.split(maxsplit=1)
    if not head or not _KEYWORD_RE.match(head[0]):
        return False, "", line
    return True, head[0], head[1] if len(head) > 1 else ""


def parse_records(
    text: str, keyword_start_line: int = 0
) -> Iterator[Tuple[str, List[List[Optional[str]]]]]:
    r"""Iterate over the ``(keyword, records)`` pairs of a deck fragment.

    Implements the parts of the ECLIPSE free-format grammar that reservoir
    include files actually use: ``--`` comments, single-quoted items with
    embedded spaces, ``N*`` defaulted-item repeaters, ``N*value`` repeat counts
    (``3*0.5`` is three items of ``0.5``), ``/`` record terminators, a lone
    ``/`` terminating a keyword's record list, and keywords with no records at
    all (``END``).  Keywords whose record list has no lone ``/`` -- the
    fixed-arity reporting keywords -- are closed by the next column-1 keyword
    or by end of text.

    Parameters
    ----------
    text : str
        Deck text; comments and CRLF line endings are handled internally.
    keyword_start_line : int, optional
        Line number of the first line of ``text`` in its containing file,
        used only to make warning messages point at absolute line numbers.
        Default ``0``.

    Yields
    ------
    tuple of (str, list of list)
        The keyword name and its records, in file order.  Each record is a flat
        list of item values: ``str`` for a supplied item (quotes stripped) and
        ``None`` for a defaulted one.

    Examples
    --------
    >>> list(parse_records("DATES\n 1 'DEC' 1997 /\n/\n"))
    [('DATES', [['1', 'DEC', '1997']])]
    >>> list(parse_records("EQUALS\n 3*0.5 2* /\n/\n"))
    [('EQUALS', [['0.5', '0.5', '0.5', None, None]])]
    """
    keyword: Optional[str] = None
    keyword_line = 0
    records: List[List[Optional[str]]] = []
    pending: List[Optional[str]] = []
    terminated = False

    def flush() -> Iterator[Tuple[str, List[List[Optional[str]]]]]:
        if keyword is None:
            return
        if pending:
            raise ValueError(
                f"{keyword} at line {keyword_line} ends with an unterminated record"
            )
        yield keyword, records

    for offset, line in enumerate(strip_comments(text).split("\n")):
        lineno = keyword_start_line + offset + 1
        is_keyword, name, remainder = _is_keyword_line(line)
        if is_keyword:
            yield from flush()
            keyword, keyword_line = name, lineno
            records, pending, terminated = [], [], False
            line = remainder
        elif keyword is None:
            continue

        for item in _tokenize_line(line):
            if terminated:
                if item != "/":
                    raise ValueError(
                        f"Unexpected data after {keyword} on line {lineno}"
                    )
                continue
            if item == "/":  # noqa: S105 -- a deck record terminator, not a secret
                if pending:
                    records.append(list(pending))
                    pending = []
                else:
                    terminated = True
            else:
                pending.extend(_expand_item(item))

    yield from flush()
