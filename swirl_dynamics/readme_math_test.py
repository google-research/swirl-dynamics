# Copyright 2026 The swirl_dynamics Authors.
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

"""Checks that the math in the project READMEs renders on GitHub.

GitHub parses emphasis, lists, and links before it extracts `$...$` spans. It
also refuses to typeset any formula that uses a blocked macro. Both failures are
silent in the source, so this test rejects the patterns known to trigger them.
"""

import os
import re

from absl.testing import absltest
from absl.testing import parameterized

_ROOT_DIR = os.path.dirname(__file__)
_README_DIRS = (
    "projects/debiasing/cycle_gan",
    "projects/debiasing/optimal_transport",
    "projects/debiasing/rectified_flow",
    "projects/debiasing/stochastic_interpolants",
    "projects/distillation/flow_map_matching",
    "projects/distillation/improved_mean_flow",
    "projects/distillation/mean_flow",
)

_FENCE_RE = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)
_CODE_SPAN_RE = re.compile(r"\$?`[^`]+`\$?")
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"\$([^$]+)\$")

_BLOCKED_MACRO = "GitHub blocks `\\operatorname`; use `\\mathrm{name}(...)`"
_ASTERISK = "`*` in math can become emphasis; use `\\ast`"
_DISPLAY_POSITION = "`$$` must start a line that follows a blank line"
_HYPHEN = "`-$` does not open math; put a space before `$`"
_PARENTHESIS = "`)$)` does not close math; reword or use $`...`$"
_UNDERSCORE = "`_` after punctuation can open emphasis; use $`...`$"


def _blank(match: re.Match[str]) -> str:
  """Replaces a match by spaces, keeping offsets and line numbers."""
  return re.sub(r"[^\n]", " ", match.group(0))


def _find_math_problems(markdown: str) -> list[tuple[int, str]]:
  """Returns `(line_number, problem)` for math that GitHub fails to render."""
  problems = []

  def _report(offset: int, problem: str) -> None:
    problems.append((markdown.count("\n", 0, offset) + 1, problem))

  for match in re.finditer(r"\\operatorname", markdown):
    _report(match.start(), _BLOCKED_MACRO)

  # Math inside code fences and $`...`$ is not parsed as Markdown.
  text = _CODE_SPAN_RE.sub(_blank, _FENCE_RE.sub(_blank, markdown))

  for match in _DISPLAY_MATH_RE.finditer(text):
    if "*" in match.group(1):
      _report(match.start(), _ASTERISK)
    if not ("\n\n" + text[: match.start()]).endswith("\n\n"):
      _report(match.start(), _DISPLAY_POSITION)

  text = _DISPLAY_MATH_RE.sub(_blank, text)
  for match in _INLINE_MATH_RE.finditer(text):
    span = match.group(1)
    if "*" in span:
      _report(match.start(), _ASTERISK)
    if re.search(r"[^\w\s\\]_", span):
      _report(match.start(), _UNDERSCORE)
    if text[: match.start()].endswith("-"):
      _report(match.start(), _HYPHEN)
    if span.endswith(")") and text.startswith(")", match.end()):
      _report(match.start(), _PARENTHESIS)

  return sorted(problems)


class ReadmeMathTest(parameterized.TestCase):

  @parameterized.parameters(*_README_DIRS)
  def test_readme_math_renders_on_github(self, readme_dir):
    path = os.path.join(_ROOT_DIR, readme_dir, "README.md")
    with open(path, encoding="utf-8") as file:
      self.assertEmpty(_find_math_problems(file.read()))

  @parameterized.named_parameters(
      ("blocked_macro", "a $\\operatorname{sg}(x)$", _BLOCKED_MACRO),
      (
          "blocked_macro_in_fence",
          "```math\n\\operatorname{sg}(x)\n```",
          _BLOCKED_MACRO,
      ),
      ("asterisk_in_display", "$$\nv^* + w^*\n$$", _ASTERISK),
      ("asterisk_in_inline", "a $v^*$ b", _ASTERISK),
      ("display_after_text", "text:\n$$\nx\n$$", _DISPLAY_POSITION),
      ("display_in_list", "* text:\n\n  $$\n  x\n  $$", _DISPLAY_POSITION),
      ("hyphen", "Small-$x$ regime", _HYPHEN),
      ("parenthesis", "(where $f(x)$)", _PARENTHESIS),
      ("underscore_after_brace", "$\\mathrm{OT}_x$ and $u_{xx}$", _UNDERSCORE),
      ("underscore_after_parenthesis", "$(P)_i$ and $C_{ij}$", _UNDERSCORE),
  )
  def test_reports_broken_math(self, markdown, expected):
    self.assertEqual([p for _, p in _find_math_problems(markdown)], [expected])

  @parameterized.named_parameters(
      (
          "plain_inline",
          "Let $x_t = (1 - t) x_0$ ($t > 0$) hold for $n$-widths.",
      ),
      ("code_math", "($`\\mathrm{OT}_x(a, a)`$) and $`v^*`$"),
      ("display", "text:\n\n$$\n\\mathbb{E}_{x}[v^{\\ast}(x)]\n$$"),
      ("code_block", "```python\nprint('$a*b$')\n```"),
      ("code_span", "`f(*args)` and `$HOME`"),
  )
  def test_accepts_valid_math(self, markdown):
    self.assertEmpty(_find_math_problems(markdown))

  def test_reports_line_number(self):
    self.assertEqual(_find_math_problems("first\n\nsecond-$x$"), [(3, _HYPHEN)])


if __name__ == "__main__":
  absltest.main()
