# Copyright 2026 The LangExtract Authors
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

from collections.abc import Iterator, Sequence
import importlib.util
import pathlib

from absl.testing import absltest
from absl.testing import parameterized

from langextract import resolver
from langextract.core import base_model
from langextract.core import types

# benchmarks is outside the installed langextract package.
_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "chunking_benchmark.py"
)
_SPEC = importlib.util.spec_from_file_location("chunking_benchmark", _PATH)
benchmark = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(benchmark)


class _FixedModel(base_model.BaseLanguageModel):

  def __init__(self, reply: str):
    super().__init__()
    self.reply = reply
    self.prompts = 0

  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[types.ScoredOutput]]:
    for _ in batch_prompts:
      self.prompts += 1
      yield [types.ScoredOutput(score=1.0, output=self.reply)]


class ChunkingBenchmarkTest(parameterized.TestCase):

  def test_prepare_strips_markers_and_offsets_repeated_answers(self):
    sections, gold = benchmark.prepare((
        ("notice", "Notice is [15 days]."),
        ("sick_leave", "Sick leave is [15 days]."),
    ))
    self.assertEqual(sections, ("Notice is 15 days.", "Sick leave is 15 days."))
    self.assertEqual(gold, [("notice", 10, 17), ("sick_leave", 34, 41)])

  @parameterized.parameters("native", "sections")
  def test_repeated_text_keeps_document_offsets(self, mode):
    sections = ("Notice is 15 days.", "Sick leave is 15 days.")
    model = _FixedModel('{"extractions": [{"duration": "15 days"}]}')
    predictions = benchmark.run_case(model, sections, mode, 24)
    self.assertEqual(model.prompts, 2)
    self.assertEqual(predictions, [("duration", 10, 17), ("duration", 34, 41)])

  def test_whole_uses_one_prompt_and_retains_unaligned_prediction(self):
    model = _FixedModel('{"extractions": [{"duration": "indefinite"}]}')
    sections = ("Notice is 15 days.", "Sick leave is 15 days.")
    self.assertEqual(benchmark.run_case(model, sections, "whole", 24), [None])
    self.assertEqual(model.prompts, 1)

  def test_exact_match_counts_duplicates_and_unaligned_predictions(self):
    gold = [("notice", 0, 7), ("leave", 10, 17)]
    predictions = [
        gold[0],
        gold[0],
        None,
        ("notice", 10, 17),
        ("leave", 10, 16),
    ]
    self.assertEqual(benchmark.score(gold, predictions), (1, 4, 1))

  def test_malformed_reply_raises(self):
    with self.assertRaises(resolver.ResolverParsingError):
      benchmark.run_case(
          _FixedModel("not JSON"), ("Notice is 15 days.",), "whole", 24
      )


if __name__ == "__main__":
  absltest.main()
