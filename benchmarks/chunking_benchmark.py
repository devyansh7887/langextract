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

"""Compare whole documents, native chunking and known section boundaries.

Install with pip install -e '.[openai]' and start a local JSON-capable
OpenAI-compatible server, e.g. llama-server -m MODEL.gguf --alias local.
Run python -m benchmarks.chunking_benchmark --model local --port 8080.
The native buffer defaults to 100 characters here to force splits. Use
--buffer 1000 to compare with LangExtract's default on these short texts.

Scores require the right category and exact document offsets. These short
synthetic agreements illustrate boundary effects, not general model quality.
Timings include prompt processing and may benefit from server caching.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
import json
import time

import langextract as lx
from langextract.core import base_model
from langextract.core import data
from langextract.core import types
from langextract.providers import openai

Span = tuple[str, int, int]
_SEPARATOR = '\n\n'
_MODES = ('whole', 'native', 'sections')
_PROMPT = (
    'Extract annual leave, sick leave and resignation notice durations. '
    'Use annual_leave, sick_leave or notice. Copy only the number and days '
    'verbatim in document order. Ignore other deadlines. Use headings for '
    'context. If no target is present, return an empty extractions list.'
)
_EXAMPLE = data.ExampleData(
    text=(
        'Annual leave is 16 days. Sick leave is 7 days. Give 21 days of'
        ' resignation notice.'
    ),
    extractions=[
        data.Extraction(
            extraction_class='annual_leave', extraction_text='16 days'
        ),
        data.Extraction(
            extraction_class='sick_leave', extraction_text='7 days'
        ),
        data.Extraction(extraction_class='notice', extraction_text='21 days'),
    ],
)

# Each section has one marked answer. The first document is a control
# with self-contained sentences. Later examples rely on headings.
_CASES = (
    (
        (
            'annual_leave',
            'Vacation. The annual leave allowance is [18 days] per year.',
        ),
        (
            'sick_leave',
            'Absence. Staff may take [8 days] of sick leave per year.',
        ),
        (
            'notice',
            'Departure. Employees must give [30 days] of resignation notice.',
        ),
    ),
    (
        (
            'notice',
            (
                'Resignation notice. Written notification is mandatory for'
                ' permanent staff. The period is [14 days].'
            ),
        ),
        (
            'annual_leave',
            (
                'Annual leave. Staff qualify after probation. The allowance is'
                ' [22 days].'
            ),
        ),
        (
            'sick_leave',
            (
                'Sick leave. A medical certificate may be required. The limit'
                ' is [12 days].'
            ),
        ),
    ),
    (
        (
            'sick_leave',
            (
                'Sick leave. Report absences within 2 days. The annual'
                ' entitlement is [10 days].'
            ),
        ),
        (
            'notice',
            (
                'Resignation notice. The manager must reply within 3 days. The'
                ' employee must give [28 days].'
            ),
        ),
        (
            'annual_leave',
            (
                'Annual leave. A request must be filed in advance. The'
                ' entitlement is [10 days].'
            ),
        ),
    ),
)


class _CountingModel(openai.OpenAILanguageModel):
  """Count prompts even when one extract call processes multiple chunks."""

  prompts = 0

  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[types.ScoredOutput]]:
    self.prompts += len(batch_prompts)
    yield from super().infer(batch_prompts, **kwargs)


def prepare(
    case: Sequence[tuple[str, str]],
) -> tuple[tuple[str, ...], list[Span]]:
  """Remove answer markers before inference and compute absolute offsets."""
  sections = []
  gold = []
  offset = 0
  for label, marked in case:
    before, rest = marked.split('[')
    value, after = rest.split(']')
    start = offset + len(before)
    gold.append((label, start, start + len(value)))
    sections.append(before + value + after)
    offset += len(sections[-1]) + len(_SEPARATOR)
  return tuple(sections), gold


def run_case(
    model: base_model.BaseLanguageModel,
    sections: tuple[str, ...],
    mode: str,
    buffer: int,
) -> list[Span | None]:
  """Return document-relative predictions, retaining unaligned false positives."""
  if mode not in _MODES:
    raise ValueError(f'Unknown mode: {mode}')
  inputs = sections if mode == 'sections' else (_SEPARATOR.join(sections),)
  predictions = []
  offset = 0
  for text in inputs:
    result = lx.extract(
        text,
        model=model,
        prompt_description=_PROMPT,
        examples=[_EXAMPLE],
        max_char_buffer=buffer if mode == 'native' else len(text),
        batch_length=1,
        max_workers=1,
        show_progress=False,
        use_schema_constraints=False,
        fence_output=False,
        resolver_params={'suppress_parse_errors': False},
    )
    if not isinstance(result, data.AnnotatedDocument):
      raise TypeError('Expected one annotated document')
    for item in result.extractions or ():
      interval = item.char_interval
      if (
          interval is None
          or interval.start_pos is None
          or interval.end_pos is None
      ):
        predictions.append(None)
      else:
        predictions.append((
            item.extraction_class,
            offset + interval.start_pos,
            offset + interval.end_pos,
        ))
    offset += len(text) + len(_SEPARATOR)
  return predictions


def score(
    gold: Sequence[Span], predictions: Sequence[Span | None]
) -> tuple[int, int, int]:
  """Return true positives, false positives and misses for one document."""
  hits = sum((Counter(gold) & Counter(predictions)).values())
  return hits, len(predictions) - hits, len(gold) - hits


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model', required=True)
  parser.add_argument('--port', type=int, default=8080)
  parser.add_argument('--buffer', type=int, default=100)
  args = parser.parse_args()
  if args.buffer < 1:
    parser.error('--buffer must be positive')
  model = _CountingModel(
      model_id=args.model,
      api_key='local',
      base_url=f'http://127.0.0.1:{args.port}/v1',
      temperature=0,
      seed=42,
      max_workers=1,
      max_output_tokens=512,
  )
  totals = {mode: Counter() for mode in _MODES}
  for index, case in enumerate(_CASES):
    sections, gold = prepare(case)
    # Rotate which strategy runs first to spread warm-up effects.
    shift = index % len(_MODES)
    for mode in _MODES[shift:] + _MODES[:shift]:
      before = model.prompts
      start = time.perf_counter()
      predictions = run_case(model, sections, mode, args.buffer)
      elapsed = time.perf_counter() - start
      tp, fp, fn = score(gold, predictions)
      counts = {
          'tp': tp,
          'fp': fp,
          'fn': fn,
          'prompts': model.prompts - before,
          'seconds': elapsed,
      }
      totals[mode].update(counts)
      print(
          json.dumps({
              'document': index + 1,
              'mode': mode,
              'gold': gold,
              'predictions': predictions,
              **counts,
          }),
          flush=True,
      )
  for mode, counts in totals.items():
    f1 = 2 * counts['tp'] / (2 * counts['tp'] + counts['fp'] + counts['fn'])
    print(
        json.dumps({
            'mode': mode,
            'model': args.model,
            'native_buffer': args.buffer,
            'micro_f1': f1,
            **counts,
        })
    )


if __name__ == '__main__':
  main()
