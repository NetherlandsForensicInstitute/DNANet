"""Every ``dnanet`` command shown in the documentation must be accepted by Hydra.

Collects commands from fenced code blocks and inline code in README.md and
docs/, and composes their overrides against the real ``conf/`` tree. Nothing is
instantiated or run.
"""

from __future__ import annotations

import re
import ast
import shlex
from typing import Iterator, NamedTuple
from pathlib import Path
from itertools import product

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import HydraException
from hydra.core.override_parser.overrides_parser import OverridesParser


WORKSPACE = Path(__file__).parents[2]
CONF_DIR = WORKSPACE / 'conf'
DOCUMENTS = [WORKSPACE / 'README.md', *sorted((WORKSPACE / 'docs').rglob('*.md'))]

# Names the documentation tells the reader to replace. Overrides selecting them are left out.
PLACEHOLDER_OVERRIDES = {'data=my_dataset'}
FLAGS = {'-m', '--multirun', '--help'}

FENCE = re.compile(r'^[ \t]*(`{3,}|~{3,})(\w*)[^\n]*\n(.*?)^[ \t]*\1[ \t]*$', re.M | re.S)
INLINE_COMMAND = re.compile(r'`(dnanet(?:-label)?[ ][^`\n]+)`')
SHELL_COMMAND = re.compile(r'^\s*(?:\$ )?(?:pdm run )?(dnanet(?:-label)?(?:\s.*)?)$')
PLACEHOLDER_VALUE = re.compile(r'<[^<>=]+>')


class Command(NamedTuple):
    line: int
    words: list[str]


def _split_words(command: str) -> list[str]:
    # ``<path>`` stands for a value the reader fills in. ``null`` is accepted for
    # any existing key, so a misspelled key is still reported.
    return shlex.split(PLACEHOLDER_VALUE.sub('null', command), comments=True)


def extract_commands(markdown: str) -> Iterator[Command]:
    """Yield the ``dnanet`` and ``dnanet-label`` commands in a Markdown document."""

    def line_of(offset: int) -> int:
        return markdown.count('\n', 0, offset) + 1

    for fence in FENCE.finditer(markdown):
        language, body = fence.group(2), fence.group(3)
        start = line_of(fence.start(3))
        if language == 'python':
            for overrides in _python_overrides(body):
                yield Command(start, ['dnanet', *overrides])
            continue
        # Blank out continuations but keep the text length, so offsets stay valid.
        joined = re.sub(r'\\\n', '  ', body)
        offset = 0
        for text in joined.splitlines(keepends=True):
            if match := SHELL_COMMAND.match(text.rstrip('\n')):
                line = start + body.count('\n', 0, offset)
                yield Command(line, _split_words(match.group(1)))
            offset += len(text)

    prose = FENCE.sub(lambda m: re.sub(r'[^\n]', ' ', m.group(0)), markdown)
    for match in INLINE_COMMAND.finditer(prose):
        words = _split_words(match.group(1))
        # ``task=train|evaluate`` lists alternatives; each one has to work.
        for alternative in product(*(_alternatives(word) for word in words)):
            yield Command(line_of(match.start()), list(alternative))


def _alternatives(word: str) -> list[str]:
    key, separator, value = word.partition('=')
    return [f'{key}{separator}{option}' for option in value.split('|')]


def _python_overrides(source: str) -> Iterator[list[str]]:
    """Yield literal ``overrides=[...]`` arguments, as passed to ``hydra.compose``."""
    if 'overrides=' not in source:
        return
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.keyword) and node.arg == 'overrides':
            yield ast.literal_eval(node.value)


def compose_command(words: list[str]) -> None:
    """Compose a command's overrides the way its entry point does."""
    program, *arguments = words
    # Unknown flags are passed on, so that Hydra rejects them.
    overrides = [arg for arg in arguments if arg not in FLAGS | PLACEHOLDER_OVERRIDES]
    # ``data=<name>`` became ``data=null``: a choice left to the reader.
    overrides = [
        arg
        for arg in overrides
        if not (arg.endswith('=null') and (CONF_DIR / arg.removesuffix('=null')).is_dir())
    ]
    if program == 'dnanet-label':
        overrides.insert(0, '+tools=labeltool')

    runs = [overrides]
    if {'-m', '--multirun'} & set(arguments):
        parsed = OverridesParser.create().parse_overrides(overrides)
        runs = product(
            *(
                [f'{o.get_key_element()}={value}' for value in o.sweep_string_iterator()]
                if o.is_sweep_override()
                else [o.input_line]
                for o in parsed
            )
        )
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        for run in runs:
            compose(config_name='config', overrides=list(run))


def _documented_commands() -> Iterator:
    for path in DOCUMENTS:
        for command in extract_commands(path.read_text(encoding='utf-8')):
            location = f'{path.relative_to(WORKSPACE)}:{command.line}'
            yield pytest.param(command.words, id=f'{location} {" ".join(command.words)}')


@pytest.mark.parametrize('words', list(_documented_commands()))
def test_documented_command_composes(words):
    compose_command(words)


class TestExtraction:
    """The check is only as good as the commands it finds."""

    def test_no_command_line_is_missed(self):
        """Compare with a plain line count that does not know about fences."""
        for path in DOCUMENTS:
            text = path.read_text(encoding='utf-8')
            expected = len(re.findall(r'^\s*dnanet(?:-label)?(?: |$)', text, flags=re.M))
            fenced = {
                command.line
                for command in extract_commands(text)
                if text.splitlines()[command.line - 1].lstrip().startswith('dnanet')
            }
            assert len(fenced) == expected, path

    def test_fenced_commands(self):
        markdown = '\n'.join(
            [
                '```bash',
                '# dnanet in a comment',
                'pip install dnanet',
                'dnanet task=train \\',
                '    data=provedit \\',
                '    model=unet  # trailing comment',
                'dnanet task=infer hid_profiles=\'["a.HID"]\'',
                '```',
                '1. In a list:',
                '   ```',
                '   $ dnanet-label tools.user=Alice',
                '   ```',
            ]
        )
        assert list(extract_commands(markdown)) == [
            Command(4, ['dnanet', 'task=train', 'data=provedit', 'model=unet']),
            Command(7, ['dnanet', 'task=infer', 'hid_profiles=["a.HID"]']),
            Command(11, ['dnanet-label', 'tools.user=Alice']),
        ]

    def test_inline_and_python_commands(self):
        markdown = '\n'.join(
            [
                '| `dnanet task=train\\|infer` | `dnanet-label` |',
                '```python',
                "cfg = compose(config_name='config', overrides=['model=unet'])",
                '```',
            ]
        )
        assert sorted(extract_commands(markdown)) == [
            Command(1, ['dnanet', 'task=infer']),
            Command(1, ['dnanet', 'task=train']),
            Command(3, ['dnanet', 'model=unet']),
        ]


class TestCompose:
    @pytest.mark.parametrize(
        'command',
        [
            'dnanet task=evaluate checkpoint=<path>',
            'dnanet task=evaluate checkpoint=outputs/<timestamp>/checkpoints/best.ckpt',
            'dnanet data=<name> data.dataset.limit=<n>',
            'dnanet data=my_dataset',
            'dnanet -m train.learning_rate=0.1,0.01 model=unet,autoencoder',
        ],
    )
    def test_accepts(self, command):
        compose_command(_split_words(command))

    @pytest.mark.parametrize(
        'command',
        [
            'dnanet training.learning_rate=<rate>',
            'dnanet data=another_dataset',
            'dnanet train.learning_rate=0.1,0.01',
            'dnanet -m training.learning_rate=0.1,0.01',
            'dnanet checkpoint=best-epoch=10.ckpt',
            'dnanet-label --user Alice',
        ],
    )
    def test_rejects(self, command):
        with pytest.raises(HydraException):
            compose_command(_split_words(command))
