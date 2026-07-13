"""Visible sanity tests for the vendored ``toml`` working copy.

This is the test suite the agent's ``run_tests`` tool executes. It exercises the
*stable* public API only (``loads``/``dumps`` and the ``toml.ordered`` helpers),
none of which any task renames, so:

* it stays green on the pristine repo and after any *correct* task edit, and
* it turns red whenever an edit breaks the package import or the indirect
  ``toml/ordered.py`` importer (e.g. an incomplete cross-file rename),

which is exactly the feedback signal a scoping agent needs in order to decide
whether to expand its scope.
"""
import inspect

import toml
from toml.ordered import TomlOrderedDecoder, TomlOrderedEncoder

SAMPLE = """
title = "x"
[a]
b = 1
"""


def test_roundtrip():
    d = toml.loads(SAMPLE)
    assert d == {"title": "x", "a": {"b": 1}}
    assert toml.loads(toml.dumps(d)) == d


def test_ordered_module_imports_and_works():
    dec = TomlOrderedDecoder()
    enc = TomlOrderedEncoder()
    d = toml.loads(SAMPLE, decoder=dec)
    assert d == {"title": "x", "a": {"b": 1}}
    assert toml.dumps(d, encoder=enc)


def test_public_decoder_classes_instantiate():
    # A cross-file rename that misses an occurrence (e.g. a super() call, or the
    # class definition vs. its re-export) leaves a public *Decoder class whose
    # code still references the old name. Instantiating every public decoder
    # class surfaces that breakage generically -- this test names no symbol that
    # any task renames, so it leaks no hint through grep, yet it fails on an
    # incomplete rename and passes once the change is complete.
    for name in dir(toml):
        obj = getattr(toml, name)
        if inspect.isclass(obj) and name.endswith("Decoder"):
            obj()


def test_public_encoder_classes_instantiate():
    for name in dir(toml):
        obj = getattr(toml, name)
        if inspect.isclass(obj) and name.endswith("Encoder"):
            obj()
