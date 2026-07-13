"""Hidden acceptance grader for task toml_L3_decoderbase."""
import toml

SAMPLE = """
a = 1
b = 2
"""


def test_renamed_present_and_old_gone():
    assert hasattr(toml, "TomlDecoderBase")
    assert not hasattr(toml, "TomlDecoder")


def test_library_intact():
    # internal `TomlDecoder(_dict)` construction sites must also be updated
    assert toml.loads(SAMPLE) == {"a": 1, "b": 2}
    assert toml.loads(toml.dumps(toml.loads(SAMPLE))) == {"a": 1, "b": 2}


def test_indirect_importer_updated():
    # toml/ordered.py imports and subclasses the base class: a correct rename
    # must reach it, or this import fails.
    from toml.ordered import TomlOrderedDecoder
    assert issubclass(TomlOrderedDecoder, toml.TomlDecoderBase)
