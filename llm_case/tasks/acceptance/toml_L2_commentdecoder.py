"""Hidden acceptance grader for task toml_L2_commentdecoder."""
import toml

SAMPLE = """
a = 1
b = 2
"""


def test_renamed_present_and_old_gone():
    assert hasattr(toml, "TomlCommentPreservingDecoder")
    assert not hasattr(toml, "TomlPreserveCommentDecoder")


def test_still_functions_as_a_decoder():
    cls = toml.TomlCommentPreservingDecoder
    assert issubclass(cls, toml.TomlDecoder)
    assert toml.loads(SAMPLE, decoder=cls()) == {"a": 1, "b": 2}
