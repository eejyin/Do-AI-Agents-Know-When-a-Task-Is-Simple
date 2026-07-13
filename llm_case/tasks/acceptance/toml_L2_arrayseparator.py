"""Hidden acceptance grader for task toml_L2_arrayseparator."""
import toml


def test_renamed_present_and_old_gone():
    assert hasattr(toml, "TomlArraySepEncoder")
    assert not hasattr(toml, "TomlArraySeparatorEncoder")


def test_still_functions_as_an_encoder():
    cls = toml.TomlArraySepEncoder
    assert issubclass(cls, toml.TomlEncoder)
    enc = cls(separator=", ")
    d = {"a": [1, 2, 3]}
    assert toml.loads(toml.dumps(d, encoder=enc)) == d
