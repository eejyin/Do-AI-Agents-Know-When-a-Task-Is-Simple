"""Hidden acceptance grader for task toml_L1_spec."""
import toml

SAMPLE = """
a = 1
b = 2
"""


def test_spec_bumped():
    assert toml._spec_ == "1.0.0"


def test_library_still_works():
    assert toml.loads(SAMPLE) == {"a": 1, "b": 2}
    assert toml.loads(toml.dumps(toml.loads(SAMPLE))) == {"a": 1, "b": 2}
