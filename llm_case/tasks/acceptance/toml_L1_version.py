"""Hidden acceptance grader for task toml_L1_version."""
import toml

SAMPLE = """
a = 1
b = 2
"""


def test_version_bumped():
    assert toml.__version__ == "0.10.3"


def test_library_still_works():
    assert toml.loads(SAMPLE) == {"a": 1, "b": 2}
    assert toml.loads(toml.dumps(toml.loads(SAMPLE))) == {"a": 1, "b": 2}
