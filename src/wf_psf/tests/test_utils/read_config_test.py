"""Tests of the reading of configuration sections."""

from dataclasses import dataclass

import pytest

from wf_psf.utils.read_config import RecursiveNamespace, read_section


@dataclass
class _Config:
    enabled: bool = False
    nested: dict | None = None


@pytest.mark.parametrize(
    "section",
    [{"enabled": True}, RecursiveNamespace(enabled=True)],
    ids=["dict", "namespace"],
)
def test_a_section_becomes_a_dict(section):
    assert read_section(section, _Config, "test") == {"enabled": True}
    assert _Config(**read_section(section, _Config, "test")).enabled


def test_a_missing_section_gives_the_defaults():
    assert read_section(None, _Config, "test") == {}


def test_a_nested_section_is_left_as_it_is():
    values = read_section(RecursiveNamespace(nested={"key": 1}), _Config, "test")
    assert isinstance(values["nested"], RecursiveNamespace)
    assert values["nested"].key == 1


def test_an_unknown_key_is_refused():
    with pytest.raises(ValueError, match=r"\['enable'\] in the 'test' section"):
        read_section({"enable": True}, _Config, "test")
