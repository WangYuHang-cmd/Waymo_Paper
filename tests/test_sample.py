"""womdcut.sample: the development subset by default; the confirmation part only from frozen code."""
from __future__ import annotations

import numpy as np
import pytest

from womdcut import sample


def test_default_is_the_development_subset(monkeypatch) -> None:
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    assert sample.name() == "dev"
    assert sample.keep(np.array([True, False])).tolist() == [True, False]
    assert sample.describe().startswith("exploratory")


def test_confirmation_part_needs_the_freeze_tag(monkeypatch) -> None:
    monkeypatch.setenv("WOMD_SAMPLE", "confirm")
    monkeypatch.setattr(sample, "TAG", "no-such-tag-for-tests")
    with pytest.raises(sample.NotFrozen):
        sample.name()
    with pytest.raises(sample.NotFrozen):
        sample.keep(np.array([True]))


def test_unknown_sample_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("WOMD_SAMPLE", "all")
    with pytest.raises(ValueError):
        sample.name()
