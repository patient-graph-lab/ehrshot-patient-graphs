"""Patient event loading and leakage-safe censoring.

The one function every graph-construction path must go through is
`events_before`. It's written as plain Python against a small Protocol,
not against meds_reader directly, so the safety-critical logic can be
tested with a synthetic fixture (tests/test_censoring.py) without needing
the real compiled meds_reader library or any real data.

Verified against meds_reader's own README (github.com/som-shahlab/meds_reader):
the class is `SubjectDatabase`, not `PatientDatabase` — see PROJECT_GUIDE.md
Module G for the full correction. `open_database` isolates that real
dependency to one place so nothing else in this package imports it directly.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol


@dataclass(frozen=True)
class Event:
    time: datetime
    code: str
    table: str | None = None
    """OMOP source table (e.g. "condition", "drug_exposure") -- present on
    real meds_reader events, optional here so existing censoring-only
    fixtures that don't care about it don't need updating."""
    visit_id: int | str | None = None
    """Which hospital visit this event belongs to -- present on real
    meds_reader events, used by build_patient_vectors' "per_visit" dedup
    mode (ehrgraph.graphs.vectorize)."""


class SubjectLike(Protocol):
    subject_id: int
    events: Iterable[Event]


def events_before(subject: SubjectLike, prediction_time: datetime) -> list[Event]:
    """The leakage-safe condition: only events strictly before prediction_time.

    Every safe-graph code path calls this. The intentionally-leaky condition
    calls `events_all` instead — two different function names, not one
    function with a flag, so the two code paths are visibly different in a
    diff or a code review rather than one line apart and easy to mix up.
    """
    return [e for e in subject.events if e.time < prediction_time]


def events_within_window(
    subject: SubjectLike, prediction_time: datetime, leak_days: int
) -> list[Event]:
    """A graded leak: everything before prediction_time, plus `leak_days` days
    of the future (strictly before prediction_time + leak_days).

    `leak_days=0` is exactly `events_before` (the safe condition, same strict
    boundary); `events_all` is the limit as `leak_days` grows. Its own function
    name, like the other two, so a graded leak is visible in a diff and never
    one argument away from the safe path. Used by the leak dose-response
    experiments, not by the primary analysis."""
    if leak_days < 0:
        raise ValueError("leak_days must be >= 0")
    cutoff = prediction_time + timedelta(days=leak_days)
    return [e for e in subject.events if e.time < cutoff]


def events_all(subject: SubjectLike) -> list[Event]:
    """The intentionally-leaky condition: full history, no censoring.
    Deliberate negative control — see PROJECT_GUIDE.md Part 1."""
    return list(subject.events)


def open_database(path: str):
    """Thin wrapper around meds_reader.SubjectDatabase. Import is local to
    this function so the rest of the package has no hard dependency on the
    compiled library — only code that actually touches real data needs it
    installed."""
    import meds_reader

    return meds_reader.SubjectDatabase(path)
