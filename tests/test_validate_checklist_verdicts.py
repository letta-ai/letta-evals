import pytest

from letta_evals.graders.scorers import (
    ChecklistResponse,
    CriterionVerdict,
    validate_checklist_verdicts,
)
from letta_evals.models import Sample


def _make_sample() -> Sample:
    return Sample(
        id=0,
        input="q",
        rubric_vars={
            "criteria": [
                {"id": "c1", "text": "first", "weight": 1.0},
                {"id": "c2", "text": "second", "weight": 1.0},
            ]
        },
    )


def test_validate_checklist_verdicts_valid():
    sample = _make_sample()
    response = ChecklistResponse(
        criteria=[
            CriterionVerdict(id="c1", verdict="MET", rationale="ok"),
            CriterionVerdict(id="c2", verdict="UNMET", rationale="no"),
        ]
    )
    criteria, verdicts = validate_checklist_verdicts(sample, response)
    assert [c.id for c in criteria] == ["c1", "c2"]
    assert set(verdicts.keys()) == {"c1", "c2"}


def test_validate_checklist_verdicts_rejects_missing_unknown_duplicate():
    sample = _make_sample()
    response = ChecklistResponse(
        criteria=[
            CriterionVerdict(id="c1", verdict="MET", rationale="ok"),
            CriterionVerdict(id="c1", verdict="MET", rationale="dup"),
            CriterionVerdict(id="c3", verdict="MET", rationale="unknown"),
        ]
    )
    with pytest.raises(ValueError, match="each criterion must be judged exactly once"):
        validate_checklist_verdicts(sample, response)
