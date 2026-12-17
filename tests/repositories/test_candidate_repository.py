"""Research cache: candidates and search snapshots."""

from pathlib import Path

from screening_assistant.domain.candidate import Candidate, CandidateStatus, ScopusRecord
from screening_assistant.repositories.candidate_repository import (
    JsonCandidateRepository,
    SearchSnapshot,
    compute_search_key,
)


def make_candidate(doi: str | None, *, eid: str = "2-s2.0-1") -> Candidate:
    return Candidate(record=ScopusRecord(eid=eid, doi=doi, title="A title"), updated_at="2026-12-17T10:00:00+00:00")


def test_candidate_round_trip(tmp_path: Path) -> None:
    repository = JsonCandidateRepository(tmp_path)
    candidate: Candidate = make_candidate("10.1000/abc").model_copy(update={"status": CandidateStatus.SCREENED_OUT})

    repository.save(candidate)
    assert repository.find("10.1000/abc") == candidate
    assert repository.find("10.1000/other") is None


def test_candidate_without_doi_is_stored_under_its_eid(tmp_path: Path) -> None:
    repository = JsonCandidateRepository(tmp_path)
    candidate: Candidate = make_candidate(None, eid="2-s2.0-99")

    repository.save(candidate)
    assert repository.find("eid:2-s2.0-99") == candidate


def test_dois_with_the_same_file_name_do_not_mix(tmp_path: Path) -> None:
    repository = JsonCandidateRepository(tmp_path)
    repository.save(make_candidate("10.1000/a:b"))
    assert repository.find("10.1000/a_b") is None


def test_unreadable_entry_is_ignored(tmp_path: Path) -> None:
    repository = JsonCandidateRepository(tmp_path)
    repository.save(make_candidate("10.1000/abc"))
    entry: Path = next((tmp_path / "candidates").glob("*.json"))
    
    entry.write_text("{broken", encoding="utf-8")
    assert repository.find("10.1000/abc") is None


def test_snapshot_round_trip_is_keyed_by_query_and_max_results(tmp_path: Path) -> None:
    repository = JsonCandidateRepository(tmp_path)
    snapshot = SearchSnapshot(
        query='Q', max_results=10, searched_at="2026-12-17", total_results=42, candidate_ids=("10.1000/a",)
    )

    repository.save_snapshot(snapshot)
    assert repository.find_snapshot('Q', 10) == snapshot
    assert repository.find_snapshot('Q', 20) is None
    assert repository.find_snapshot("other", 10) is None


def test_search_key_ignores_surrounding_whitespace() -> None:
    assert compute_search_key("  Q ", 10) == compute_search_key('Q', 10)