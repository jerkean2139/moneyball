"""
Unit tests for moneyball/horse_card.py — race-card persistence + CLI.
"""
import json
import os

import pytest


@pytest.fixture
def isolated_card_db(tmp_path, monkeypatch):
    """Re-point horse_card.DB_PATH at a fresh SQLite file."""
    db = tmp_path / "moneyball.db"
    import horse_card
    monkeypatch.setattr(horse_card, "DB_PATH", str(db))
    return str(db)


def _example_payload(slug="test-race", n_horses=3):
    return {
        "race_context": {
            "track": "Test Park", "race_number": 5,
            "distance_furlongs": 8.0, "surface": "dirt",
            "field_size": n_horses, "race_class": "AOC",
        },
        "horses": [
            {"name": f"H{i+1}", "post": i + 1, "ml_odds": 500 + i * 100,
             "jockey": "J", "trainer": "T", "running_style": "P",
             "speed_fig": 95, "class_rating": 90,
             "last_3_finishes": [3, 2, 1], "days_since": 21,
             "distance_fit": 0.0, "surface_fit": 0.0,
             "trainer_win_pct": 0.15, "jockey_win_pct": 0.15}
            for i in range(n_horses)
        ],
    }


# ── save / load ──────────────────────────────────────────────────────────────


class TestSaveAndLoad:
    def test_save_then_load_round_trip(self, isolated_card_db):
        from horse_card import save_card, load_card
        payload = _example_payload()
        save_card("test-race", payload["race_context"], payload["horses"])
        loaded = load_card("test-race")
        assert loaded["slug"] == "test-race"
        assert loaded["race_context"]["track"] == "Test Park"
        assert len(loaded["horses"]) == 3
        assert loaded["updated_at"] is not None

    def test_load_unknown_slug_returns_none(self, isolated_card_db):
        from horse_card import load_card
        assert load_card("does-not-exist") is None

    def test_save_upserts_existing(self, isolated_card_db):
        from horse_card import save_card, load_card
        payload = _example_payload(n_horses=3)
        save_card("upsert-test", payload["race_context"], payload["horses"])
        # Save again with different horses
        new_horses = payload["horses"] + [{"name": "Newcomer", "post": 4,
                                            "ml_odds": 1000, "running_style": "S",
                                            "speed_fig": 90, "class_rating": 90,
                                            "last_3_finishes": [3], "days_since": 30,
                                            "distance_fit": 0, "surface_fit": 0,
                                            "trainer_win_pct": 0.1, "jockey_win_pct": 0.1}]
        save_card("upsert-test", payload["race_context"], new_horses)
        loaded = load_card("upsert-test")
        assert len(loaded["horses"]) == 4

    def test_invalid_slug_rejected(self, isolated_card_db):
        from horse_card import save_card
        payload = _example_payload()
        with pytest.raises(ValueError, match="alphanumeric"):
            save_card("has spaces!", payload["race_context"], payload["horses"])

    def test_empty_horses_rejected(self, isolated_card_db):
        from horse_card import save_card
        with pytest.raises(ValueError, match="non-empty"):
            save_card("empty", {"track": "X"}, [])

    def test_missing_context_rejected(self, isolated_card_db):
        from horse_card import save_card
        with pytest.raises(ValueError):
            save_card("nocontext", None, _example_payload()["horses"])


class TestListAndDelete:
    def test_list_empty(self, isolated_card_db):
        from horse_card import list_cards
        assert list_cards() == []

    def test_list_after_save(self, isolated_card_db):
        from horse_card import save_card, list_cards
        payload = _example_payload()
        save_card("a-race", payload["race_context"], payload["horses"])
        save_card("b-race", payload["race_context"], payload["horses"])
        slugs = {c["slug"] for c in list_cards()}
        assert slugs == {"a-race", "b-race"}

    def test_delete_existing(self, isolated_card_db):
        from horse_card import save_card, delete_card, load_card
        payload = _example_payload()
        save_card("doomed", payload["race_context"], payload["horses"])
        assert delete_card("doomed") is True
        assert load_card("doomed") is None

    def test_delete_unknown_returns_false(self, isolated_card_db):
        from horse_card import delete_card
        assert delete_card("nope") is False


class TestScoreSavedCard:
    def test_score_existing(self, isolated_card_db):
        from horse_card import save_card, score_saved_card
        payload = _example_payload()
        save_card("scored", payload["race_context"], payload["horses"])
        result = score_saved_card("scored")
        assert result["slug"] == "scored"
        assert len(result["scored"]) == 3
        # Probabilities sum to ~1
        total = sum(e["win_prob"] for e in result["scored"])
        assert total == pytest.approx(1.0, abs=1e-2)
        assert isinstance(result["formatted"], str)
        assert "Test Park" in result["formatted"]

    def test_score_unknown_returns_none(self, isolated_card_db):
        from horse_card import score_saved_card
        assert score_saved_card("ghost") is None


class TestCli:
    def test_ingest_score_list_delete(self, isolated_card_db, monkeypatch,
                                      tmp_path, capsys):
        import horse_card
        monkeypatch.setattr(horse_card, "DB_PATH", isolated_card_db)
        from horse_card import _cli

        payload = _example_payload()
        json_path = tmp_path / "card.json"
        json_path.write_text(json.dumps(payload))

        # Ingest from file
        rc = _cli(["ingest", "cli-test", str(json_path)])
        assert rc == 0
        assert "saved card: cli-test" in capsys.readouterr().out

        # List
        rc = _cli(["list"])
        assert rc == 0
        assert "cli-test" in capsys.readouterr().out

        # Score
        rc = _cli(["score", "cli-test"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "Test Park" in out
        # All 3 horses listed
        for i in range(1, 4):
            assert f"H{i}" in out

        # Delete
        rc = _cli(["delete", "cli-test"])
        assert rc == 0
        # Score after delete
        rc = _cli(["score", "cli-test"])
        assert rc == 2

    def test_ingest_unknown_path(self, isolated_card_db, monkeypatch, capsys):
        import horse_card
        monkeypatch.setattr(horse_card, "DB_PATH", isolated_card_db)
        from horse_card import _cli
        rc = _cli(["ingest", "x", "/tmp/does-not-exist-12345.json"])
        assert rc == 2

    def test_score_unknown_slug(self, isolated_card_db, monkeypatch, capsys):
        import horse_card
        monkeypatch.setattr(horse_card, "DB_PATH", isolated_card_db)
        from horse_card import _cli
        rc = _cli(["score", "ghost"])
        assert rc == 2

    def test_delete_unknown_slug(self, isolated_card_db, monkeypatch, capsys):
        import horse_card
        monkeypatch.setattr(horse_card, "DB_PATH", isolated_card_db)
        from horse_card import _cli
        rc = _cli(["delete", "ghost"])
        assert rc == 2

    def test_list_empty(self, isolated_card_db, monkeypatch, capsys):
        import horse_card
        monkeypatch.setattr(horse_card, "DB_PATH", isolated_card_db)
        from horse_card import _cli
        rc = _cli(["list"])
        assert rc == 0
        assert "no cards" in capsys.readouterr().out


class TestExampleFile:
    def test_example_card_is_valid_json_and_loadable(self):
        """The committed example card should be valid input for save_card."""
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", ".."))
        example = os.path.join(
            repo_root, "horse_card_examples",
            "kentucky-derby-2026.example.json")
        assert os.path.exists(example), f"missing example: {example}"
        with open(example) as fh:
            data = json.load(fh)
        assert "race_context" in data
        assert "horses" in data
        assert len(data["horses"]) == 20  # full Derby field

    def test_example_card_scores_end_to_end(self, isolated_card_db, monkeypatch):
        """Round-trip the example file through save → score and verify shape."""
        import horse_card
        monkeypatch.setattr(horse_card, "DB_PATH", isolated_card_db)

        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", ".."))
        example = os.path.join(
            repo_root, "horse_card_examples",
            "kentucky-derby-2026.example.json")
        with open(example) as fh:
            data = json.load(fh)

        from horse_card import save_card, score_saved_card
        save_card("kd-2026-test", data["race_context"], data["horses"])
        result = score_saved_card("kd-2026-test")
        assert result is not None
        # All 20 horses scored
        assert len(result["scored"]) == 20
        # Probs sum to 1
        total = sum(e["win_prob"] for e in result["scored"])
        assert total == pytest.approx(1.0, abs=1e-2)
        # Some overlays detected (or not — but the field shouldn't crash)
        assert isinstance(result["formatted"], str)
        assert "Churchill Downs" in result["formatted"]
