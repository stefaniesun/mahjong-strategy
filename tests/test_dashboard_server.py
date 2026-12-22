"""Tests for the web training & iteration dashboard (`dashboard/server.py`)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from dashboard.server import create_app


def _client() -> TestClient:
    return TestClient(create_app())


def test_index_returns_html():
    client = _client()
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    assert "四川麻将 AI" in r.text
    assert "/api/overview" in r.text


def test_overview_schema_and_artifacts():
    client = _client()
    r = client.get("/api/overview")
    assert r.status_code == 200
    data = r.json()
    for key in ("generated_at", "registry", "champion", "kpis", "runs", "arenas", "datasets", "zoo", "play_feedback", "commits"):
        assert key in data, f"missing key {key}"

    assert data["kpis"]["generations"] >= 2
    assert data["champion"] is not None
    assert data["champion"]["gen_id"] == data["registry"]["current_champion"]
    assert len(data["runs"]) >= 1
    assert len(data["arenas"]) >= 1
    assert len(data["zoo"]) >= 1
    assert len(data["commits"]) >= 1


def test_arena_detail_leaderboard_matrix_and_diagnose():
    client = _client()
    arena_rel = "training_artifacts/v7_rust_run1/arena_v7_v020_500upd_1600g.json"
    r = client.get("/api/arena", params={"path": arena_rel, "target": "v7_ppo"})
    assert r.status_code == 200
    data = r.json()
    assert data["games"] == 1600
    assert "v7_ppo" in data["policies"]
    assert len(data["leaderboard"]) == len(data["policies"])
    assert "v7_ppo" in data["matrix"]

    diag = data["diagnose"]
    assert diag["policy"] == "v7_ppo"
    buckets = diag["loss_buckets"]
    for bkey in ("dealin_normal", "dealin_vs_flush", "opp_selfdraw_or_kong", "unready_chajiao"):
        assert bkey in buckets
    assert len(diag["worst_cases"]) > 0


def test_file_preview_and_download_allowed():
    client = _client()
    reg_rel = "training_artifacts/v7_league/registry.json"
    r = client.get("/api/file", params={"path": reg_rel})
    assert r.status_code == 200
    payload = r.json()
    assert payload["name"] == "registry.json"
    assert "v7_league_registry_v1" in payload["content"]

    dl = client.get("/api/download", params={"path": reg_rel})
    assert dl.status_code == 200
    assert b"v7_league_registry_v1" in dl.content


def test_file_path_traversal_and_source_confinement_blocked():
    client = _client()
    # Escaping workspace
    r1 = client.get("/api/file", params={"path": "../../Windows/win.ini"})
    assert r1.status_code == 403

    # Inside workspace but outside allowed artifact roots
    r2 = client.get("/api/file", params={"path": "engine/game.py"})
    assert r2.status_code == 403

    r3 = client.get("/api/download", params={"path": "dashboard/server.py"})
    assert r3.status_code == 403
