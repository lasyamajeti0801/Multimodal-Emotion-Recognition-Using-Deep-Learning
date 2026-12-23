"""Structural validation tests for Dockerfiles, Compose, Nginx proxy, and .env.example."""

from __future__ import annotations

from pathlib import Path


def test_docker_manifests_and_ignore_exist_and_align() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / ".dockerignore").exists()
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert "postgres:" in compose
    assert "backend:" in compose
    assert "frontend:" in compose
    assert "5432:5432" in compose
    assert "8000:8000" in compose
    assert "8080:80" in compose

    df_back = (root / "docker" / "Dockerfile.backend").read_text(encoding="utf-8")
    assert "alembic upgrade head" in df_back
    assert "backend.app.main:app" in df_back

    df_front = (root / "docker" / "Dockerfile.frontend").read_text(encoding="utf-8")
    assert "npm run build" in df_front
    assert "nginx" in df_front

    nginx = (root / "docker" / "nginx.conf").read_text(encoding="utf-8")
    assert "proxy_pass http://backend:8000/api/;" in nginx
    assert 'proxy_set_header Connection "upgrade";' in nginx

    env_ex = (root / ".env.example").read_text(encoding="utf-8")
    assert "DATABASE_URL=" in env_ex
    assert "MER_DEVICE=" in env_ex
