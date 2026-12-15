"""Pytest fixtures. Loads the FastAPI app in-process via TestClient."""

import os

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

load_dotenv()

@pytest.fixture(scope="session")
def client():
    """TestClient with lifespan → triggers state.init() once per session."""
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def auth_headers():
    key = os.getenv("API_KEY", "").strip()
    if not key:
        pytest.skip("API_KEY not set in .env")
    return {"X-API-Key": key}
