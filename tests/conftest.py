import hashlib
import os
import uuid

import numpy as np
import psycopg
import pytest

ADMIN = os.environ.get("QUIPU_ADMIN_DSN", "postgresql://quipu:quipu@localhost:5434/quipu")
APP = os.environ.get("QUIPU_TEST_DSN", "postgresql://app:app@localhost:5434/quipu")


@pytest.fixture(scope="session", autouse=True)
def installed():
    from quipu import install
    with psycopg.connect(ADMIN, autocommit=True) as c:
        c.execute("""DO $$ BEGIN
          IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app') THEN
            CREATE ROLE app LOGIN PASSWORD 'app' NOSUPERUSER NOBYPASSRLS; END IF;
          IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pinned') THEN
            CREATE ROLE pinned LOGIN PASSWORD 'pinned' NOSUPERUSER NOBYPASSRLS; END IF;
        END $$""")
    install(ADMIN, app_role="app")
    install(ADMIN, app_role="pinned")


@pytest.fixture
def tenant():
    return "t_" + uuid.uuid4().hex[:10]


class FakeEmbedder:
    """Deterministic bag-of-words embedder: similar wording -> similar vectors."""
    dim = 64

    def embed(self, texts, kind="passage"):
        out = []
        for t in texts:
            v = np.zeros(self.dim)
            for w in t.lower().replace(".", " ").replace(",", " ").split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
            n = np.linalg.norm(v)
            out.append((v / n if n else v + 1e-3).tolist())
        return out


class FakeLLM:
    """Returns canned compact extractions keyed by a word in the passage."""

    def __init__(self, table):
        self.table = table
        self.calls = 0

    def complete(self, prompt, system="", max_tokens=0):
        self.calls += 1
        if "Passages:" not in prompt:
            return "Answer: test"
        body = prompt.split("Passages:", 1)[1]
        out = []
        for block in body.split("\n#")[0:]:
            block = block.strip().lstrip("#")
            if not block:
                continue
            idx, _, text = block.partition("\n")
            out.append(f"#{idx.strip()}")
            for key, lines in self.table.items():
                if key in text:
                    out.extend(lines)
        return "\n".join(out)


@pytest.fixture
def embedder():
    return FakeEmbedder()
