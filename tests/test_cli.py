import os
import subprocess
import sys
import uuid

import pytest
from harness import free_port, wait_for

from pgchroma import __version__
from pgchroma.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_doctor(database_url, capsys):
    schema = f"cli_{uuid.uuid4().hex[:8]}"
    assert main(["doctor", "--database-url", database_url, "--schema", schema]) == 0
    out = capsys.readouterr().out
    assert "pgvector" in out and "PostgreSQL" in out


def test_migrate_end_to_end(real_chroma, database_url, capsys):
    pytest.importorskip("chromadb")
    from harness import make_client

    cl = make_client(real_chroma.url)
    c = cl.create_collection(
        "notes", embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )
    c.add(
        ids=[str(i) for i in range(50)],
        embeddings=[[float(i), 1.0, 2.0] for i in range(50)],
        documents=[f"note {i}" for i in range(50)],
    )
    schema = f"cli_{uuid.uuid4().hex[:8]}"
    code = main(
        ["migrate", "--from", real_chroma.url, "--database-url", database_url, "--schema", schema]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "notes" in out and "50" in out and "Verified" in out


def test_migrate_reports_missing_collection(real_chroma, database_url, capsys):
    schema = f"cli_{uuid.uuid4().hex[:8]}"
    code = main(
        [
            "migrate",
            "--from",
            real_chroma.url,
            "--collection",
            "nope",
            "--database-url",
            database_url,
            "--schema",
            schema,
        ]
    )
    assert code == 1
    assert "nope" in capsys.readouterr().out


def test_serve_subprocess(database_url):
    pytest.importorskip("chromadb")
    from harness import make_client

    port = free_port()
    schema = f"cli_{uuid.uuid4().hex[:8]}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "pgchroma", "serve", "--port", str(port), "--schema", schema],
        env={**os.environ, "DATABASE_URL": database_url},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for(f"http://127.0.0.1:{port}")
        client = make_client(f"http://127.0.0.1:{port}")
        col = client.create_collection("served", embedding_function=None)
        col.add(ids=["1"], embeddings=[[1.0, 2.0]])
        assert col.count() == 1
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_errors_keep_names_in_square_brackets(tmp_path, monkeypatch, capsys):
    from pgchroma import export
    from pgchroma.migrate import MigrationError

    async def fail(*args, **kwargs):
        raise MigrationError("Collection [docs] already exists in database [prod]")

    monkeypatch.setattr(export, "export", fail)
    monkeypatch.setattr(export.ChromaSource, "resolve_tenant", lambda self: _value("t"))
    assert main(["export", "--from", "http://localhost:1", "--out", str(tmp_path)]) == 1
    assert "Collection [docs] already exists in database [prod]" in capsys.readouterr().out


async def _value(v):
    return v


def test_unreachable_postgres(capsys):
    url = f"postgresql://u:p@127.0.0.1:{free_port()}/db"
    assert main(["verify", "--from", "http://localhost:1", "--database-url", url]) == 1
    assert "cannot reach Postgres" in capsys.readouterr().out


def test_unreachable_source(tmp_path, monkeypatch, capsys):
    import asyncio

    async def no_wait(_):
        pass

    monkeypatch.setattr(asyncio, "sleep", no_wait)
    source = f"http://127.0.0.1:{free_port()}"
    assert main(["export", "--from", source, "--out", str(tmp_path)]) == 1
    assert "cannot reach the source server" in capsys.readouterr().out


def test_interrupted_export_says_how_to_resume(tmp_path, monkeypatch, capsys):
    from pgchroma import cli

    def interrupt(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_export", interrupt)
    assert main(["export", "--from", "http://localhost:1", "--out", str(tmp_path)]) == 130
    assert "Run the same command again" in capsys.readouterr().out


def test_doctor_shows_index_state(database_url, monkeypatch, capsys):
    import psycopg

    from pgchroma import cli

    monkeypatch.setattr(cli.console, "_width", 200)  # keep table cells on one line
    schema = f"cli_{uuid.uuid4().hex[:8]}"
    args = ["doctor", "--database-url", database_url, "--schema", schema]
    assert main(args) == 0
    cid = uuid.uuid4()
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(f"SET search_path TO {schema}, public")
        conn.execute(
            "INSERT INTO collections (id, database_id, name, configuration, space, dimension) "
            "SELECT %s, id, 'docs', '{}', 'l2', 2 FROM databases",
            (cid,),
        )
        conn.execute(f"CREATE TABLE c_{cid.hex} (embedding vector(2))")
        conn.execute(f"INSERT INTO c_{cid.hex} VALUES ('[1,2]')")
        monkeypatch.setenv("PGCHROMA_INDEX_THRESHOLD", "1")
        capsys.readouterr()
        assert main(args) == 0
        assert "built on the next search" in capsys.readouterr().out
        conn.execute(
            f"CREATE INDEX c_{cid.hex}_hnsw ON c_{cid.hex} USING hnsw (embedding vector_l2_ops)"
        )
        assert main(args) == 0
        assert "hnsw" in capsys.readouterr().out


def test_local_embedding_functions_runtime():
    from pgchroma.cli import build_parser

    def parse(*args):
        return build_parser().parse_args(["migrate", *args]).local_embedding_functions

    flag = "--local-embedding-functions"
    assert parse() is None
    assert parse(flag) == parse(flag, "--no-verify") == "sentence-transformers"
    assert parse(flag, "fastembed") == "fastembed"
