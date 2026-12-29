"""Single-worker English forum search on localhost. Explicit batches, no cross-client quotas."""

import argparse
from collections import Counter
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .io import GROUPS, read, require
from .backend import BACKENDS

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class QueryBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    queries: list[Question] = Field(min_length=1, max_length=64)
    policy: Literal[
        "retrieval", "fixed0", "fixed2", "fixed6", "fixed10", "probe6", "token_cap", "decision_dp"
    ] = "retrieval"
    limit: int = Field(default=5, ge=1, le=10)


def create_app(engine):
    """The caller supplies an already loaded, single-forum search engine."""
    app = FastAPI(title="Rank1 forum search", version="1", docs_url=None, redoc_url=None)
    model = None
    release = getattr(engine, "release", None)
    if engine.cfg and release and (release / "decision-model.json").is_file():
        require(read(release / "fitted.json")["config"] == engine.cfg, "Controller and reader disagree")
        model = read(release / "decision-model.json")
    admission = BoundedSemaphore(1)
    lock = Lock()
    counts = Counter(requests=0, queries=0, reader_pairs=0, reader_tokens=0, front_pairs=0, busy=0)

    @app.get("/health")
    def health():
        with lock:
            return dict(
                forum=engine.data.forum,
                backend=getattr(engine, "backend", "exact"),
                reader=engine.cfg["reader"] if engine.cfg else None,
                decision_dp=model is not None,
                counters=dict(counts),
            )

    @app.post("/v1/search")
    def search(batch: QueryBatch):
        if batch.policy != "retrieval" and not engine.cfg:
            raise HTTPException(409, "Retrieval-only process. Choose retrieval or load the reader.")
        if batch.policy == "decision_dp" and model is None:
            raise HTTPException(409, "No matched five-depth controller in the release.")
        if not admission.acquire(blocking=False):
            with lock:
                counts["busy"] += 1
            raise HTTPException(429, "Device busy. Retry the same batch.", headers={"Retry-After": "1"})
        try:
            try:
                if batch.policy == "decision_dp":
                    from .decision_live import serve

                    result = serve(engine, batch.queries, model, batch.limit)
                else:
                    result = engine.rank(batch.queries, batch.policy, batch.limit)
            except ValueError as exc:
                raise HTTPException(422, "Input exceeded a model or index limit.") from exc
            cost = result["cost"]
            with lock:
                counts.update(
                    requests=1,
                    queries=len(batch.queries),
                    reader_pairs=cost["reader_pairs"],
                    reader_tokens=cost["reader_tokens"],
                    front_pairs=cost["front_pairs"],
                )
            return result
        finally:
            admission.release()

    return app


def check(engine):
    """Send fresh text through the ASGI path with the private, on-disk index."""
    from fastapi.testclient import TestClient

    queries = [
        "How do I find which process is listening on a port?",
        "How do I see the size of a folder including its subdirectories?",
        "Can I run a long shell command after closing the terminal?",
    ]
    with TestClient(create_app(engine)) as client:
        require(client.get("/health").status_code == 200, "Health check failed")
        for invalid in (
            {"queries": [" "]},
            {"queries": ["abc"], "qid": "1"},
            {"queries": ["abc"], "limit": 11},
        ):
            require(
                client.post("/v1/search", json=invalid).status_code == 422, "Invalid input accepted"
            )
        policies = (
            ["retrieval"]
            if not engine.cfg
            else ["retrieval", "fixed0", "fixed6", "probe6", "token_cap"]
        )
        if client.get("/health").json()["decision_dp"]:
            policies.append("decision_dp")
        for policy in policies:
            response = client.post("/v1/search", json=dict(queries=queries, policy=policy))
            require(response.status_code == 200, "Live request failed")
            answer = response.json()
            require(
                len(answer["results"]) == len(queries)
                and all(len(row["hits"]) == 5 for row in answer["results"]),
                "Incomplete result",
            )
            total = answer["cost"]["reader_pairs"]
            if policy != "token_cap":
                require(
                    total == (18 if policy in ("fixed6", "probe6", "decision_dp") else 0),
                    "Wrong live budget",
                )
            print(
                policy,
                answer["cost"],
                answer["milliseconds"],
                [row["hits"][0]["id"] for row in answer["results"]],
                flush=True,
            )
        print(client.get("/health").json(), flush=True)


if __name__ == "__main__":
    from .runtime import Search
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--release", type=Path)
    p.add_argument("--forum", choices=GROUPS, default="unix")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--retrieval-only", action="store_true")
    choice.add_argument("--portable", action="store_true")
    p.add_argument("--backend", choices=BACKENDS, default="exact")
    p.add_argument("--check", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    engine = Search(a.root, a.device, a.retrieval_only or a.portable, a.release, a.backend).open(
        a.forum
    )
    if a.portable:
        from .portable import attach

        attach(engine)
    if a.check:
        check(engine)
    else:
        uvicorn.run(create_app(engine), host="127.0.0.1", port=a.port, workers=1, access_log=False)
