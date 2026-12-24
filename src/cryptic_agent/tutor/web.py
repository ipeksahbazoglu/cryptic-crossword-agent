"""The tutor in the browser: a small JSON API over `Tutor`, and one static page.

    POST /api/practice                {seen: [0, 3]}                -> state
    POST /api/clue                    {clue, enumeration, pattern}  -> state
    POST /api/sessions/{id}/turn      {action, text}                -> messages, state
    GET  /api/sessions/{id}/progress                                -> what a turn is doing

A turn answers only when its reply has passed the answer check, so nothing is streamed: the
page polls `progress` meanwhile. The handlers are plain functions, so FastAPI runs each in a
worker thread and a long solve never holds up the server.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cryptic_agent.tutor.chat import Action, InvalidInputError, Session, Tutor

STATIC = Path(__file__).parent / "static"


class PracticeRequest(BaseModel):
    seen: list[int] = Field(default=[], max_length=1000)


class ClueRequest(BaseModel):
    clue: str = Field(max_length=1000)
    enumeration: str = Field(default="", max_length=60)
    pattern: str = Field(default="", max_length=100)


class TurnRequest(BaseModel):
    action: Action
    text: str = Field(default="", max_length=500)


def create_app(tutor: Tutor) -> FastAPI:
    app = FastAPI(title="Cryptic clue tutor")
    # Other websites must not reach this local server through a name of their own.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def find(session_id: str) -> Session:
        session = tutor.sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "That clue is no longer open. Please start another.")
        return session

    @app.post("/api/practice")
    def practice(request: PracticeRequest) -> dict[str, Any]:
        return tutor.practice(request.seen).state()

    @app.post("/api/clue")
    def own_clue(request: ClueRequest) -> dict[str, Any]:
        try:
            return tutor.own_clue(request.clue, request.enumeration, request.pattern).state()
        except InvalidInputError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/sessions/{session_id}/turn")
    def turn(session_id: str, request: TurnRequest) -> dict[str, Any]:
        session = find(session_id)
        if not session.lock.acquire(blocking=False):
            raise HTTPException(409, "I'm still thinking about your last message.")
        try:
            messages = tutor.turn(session, request.action, request.text)
            return {"messages": [asdict(m) for m in messages], "state": session.state()}
        except InvalidInputError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            session.lock.release()

    @app.get("/api/sessions/{session_id}/progress")
    def progress(session_id: str) -> dict[str, str]:
        return {"progress": find(session_id).progress}

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
