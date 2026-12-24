"""The tutor in the browser: a small JSON API over `Tutor`, and one static page.

    POST /api/practice                {seen: [0, 3]}                -> state
    POST /api/clue                    {clue, enumeration, pattern}  -> state
    POST /api/sessions/{id}/turn      {action, text}                -> messages, state, warning
    GET  /api/sessions/{id}/progress                                -> what a turn is doing
    GET  /api/sessions/{id}           (503 without a database)      -> messages, state
    GET  /api/progress                                              -> struggles by technique
    GET  /api/info                                                  -> why nothing is being saved

A turn answers only when its reply has passed the answer check, so nothing is streamed: the
page polls `progress` meanwhile. The handlers are plain functions, so FastAPI runs each in a
worker thread and a long solve never holds up the server.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cryptic_agent.tutor.chat import Action, InvalidInputError, Session, Tutor
from cryptic_agent.tutor.store import StoreError

STATIC = Path(__file__).parent / "static"
NO_DATABASE = "I can't reach the database just now. Please try again in a moment."
NO_RESUME = (
    "I can't reopen your last clue without the database. It's still saved: restart the chat "
    "once Postgres is running, then reload this page."
)
Text = Annotated[str, AfterValidator(lambda text: text.replace("\0", ""))]


class PracticeRequest(BaseModel):
    seen: list[int] = Field(default=[], max_length=1000)


class ClueRequest(BaseModel):
    clue: Text = Field(max_length=1000)
    enumeration: Text = Field(default="", max_length=60)
    pattern: Text = Field(default="", max_length=100)


class TurnRequest(BaseModel):
    action: Action
    text: Text = Field(default="", max_length=500)


def create_app(tutor: Tutor) -> FastAPI:
    app = FastAPI(title="Cryptic clue tutor")
    # Other websites must not reach this local server through a name of their own.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def find(session_id: str) -> Session:
        try:
            session = tutor.find(session_id)
        except StoreError as exc:
            raise HTTPException(503, NO_DATABASE) from exc
        if session is None:
            raise HTTPException(404, "That clue is no longer open. Please start another.")
        return session

    def started(session: Session) -> dict[str, Any]:
        # "saved": the page only remembers a clue that can be brought back.
        return session.state() | {"saved": tutor.store is not None}

    @app.post("/api/practice")
    def practice(request: PracticeRequest) -> dict[str, Any]:
        try:
            return started(tutor.practice(request.seen))
        except InvalidInputError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/clue")
    def own_clue(request: ClueRequest) -> dict[str, Any]:
        try:
            return started(tutor.own_clue(request.clue, request.enumeration, request.pattern))
        except InvalidInputError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/sessions/{session_id}/turn")
    def turn(session_id: str, request: TurnRequest) -> dict[str, Any]:
        session = find(session_id)
        if not session.lock.acquire(blocking=False):
            raise HTTPException(409, "I'm still thinking about your last message.")
        try:
            messages = tutor.turn(session, request.action, request.text)
            return {
                "messages": [asdict(m) for m in messages],
                "state": session.state(),
                "warning": tutor.saving_warning(),
            }
        except InvalidInputError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            session.lock.release()

    @app.get("/api/sessions/{session_id}/progress")
    def progress(session_id: str) -> dict[str, str]:
        return {"progress": find(session_id).progress}

    @app.get("/api/sessions/{session_id}")
    def resume(session_id: str) -> dict[str, Any]:
        if tutor.store is None:  # not 404: the page must keep its note of the clue
            raise HTTPException(503, NO_RESUME)
        session = find(session_id)
        with session.lock:  # wait for a turn that was running when the page reloaded
            try:
                messages = tutor.store.transcript(session_id)
            except StoreError as exc:
                raise HTTPException(503, NO_DATABASE) from exc
            return {"messages": messages, "state": session.state()}

    @app.get("/api/progress")
    def struggles() -> dict[str, Any]:
        if tutor.store is None:
            return {"saved": False, "techniques": []}
        try:
            rows = tutor.store.struggles()
        except StoreError as exc:
            raise HTTPException(503, NO_DATABASE) from exc
        return {"saved": True, "techniques": [row.model_dump() for row in rows]}

    @app.get("/api/info")
    def info() -> dict[str, str]:
        return {"warning": tutor.saving_warning()}

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
