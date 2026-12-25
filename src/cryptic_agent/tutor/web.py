"""The tutor in the browser: a small JSON API over `Tutor`, and one static page.

    POST /api/conversations                 (a new chat)            -> messages, state
    GET  /api/conversations/{id}            (503 without a database) -> messages, state
    POST /api/conversations/{id}/turn       {action, text, session} -> messages, state, warning
                                            (409 with the state if another clue is open by now)
    GET  /api/conversations/{id}/progress                           -> what a turn is doing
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
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cryptic_agent.tutor.chat import Action, Conversation, Tutor
from cryptic_agent.tutor.store import StoreError
from cryptic_agent.tutor.typed import InvalidInputError

STATIC = Path(__file__).parent / "static"
NO_DATABASE = "I can't reach the database just now. Please try again in a moment."
MOVED_ON = (
    "This chat has moved on to another clue, perhaps in another tab. I've brought the display up "
    "to date: please try that again."
)
NO_RESUME = (
    "I can't reopen your last chat without the database. It's still saved: restart the chat "
    "once Postgres is running, then reload this page. Until then, this is a new one."
)
Text = Annotated[str, AfterValidator(lambda text: text.replace("\0", ""))]


class TurnRequest(BaseModel):
    action: Action
    text: Text = Field(default="", max_length=500)
    session: str | None = None  # the clue the page is showing, as `state` names it


def create_app(tutor: Tutor) -> FastAPI:
    app = FastAPI(title="Cryptic clue tutor")
    # Other websites must not reach this local server through a name of their own.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def find(chat_id: str) -> Conversation:
        try:
            chat = tutor.find(chat_id)
        except StoreError as exc:
            raise HTTPException(503, NO_DATABASE) from exc
        if chat is None:
            raise HTTPException(404, "That chat is no longer open. Reload the page for a new one.")
        return chat

    def state(chat: Conversation) -> dict[str, Any]:
        # "saved": the page only remembers a chat that can be brought back.
        return chat.state() | {"saved": tutor.store is not None}

    @app.post("/api/conversations")
    def open_chat() -> dict[str, Any]:
        chat, messages = tutor.open()
        return {"messages": [asdict(m) for m in messages], "state": state(chat)}

    @app.post("/api/conversations/{chat_id}/turn", response_model=None)
    def turn(chat_id: str, request: TurnRequest) -> dict[str, Any] | JSONResponse:
        chat = find(chat_id)
        if not chat.lock.acquire(blocking=False):
            raise HTTPException(409, "I'm still thinking about your last message.")
        try:
            if request.session != (chat.session.id if chat.session else None):
                return JSONResponse({"detail": MOVED_ON, "state": state(chat)}, 409)
            messages = tutor.turn(chat, request.action, request.text)
            return {
                "messages": [asdict(m) for m in messages],
                "state": state(chat),
                "warning": tutor.saving_warning(),
            }
        except InvalidInputError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            chat.lock.release()

    @app.get("/api/conversations/{chat_id}/progress")
    def progress(chat_id: str) -> dict[str, str]:
        return {"progress": find(chat_id).progress}

    @app.get("/api/conversations/{chat_id}")
    def resume(chat_id: str) -> dict[str, Any]:
        if tutor.store is None:  # not 404: the page must keep its note of the chat
            raise HTTPException(503, NO_RESUME)
        chat = find(chat_id)
        with chat.lock:  # wait for a turn that was running when the page reloaded
            try:
                messages = tutor.store.transcript(chat_id)
            except StoreError as exc:
                raise HTTPException(503, NO_DATABASE) from exc
            return {"messages": messages, "state": state(chat)}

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
