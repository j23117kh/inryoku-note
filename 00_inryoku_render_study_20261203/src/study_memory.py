"""Volatile participant state. No persistence; one process only."""
import asyncio
import time
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class Session:
    memos: list
    started: float = field(default_factory=time.monotonic)
    touched: float = field(default_factory=time.monotonic)
    vectors: dict = field(default_factory=dict)
    relations: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


active_session = ContextVar('study_session', default=None)


def current_session():
    session = active_session.get()
    if session is None:
        raise RuntimeError('Participant session required')
    return session
