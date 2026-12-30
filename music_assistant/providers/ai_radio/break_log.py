"""
What happened around each break: its script, its jingles and how it met the songs around it.

Kept in memory for the editor to show, so a post or a talk-over that did not happen can be
told apart from one that was never set up. The reasons are codes a client can translate.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from music_assistant.helpers.datetime import utc

from .constants import (
    ATTR_HOST_ID,
    ATTR_JINGLE,
    ATTR_JINGLE_AFTER,
    ATTR_SESSION_ID,
    ATTR_STATION_ID,
    BREAK_LOG_SIZE,
)

if TYPE_CHECKING:
    from music_assistant_models.queue_item import QueueItem


@dataclass(frozen=True, slots=True)
class BreakReason:
    """Why a break did not meet a song the way it was allowed to."""

    # what happened as a code for clients, e.g. early_vocal
    code: str
    # the same in words, for the server log
    text: str
    # the second or the length the reason is about, if any
    seconds: float | None = None


PLAYER_DOES_NOT_MIX = BreakReason(
    "player_does_not_mix", "the playback method of the player does not mix tracks"
)


@dataclass(slots=True)
class BreakLogEntry:
    """What is known about one break."""

    queue_item_id: str
    section: str
    session_id: str
    station_id: str
    host_id: str
    at: str = ""
    text: str = ""
    jingle_before: str = ""
    jingle_after: str = ""
    # a break cuts in after its song and goes straight into the next, unless noted
    from_song: dict[str, Any] = field(default_factory=lambda: {"kind": "cut"})
    into_song: dict[str, Any] = field(default_factory=lambda: {"kind": "direct"})
    # what kept the break from airing
    skipped: dict[str, str] | None = None


class AIRadioBreakLogMixin:
    """Keeps what happened around the latest breaks."""

    # queue item id -> entry, the oldest first
    _break_log: OrderedDict[str, BreakLogEntry]

    async def get_break_log(
        self, station_id: str | None = None, limit: int = 30
    ) -> list[dict[str, Any]]:
        """
        Return what happened around the latest breaks, newest first.

        :param station_id: Only the breaks of this station's shows, all when None.
        :param limit: How many breaks to return at most.
        """
        entries = [
            asdict(entry)
            for entry in reversed(self._break_entries().values())
            # a break without a time was only prepared so far
            if entry.at and (not station_id or entry.station_id == station_id)
        ]
        return entries[: max(0, limit)]

    def _note_break_due(self, queue_item: QueueItem, text: str) -> None:
        """
        Log that a break is about to air.

        :param queue_item: The clip of the break.
        :param text: The script the host speaks.
        """
        entry = self._break_entry(queue_item)
        entry.text = text
        entry.skipped = None
        entry.jingle_before = str(queue_item.extra_attributes.get(ATTR_JINGLE) or "")
        entry.jingle_after = str(queue_item.extra_attributes.get(ATTR_JINGLE_AFTER) or "")
        self._date_break(entry)

    def _note_break_skipped(self, queue_item: QueueItem, code: str) -> None:
        """
        Log that a break does not air.

        :param queue_item: The clip of the break.
        :param code: What kept it from airing, e.g. tts_failed.
        """
        entry = self._break_entry(queue_item)
        entry.skipped = {"code": code}
        self._date_break(entry)

    def _note_from_song(
        self,
        queue_item: QueueItem,
        kind: str,
        seconds: float | None = None,
        reason: BreakReason | None = None,
    ) -> None:
        """
        Log how the song before blends into a break.

        :param queue_item: The clip of the break.
        :param kind: The transition: talk_over, crossfade or cut.
        :param seconds: How long the two overlap, None when they do not.
        :param reason: Why it is not the transition the break was allowed to have.
        """
        self._break_entry(queue_item).from_song = _transition(kind, seconds, reason)

    def _note_into_song(
        self,
        queue_item: QueueItem,
        seconds: float | None = None,
        reason: BreakReason | None = None,
    ) -> None:
        """
        Log how a break goes into the next song.

        :param queue_item: The clip of the break.
        :param seconds: How long the break carries over the song, None when it does not.
        :param reason: Why a break that was allowed to carry over does not.
        """
        if seconds is not None:
            kind = "post"
        else:
            kind = "jingle" if queue_item.extra_attributes.get(ATTR_JINGLE_AFTER) else "direct"
        self._break_entry(queue_item).into_song = _transition(kind, seconds, reason)

    def _break_entries(self) -> OrderedDict[str, BreakLogEntry]:
        """Return the break log, creating it on first use."""
        if not hasattr(self, "_break_log"):
            self._break_log = OrderedDict()
        return self._break_log

    def _break_entry(self, queue_item: QueueItem) -> BreakLogEntry:
        """Return the log entry of a break, creating it when it has none yet."""
        log = self._break_entries()
        if (entry := log.get(queue_item.queue_item_id)) is None:
            attributes = queue_item.extra_attributes
            entry = log[queue_item.queue_item_id] = BreakLogEntry(
                queue_item_id=queue_item.queue_item_id,
                section=queue_item.name,
                session_id=str(attributes.get(ATTR_SESSION_ID) or ""),
                station_id=str(attributes.get(ATTR_STATION_ID) or ""),
                host_id=str(attributes.get(ATTR_HOST_ID) or ""),
            )
            while len(log) > BREAK_LOG_SIZE:
                log.popitem(last=False)
        return entry

    def _date_break(self, entry: BreakLogEntry) -> None:
        """Give a break its time and its place in the log, the first time it is due."""
        if not entry.at:
            entry.at = utc().isoformat()
            self._break_entries().move_to_end(entry.queue_item_id)


def _transition(kind: str, seconds: float | None, reason: BreakReason | None) -> dict[str, Any]:
    """Return a transition as logged, its seconds rounded to one decimal."""
    transition: dict[str, Any] = {"kind": kind}
    if seconds is not None:
        transition["seconds"] = round(seconds, 1)
    if reason is not None:
        transition["reason"] = {"code": reason.code}
        if reason.seconds is not None:
            transition["reason"]["seconds"] = round(reason.seconds, 1)
    return transition
