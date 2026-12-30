"""Tests for the log of what happened around each AI Radio break."""

from __future__ import annotations

from music_assistant_models.queue_item import QueueItem

from music_assistant.providers.ai_radio.break_log import AIRadioBreakLogMixin
from music_assistant.providers.ai_radio.constants import (
    ATTR_JINGLE_AFTER,
    ATTR_STATION_ID,
    BREAK_LOG_SIZE,
)


def _break_item(number: int, station_id: str = "st") -> QueueItem:
    """Return the queue item of a break."""
    return QueueItem(
        queue_id="player_a",
        queue_item_id=f"qi_{number}",
        name="Back announce",
        duration=None,
        extra_attributes={ATTR_STATION_ID: station_id},
    )


async def test_the_latest_break_comes_first() -> None:
    """Breaks are listed by when they aired, not by when they were prepared."""
    log = AIRadioBreakLogMixin()
    first, second = _break_item(1), _break_item(2)
    log._note_from_song(second, "crossfade", 3.0)
    log._note_break_due(first, "One.")
    log._note_break_due(second, "Two.")
    # the player asks for the first break once more
    log._note_break_due(first, "One.")

    assert [entry["text"] for entry in await log.get_break_log()] == ["Two.", "One."]
    assert [entry["text"] for entry in await log.get_break_log(limit=1)] == ["Two."]
    assert await log.get_break_log(limit=0) == []


async def test_a_break_that_is_only_prepared_is_not_listed_yet() -> None:
    """A break rendered ahead shows up once it is due, with what was noted before."""
    log = AIRadioBreakLogMixin()
    clip = _break_item(1)
    log._note_from_song(clip, "crossfade", 3.04)

    assert await log.get_break_log() == []

    log._note_break_due(clip, "One.")
    [entry] = await log.get_break_log()
    assert entry["from_song"] == {"kind": "crossfade", "seconds": 3.0}


async def test_the_log_can_be_read_for_one_station() -> None:
    """Breaks of other stations are left out when one is asked for."""
    log = AIRadioBreakLogMixin()
    log._note_break_due(_break_item(1, "one"), "One.")
    log._note_break_due(_break_item(2, "two"), "Two.")

    assert [entry["text"] for entry in await log.get_break_log(station_id="one")] == ["One."]
    assert await log.get_break_log(station_id="other") == []


async def test_the_log_keeps_only_the_latest_breaks() -> None:
    """The oldest breaks make room for new ones."""
    log = AIRadioBreakLogMixin()
    for number in range(BREAK_LOG_SIZE + 5):
        log._note_break_due(_break_item(number), str(number))

    entries = await log.get_break_log(limit=1000)

    assert len(entries) == BREAK_LOG_SIZE
    assert entries[-1]["text"] == "5"


async def test_a_closing_jingle_is_named_as_the_way_into_the_song() -> None:
    """Without a post a break leads into the song by its jingle, or directly."""
    log = AIRadioBreakLogMixin()
    clip = _break_item(1)
    clip.extra_attributes[ATTR_JINGLE_AFTER] = "/media/a.mp3"
    log._note_into_song(clip)
    log._note_break_due(clip, "One.")

    [entry] = await log.get_break_log()
    assert entry["into_song"] == {"kind": "jingle"}
    assert entry["jingle_after"] == "/media/a.mp3"
