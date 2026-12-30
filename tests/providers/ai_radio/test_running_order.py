"""Unit tests for the running order the AI puts together for an AI Radio show."""

from __future__ import annotations

import datetime
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest
from music_assistant_models.errors import MusicAssistantError
from music_assistant_models.media_items import ItemMapping, ProviderMapping, Track
from music_assistant_models.queue_item import QueueItem, QueueItemOrigin

from music_assistant.controllers.player_queues.helpers import build_queue_item
from music_assistant.providers.ai_radio import running_order
from music_assistant.providers.ai_radio.constants import (
    AI_ORDER_MAX_TRACKS_RANGE,
    AI_ORDER_REPLY_INSTRUCTION,
    ATTR_QUEUE_DJ,
    DEFAULT_AI_ORDER_MAX_TRACKS,
    DEFAULT_AI_ORDER_PROMPT,
    LISTENER_WISH_LIFETIME,
    MAX_LISTENER_WISH_CHARS,
)
from music_assistant.providers.ai_radio.media import AIRadioMediaMixin
from music_assistant.providers.ai_radio.queue_dj import AIRadioQueueDJMixin
from music_assistant.providers.ai_radio.running_order import (
    AIRadioRunningOrderMixin,
    _describe_track,
    _parse_track_order,
)
from music_assistant.providers.ai_radio.storage import AIRadioStorageMixin

from .playback import queue_controller

QUEUE_ID = "player_a"
SHOW_URI = "ai_radio://radio/evening"


class OrderRadio(AIRadioRunningOrderMixin, AIRadioQueueDJMixin, AIRadioMediaMixin):
    """Harness with one show on a real queue and an AI that gives a canned reply."""

    instance_id = "ai_radio"
    domain = "ai_radio"

    def __init__(
        self, playlist: list[Track], reply: str | Exception = "[]", **station: Any
    ) -> None:
        """
        Initialize with the songs of the show's source playlist.

        :param playlist: The songs in the playlist, drawn in this order.
        :param reply: The reply the AI gives.
        :param station: Settings of the station.
        """
        self.logger = logging.getLogger("tests.ai_radio.running_order")
        self.reply = reply
        self.queries: list[str] = []
        self.playlist = playlist
        self._show_library_ids: dict[str, str] = {}
        self._listener_wishes: dict[str, tuple[float, str]] = {}
        self._ordering_queues: set[str] = set()
        # the draw stays in playlist order, so a test can tell what the AI changed
        self._stations: dict[str, dict[str, Any]] = {
            "evening": {
                "id": "evening",
                "track_order": "ai",
                "shuffle_source_tracks": False,
                **station,
            }
        }
        self.queues = queue_controller(None)
        self.queues.signal_update = MagicMock()  # type: ignore[method-assign]
        self.mass: Any = SimpleNamespace(player_queues=self.queues)

    def _configured_now(self) -> datetime.datetime:
        return datetime.datetime(2026, 9, 28, 22, 15, tzinfo=ZoneInfo("Europe/Berlin"))

    async def _fetch_source_tracks(
        self, station: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], str]:
        songs = [
            {"index": n, "songinfo": song.name, "duration": song.duration, "media_item": song}
            for n, song in enumerate(self.playlist)
        ]
        return songs, "Playlist"

    async def _ask_ai(self, query: str, timeout: float) -> str:
        self.queries.append(query)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def fill(self, items: list[QueueItem]) -> None:
        """Put the given items on the queue."""
        self.queues.update_items(QUEUE_ID, items)

    def names(self) -> list[str]:
        """Return the names of the songs and clips on the queue."""
        items = self.queues.items(QUEUE_ID)
        return [item.media_item.name for item in items if item.media_item]


class StationNormalizer(AIRadioStorageMixin):
    """Storage harness that knows one host, so stations validate."""

    def __init__(self) -> None:
        """Initialize with a single known host."""
        self._hosts = {"mika": {"id": "mika"}}


def _song(name: str, duration: int = 200) -> Track:
    """Build a playable library track."""
    return Track(
        item_id=name,
        provider="library",
        name=name,
        duration=duration,
        provider_mappings={
            ProviderMapping(item_id=name, provider_domain="test", provider_instance="test")
        },
    )


def _item(name: str, container: str | None = SHOW_URI) -> QueueItem:
    """Build a queue item that was played from the given container."""
    origin = None
    if container is not None:
        provider, _, rest = container.partition("://")
        media_type, _, item_id = rest.partition("/")
        origin = QueueItemOrigin(
            container=ItemMapping.from_dict(
                {
                    "item_id": item_id,
                    "provider": provider,
                    "name": item_id,
                    "media_type": media_type,
                    "uri": container,
                }
            )
        )
    return build_queue_item(QUEUE_ID, _song(name), userid="emma", origin=origin)


def _show(*names: str) -> list[QueueItem]:
    """Build the queue items of the show's drawn songs."""
    return [_item(name) for name in names]


def _songs(count: int) -> list[dict[str, Any]]:
    """Build source songs as the show draws them."""
    return [
        {"index": n, "songinfo": f"Artist {n} - Song {n}", "duration": 200 + n}
        for n in range(count)
    ]


def _station(**overrides: Any) -> dict[str, Any]:
    """Build a raw station as a client would send it."""
    return {
        "id": "musikentdecker",
        "name": "Musikentdecker",
        "source_playlist_id": "42",
        "host_id": "mika",
        **overrides,
    }


@pytest.mark.parametrize(
    ("reply", "expected", "placed"),
    [
        ("[3, 1, 2]", [2, 0, 1], 3),
        ("Here you go:\n```json\n[2, 3, 1]\n```", [1, 2, 0], 3),
        ("[2, 2, 9, 0, 1]", [1, 0, 2], 2),
        ("[true, 3]", [2, 0, 1], 1),
        ("no idea", [0, 1, 2], 0),
        ("[1, 2", [0, 1, 2], 0),
        ('{"order": [3, 2, 1]}', [2, 1, 0], 3),
    ],
)
def test_every_song_plays_once_whatever_the_ai_answers(
    reply: str, expected: list[int], placed: int
) -> None:
    """Placed songs lead, repeats and wrong numbers are ignored, the rest keep their draw."""
    assert _parse_track_order(reply, 3) == (expected, placed)


def test_a_song_is_described_with_album_year_genre_and_length() -> None:
    """The AI sees what it needs to judge whether two songs belong together."""
    track = {
        "songinfo": "Bilderbuch - Maschin",
        "duration": 245,
        "media_item": SimpleNamespace(
            album=SimpleNamespace(name="Schick Schock", year=2015),
            metadata=SimpleNamespace(genres={"indie pop", "austropop"}),
        ),
    }

    assert _describe_track(track) == (
        "Bilderbuch - Maschin (Schick Schock; 2015; austropop, indie pop; 4:05)"
    )
    assert _describe_track({"songinfo": "Solo - Song"}) == "Solo - Song"


async def test_a_show_plays_in_the_order_the_ai_picks() -> None:
    """The songs on the queue are swapped for the AI's order, as plays of the same show."""
    radio = OrderRadio([_song("a"), _song("b"), _song("c")], reply="[3, 1, 2]")
    radio.fill(_show("a", "b", "c"))

    await radio._order_show(QUEUE_ID, 0, "evening")

    assert radio.names() == ["c", "a", "b"]
    items = radio.queues.items(QUEUE_ID)
    assert {item.userid for item in items} == {"emma"}
    assert {
        item.origin.container.uri for item in items if item.origin and item.origin.container
    } == {SHOW_URI}
    assert not radio._ordering_queues


async def test_the_ai_picks_from_more_than_the_show_has_time_for() -> None:
    """The show is cut to its length after the AI ordered it, not before."""
    playlist = [_song(name, duration=60) for name in "abcdef"]
    radio = OrderRadio(playlist, reply="[6, 5, 4]", max_duration_minutes=2)
    radio.fill(_show("a", "b"))

    await radio._order_show(QUEUE_ID, 0, "evening")

    assert radio.names() == ["f", "e"]


async def test_only_the_stations_pick_of_songs_is_ordered() -> None:
    """A long playlist is cut to the station's maximum before the AI sees it."""
    radio = OrderRadio([_song(f"s{n}") for n in range(30)], reply="[2]", ai_order_max_tracks=10)
    radio.fill(_show("s0", "s1"))

    await radio._order_show(QUEUE_ID, 0, "evening")

    assert len(radio.names()) == 10
    assert "11. " not in radio.queries[0]


async def test_what_plays_around_the_show_stays() -> None:
    """Only the show's own songs are swapped when it starts in the middle of a queue."""
    radio = OrderRadio([_song("a"), _song("b")], reply="[2, 1]")
    clip = _item("clip", container=None)
    clip.extra_attributes[ATTR_QUEUE_DJ] = True
    first, second = _show("a", "b")
    radio.fill(
        [_item("before", container=None), first, clip, second, _item("behind", container=None)]
    )

    await radio._order_show(QUEUE_ID, 1, "evening")

    # the clip announced songs that changed places, so it goes with them
    assert radio.names() == ["before", "b", "a", "behind"]


@pytest.mark.parametrize("reply", [MusicAssistantError("engine offline"), ValueError(), "no idea"])
async def test_a_failing_ai_plays_the_show_as_drawn(reply: str | Exception) -> None:
    """A failing AI costs the running order, never the show."""
    radio = OrderRadio([_song("a"), _song("b")], reply=reply)
    radio.fill(_show("a", "b"))

    await radio._order_show(QUEUE_ID, 0, "evening")

    assert radio.names() == ["a", "b"]
    assert not radio._ordering_queues


async def test_a_queue_that_changed_meanwhile_is_left_alone() -> None:
    """Something else played while the AI was thinking keeps its place."""
    radio = OrderRadio([_song("a"), _song("b")])

    async def _replaced(*_args: Any, **_kwargs: Any) -> str:
        assert QUEUE_ID in radio._ordering_queues
        radio.fill(_show("x", "y"))
        return "[2, 1]"

    radio._ask_ai = AsyncMock(side_effect=_replaced)  # type: ignore[method-assign]
    radio.fill(_show("a", "b"))

    await radio._order_show(QUEUE_ID, 0, "evening")

    assert radio.names() == ["x", "y"]


@pytest.mark.parametrize("track_order", ["shuffle", "playlist"])
async def test_other_stations_never_ask_the_ai(track_order: str) -> None:
    """A station that shuffles or follows its playlist starts without the AI."""
    radio = OrderRadio([_song("a"), _song("b")], reply="[2, 1]", track_order=track_order)
    radio.fill(_show("a", "b"))

    await radio._order_show(QUEUE_ID, 0, "evening")

    assert radio.queries == []
    assert radio.names() == ["a", "b"]


async def test_listing_a_show_never_asks_the_ai() -> None:
    """Looking at a show's songs draws them within the station's limits, without the AI."""
    radio = OrderRadio([_song(f"s{n}") for n in range(30)], ai_order_max_tracks=10)

    tracks = await radio.get_radio_tracks("evening")

    assert len(tracks) == 10
    assert radio.queries == []


async def test_a_wish_shapes_the_next_show_only() -> None:
    """A wish is asked for once and does not reach the start after it."""
    radio = OrderRadio([_song("a"), _song("b")], reply="[2, 1]")
    radio.fill(_show("a", "b"))
    await radio.set_listener_wish("evening", "  calm, we are cooking ")

    await radio._order_show(QUEUE_ID, 0, "evening")
    await radio._order_show(QUEUE_ID, 0, "evening")

    assert "The listener's wish for this show: calm, we are cooking." in radio.queries[0]
    assert "wish" not in radio.queries[1]


async def test_a_wish_is_bounded_and_can_be_taken_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wish is cut to its maximum, goes when emptied and expires when no show starts."""
    clock = MagicMock(return_value=1000.0)
    monkeypatch.setattr(running_order, "time", SimpleNamespace(monotonic=clock))
    radio = OrderRadio([])

    await radio.set_listener_wish("evening", "x" * 2000)
    assert radio._take_listener_wish("evening") == "x" * MAX_LISTENER_WISH_CHARS

    await radio.set_listener_wish("evening", "party")
    await radio.set_listener_wish("evening", " ")
    assert radio._take_listener_wish("evening") == ""

    await radio.set_listener_wish("evening", "party")
    clock.return_value += LISTENER_WISH_LIFETIME
    assert radio._take_listener_wish("evening") == ""

    with pytest.raises(KeyError):
        await radio.set_listener_wish("nope", "party")


async def test_a_wish_is_forgotten_without_an_ai_running_order() -> None:
    """A wish does not wait for the station to switch to an AI running order."""
    radio = OrderRadio([], track_order="shuffle")
    radio._replace_show_songs = AsyncMock()  # type: ignore[method-assign]
    await radio.set_listener_wish("evening", "party")

    await radio._order_show(QUEUE_ID, 0, "evening")

    radio._replace_show_songs.assert_not_awaited()
    assert radio._listener_wishes == {}


def test_the_default_prompt_is_anchored_to_the_show_start() -> None:
    """Without a custom prompt the built-in one asks for time of day, variety and fit."""
    query = OrderRadio([])._ai_order_query(_songs(2), {}, "")

    assert query.startswith(DEFAULT_AI_ORDER_PROMPT.split("<timestamp>", maxsplit=1)[0])
    assert "Monday 28 September 2026, 22:15 CEST" in query
    assert "1. Artist 0 - Song 0" in query
    assert query.endswith(AI_ORDER_REPLY_INSTRUCTION)


def test_a_custom_prompt_replaces_the_default() -> None:
    """The station's own prompt replaces the default, but never the reply format."""
    station = {"ai_order_prompt": "Only slow songs after <timestamp>."}

    query = OrderRadio([])._ai_order_query(_songs(2), station, "")

    assert query.startswith("Only slow songs after Monday 28 September 2026, 22:15 CEST.")
    assert DEFAULT_AI_ORDER_PROMPT not in query
    assert query.endswith(AI_ORDER_REPLY_INSTRUCTION)


@pytest.mark.parametrize(
    ("raw", "track_order", "shuffle"),
    [
        ({"shuffle_source_tracks": True}, "shuffle", True),
        ({"shuffle_source_tracks": False}, "playlist", False),
        ({"track_order": "ai", "shuffle_source_tracks": False}, "ai", True),
        ({"track_order": "playlist", "shuffle_source_tracks": True}, "playlist", False),
        ({"track_order": "nonsense", "shuffle_source_tracks": False}, "playlist", False),
    ],
)
def test_the_track_order_follows_what_the_station_asked_for(
    raw: dict[str, Any], track_order: str, shuffle: bool
) -> None:
    """A station saved before the running order existed keeps the order it had."""
    station = StationNormalizer()._normalize_station(_station(**raw))

    assert station["track_order"] == track_order
    assert station["shuffle_source_tracks"] is shuffle


def test_the_running_order_settings_are_normalized() -> None:
    """The song pick stays within range, and the prompt is stored trimmed."""
    normalizer = StationNormalizer()
    low, high = AI_ORDER_MAX_TRACKS_RANGE

    default = normalizer._normalize_station(_station())
    tiny = normalizer._normalize_station(_station(ai_order_max_tracks=1))
    huge = normalizer._normalize_station(
        _station(ai_order_max_tracks="9999", ai_order_prompt="  Chill.  ")
    )

    assert default["ai_order_max_tracks"] == DEFAULT_AI_ORDER_MAX_TRACKS
    assert default["ai_order_prompt"] == ""
    assert tiny["ai_order_max_tracks"] == low
    assert huge["ai_order_max_tracks"] == high
    assert huge["ai_order_prompt"] == "Chill."
