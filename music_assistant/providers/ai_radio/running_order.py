"""Running order the AI puts together for an AI Radio show."""
# mypy: disable-error-code=attr-defined

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from music_assistant_models.errors import MusicAssistantError

from music_assistant.controllers.player_queues.helpers import build_queue_item
from music_assistant.helpers.json import json_loads

from .constants import (
    AI_ORDER_REPLY_INSTRUCTION,
    AI_ORDER_TIMEOUT_SECONDS,
    ATTR_QUEUE_DJ,
    DEFAULT_AI_ORDER_PROMPT,
    LISTENER_WISH_LIFETIME,
    MAX_LISTENER_WISH_CHARS,
    TRACK_ORDER_AI,
)
from .helpers import format_ai_radio_timestamp, track_songinfo

if TYPE_CHECKING:
    import datetime

    from music_assistant_models.queue_item import QueueItem

    from music_assistant.mass import MusicAssistant


class AIRadioRunningOrderMixin:
    """Mixin that lets the AI order the songs of a show before the show starts playing."""

    if TYPE_CHECKING:
        mass: MusicAssistant
        logger: logging.Logger
        _stations: dict[str, dict[str, Any]]
        _listener_wishes: dict[str, tuple[float, str]]
        _ordering_queues: set[str]

        def _configured_now(self) -> datetime.datetime: ...

        def _dj_queue_items(self, queue_id: str) -> list[QueueItem]: ...

        def _station_id_from_source_uri(self, uri: str | None) -> str | None: ...

        async def _ask_ai(self, query: str, timeout: float) -> str: ...

        async def _draw_show_tracks(self, station: dict[str, Any]) -> list[dict[str, Any]]: ...

        def _apply_duration_cap(
            self, tracks: list[dict[str, Any]], max_minutes: float
        ) -> list[dict[str, Any]]: ...

    async def set_listener_wish(self, station_id: str, wish: str | None) -> None:
        """
        Set a wish for the next start of a show, which an AI running order follows.

        The wish applies once and is dropped when the show does not start soon after.

        :param station_id: The station id of the show.
        :param wish: The wish, e.g. "calm, we are cooking"; empty or None to take it back.
        """
        if station_id not in self._stations:
            raise KeyError(f"Unknown station id: {station_id}")
        if text := (wish or "").strip()[:MAX_LISTENER_WISH_CHARS]:
            self._listener_wishes[station_id] = (time.monotonic(), text)
        else:
            self._listener_wishes.pop(station_id, None)

    async def _order_show(self, queue_id: str, start_index: int, station_id: str) -> None:
        """
        Put the songs of a show that is about to start into the order the AI picks.

        A station that does not ask for an AI running order is left as it is, and so is the
        show when anything goes wrong: that costs the running order, never the show.

        :param queue_id: The queue that is about to start playing.
        :param start_index: The queue index the show starts at.
        :param station_id: The station id of the show.
        """
        wish = self._take_listener_wish(station_id)
        station = self._stations.get(station_id)
        if station is None or station.get("track_order") != TRACK_ORDER_AI:
            return
        # the DJ holds off meanwhile, or it would plan and render breaks between songs that
        # are about to change places
        self._ordering_queues.add(queue_id)
        try:
            await self._replace_show_songs(queue_id, start_index, station, wish)
        except Exception as err:  # noqa: BLE001 - the show must start whatever failed here
            self.logger.warning(
                "AI running order for show %s failed, playing the songs shuffled: %s",
                station_id,
                err,
            )
        finally:
            self._ordering_queues.discard(queue_id)

    def _take_listener_wish(self, station_id: str) -> str:
        """Return the wish set for this start of a show and forget it."""
        set_at, wish = self._listener_wishes.pop(station_id, (0.0, ""))
        return wish if time.monotonic() - set_at < LISTENER_WISH_LIFETIME else ""

    async def _replace_show_songs(
        self, queue_id: str, start_index: int, station: dict[str, Any], wish: str
    ) -> None:
        """
        Swap the drawn songs of a show on a queue for a running order by the AI.

        :param queue_id: The queue that holds the show.
        :param start_index: The queue index the show starts at.
        :param station: The station of the show.
        :param wish: The listener's wish for this show, empty for none.
        """
        station_id = str(station["id"])
        drawn = _songs(self._show_items(queue_id, start_index, station_id))
        if not drawn:
            return
        # drawn again rather than taken from the queue: the queue holds the show cut to its
        # duration already, while the AI picks from everything the station offers it
        pool = await self._draw_show_tracks(station)
        if len(pool) < 2:
            return
        reply = await self._ask_ai(
            self._ai_order_query(pool, station, wish), timeout=AI_ORDER_TIMEOUT_SECONDS
        )
        order, placed = _parse_track_order(reply, len(pool))
        if not placed:
            raise MusicAssistantError("the answer holds no song numbers")
        self.logger.info(
            "AI running order for show %s: %d of %d songs placed, the rest appended",
            station_id,
            placed,
            len(pool),
        )
        songs = self._apply_duration_cap(
            [pool[index] for index in order], float(station.get("max_duration_minutes") or 0.0)
        )
        # nothing awaits between this check and the swap
        current = self._show_items(queue_id, start_index, station_id)
        if [item.queue_item_id for item in _songs(current)] != [
            item.queue_item_id for item in drawn
        ]:
            self.logger.debug("Queue %s changed while the AI ordered its show", queue_id)
            return
        items = [
            build_queue_item(
                queue_id, song["media_item"], userid=drawn[0].userid, origin=drawn[0].origin
            )
            for song in songs
        ]
        behind_show = self._dj_queue_items(queue_id)[start_index + len(current) :]
        await self.mass.player_queues.load(
            queue_id,
            [*items, *behind_show],
            insert_at_index=start_index,
            keep_remaining=False,
        )

    def _show_items(self, queue_id: str, start_index: int, station_id: str) -> list[QueueItem]:
        """Return the unbroken run of a show's songs, and breaks between them, from an index on."""
        show_items: list[QueueItem] = []
        for item in self._dj_queue_items(queue_id)[start_index:]:
            if not item.extra_attributes.get(ATTR_QUEUE_DJ):
                container = item.origin.container if item.origin else None
                uri = container.uri if container else None
                if self._station_id_from_source_uri(uri) != station_id:
                    break
            show_items.append(item)
        return show_items

    def _ai_order_query(
        self, tracks: list[dict[str, Any]], station: dict[str, Any], wish: str
    ) -> str:
        """
        Return the request that asks the AI for a running order of the given songs.

        :param tracks: The songs to order.
        :param station: The station of the show.
        :param wish: The listener's wish for this show, empty for none.
        """
        prompt = str(station.get("ai_order_prompt") or "").strip() or DEFAULT_AI_ORDER_PROMPT
        prompt = prompt.replace("<timestamp>", format_ai_radio_timestamp(self._configured_now()))
        parts = [prompt]
        if wish:
            parts.append(
                f"The listener's wish for this show: {wish}. Follow it where the songs allow."
            )
        songs = "\n".join(
            f"{number}. {_describe_track(track)}" for number, track in enumerate(tracks, start=1)
        )
        parts.append(f"The songs:\n{songs}")
        parts.append(AI_ORDER_REPLY_INSTRUCTION)
        return "\n\n".join(parts)


def _songs(items: list[QueueItem]) -> list[QueueItem]:
    """Return the given queue items without the host's breaks."""
    return [item for item in items if not item.extra_attributes.get(ATTR_QUEUE_DJ)]


def _describe_track(track: dict[str, Any]) -> str:
    """Return one line telling the AI what a song is: who, what, when, which genre, how long."""
    details: list[str] = []
    media_item = track.get("media_item")
    album: Any = getattr(media_item, "album", None)
    if album_name := str(getattr(album, "name", None) or ""):
        details.append(album_name)
    if year := getattr(album, "year", None):
        details.append(str(year))
    metadata: Any = getattr(media_item, "metadata", None)
    if genres := sorted(getattr(metadata, "genres", None) or []):
        details.append(", ".join(genres[:3]))
    duration = track.get("duration")
    if isinstance(duration, (int, float)) and duration > 0:
        details.append(f"{int(duration) // 60}:{int(duration) % 60:02d}")
    line = track_songinfo(track)
    return f"{line} ({'; '.join(details)})" if details else line


def _parse_track_order(reply: str, count: int) -> tuple[list[int], int]:
    """
    Return the running order the AI answered as 0-based positions, and how many it placed.

    Songs it left out, repeated or numbered wrongly keep their drawn order after the ones it
    placed, so every song still plays exactly once.

    :param reply: The AI's answer, expected to hold a JSON array of 1-based song numbers.
    :param count: How many songs it was asked to order.
    """
    # a dict keeps the order and drops repeats
    placed: dict[int, None] = {}
    start, end = reply.find("["), reply.rfind("]")
    if 0 <= start < end:
        try:
            numbers = json_loads(reply[start : end + 1])
        except ValueError:
            numbers = []
        for number in numbers if isinstance(numbers, list) else []:
            if type(number) is int and 1 <= number <= count:
                placed[number - 1] = None
    rest = [index for index in range(count) if index not in placed]
    return [*placed, *rest], len(placed)
