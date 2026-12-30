"""How a break meets the songs around it: talking over an outro, crossfades and ducking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from music_assistant_models.enums import CrossfadeMode
from music_assistant_models.media_items import Track

from music_assistant.controllers.streams.constants import get_standard_crossfade_duration
from music_assistant.controllers.streams.smart_fades.helpers import SMART_CROSSFADE_DURATION
from music_assistant.models.plugin import LeadIn

from .break_log import PLAYER_DOES_NOT_MIX, BreakReason
from .constants import (
    ATTR_ALLOW_TALK_OVER,
    DEFAULT_LEAD_IN_SECONDS,
    DEFAULT_POST_DUCK_PERCENT,
    LEAD_IN_MIN_SECONDS,
    POST_MIN_SECONDS,
    POST_TAIL_GAP,
    TALK_OVER_LAST_LINE_SECONDS,
)
from .helpers import coerce_float
from .post_window import lyric_end

if TYPE_CHECKING:
    from collections.abc import Callable

    from music_assistant_models.queue_item import QueueItem
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.mass import MusicAssistant


@dataclass(frozen=True, slots=True)
class LeadInPlan:
    """How the song before a break blends into it, planned against that song."""

    song_item_id: str
    song_seconds: float
    # None for a cut
    lead_in: LeadIn | None = None
    # the voice starts over the song's outro, rather than fading in as the song fades out
    talks_over: bool = False


# the plan of a break without a song before it
_NO_SONG = LeadInPlan(song_item_id="", song_seconds=0.0)


class AIRadioLeadInMixin:
    """Decides how the song before a break blends into it, keeping off the singing."""

    if TYPE_CHECKING:
        mass: MusicAssistant
        logger: logging.Logger

        def _find_clip_item(self, clip_id: str) -> QueueItem | None: ...

        def _host_effects(self, queue_item: QueueItem) -> dict[str, Any]: ...

        def _mixes_item_boundaries(self, queue_id: str) -> bool: ...

        async def _lyric_time(
            self, media_item: Track, read: Callable[[str | None], float | None]
        ) -> tuple[float | None, BreakReason]: ...

        def _note_from_song(
            self,
            queue_item: QueueItem,
            kind: str,
            seconds: float | None = None,
            reason: BreakReason | None = None,
        ) -> None: ...

    # clip id -> the plan made for it
    _lead_in_plans: dict[str, LeadInPlan]

    def get_lead_in(self, streamdetails: StreamDetails) -> LeadIn | None:
        """
        Return how the song before blends into a break, None for a cut.

        :param streamdetails: The stream details of the break about to play.
        """
        queue_item = self._find_clip_item(streamdetails.item_id)
        plan = self._current_lead_in(queue_item) if queue_item is not None else None
        return plan.lead_in if plan is not None else None

    def get_tail_duck_depth(self, streamdetails: StreamDetails) -> float | None:
        """
        Return how far the next song is turned down under a break that carries over its intro.

        :param streamdetails: The stream details of the break.
        """
        queue_item = self._find_clip_item(streamdetails.item_id)
        return _duck_depth(self._host_effects(queue_item)) if queue_item is not None else None

    async def _plan_lead_in(self, queue_item: QueueItem, clip_id: str) -> None:
        """
        Plan how the song before a break blends into it.

        A break from a section that allows it starts over the song's outro once the singing
        is over. Otherwise the host's crossfade applies, kept off the singing.
        """
        effects = self._host_effects(queue_item)
        talk_over = bool(queue_item.extra_attributes.get(ATTR_ALLOW_TALK_OVER))
        crossfade = effects.get("lead_in") == "crossfade"
        if not (talk_over or crossfade):
            return
        song = self._item_before(queue_item)
        if song is None or not isinstance(song.media_item, Track):
            if talk_over and self._plans().get(clip_id) != _NO_SONG:
                self._talk_over_skipped(
                    queue_item,
                    queue_item.name,
                    BreakReason("no_song_before", "no song before the break"),
                )
            self._plans()[clip_id] = _NO_SONG
            return
        seconds = _song_seconds(song)
        planned = self._current_lead_in(queue_item)
        # every path that resolves the clip asks again: the lyrics are looked up, and a skip
        # is logged, once for a song. A song tells its exact length only once it is loaded
        if planned is not None and abs(planned.song_seconds - seconds) < 1:
            return
        cut = LeadInPlan(song_item_id=song.queue_item_id, song_seconds=seconds)
        self._plans()[clip_id] = cut
        self._note_from_song(queue_item, "cut")
        reach, reason = self._lead_in_reach(queue_item.queue_id, seconds)
        if reason is not None:
            if talk_over:
                self._talk_over_skipped(queue_item, song.name, reason)
            return
        singing_ends, lyrics_reason = await self._lyric_time(
            song.media_item, partial(lyric_end, last_line_seconds=TALK_OVER_LAST_LINE_SECONDS)
        )
        gap = coerce_float(effects.get("post_gap_seconds"), POST_TAIL_GAP)
        outro = None if singing_ends is None else seconds - singing_ends - gap
        if talk_over:
            if outro is None:
                self._talk_over_skipped(queue_item, song.name, lyrics_reason)
            elif (overlap := _talk_over_overlap(outro, reach, effects)) < POST_MIN_SECONDS:
                self._talk_over_skipped(
                    queue_item,
                    song.name,
                    BreakReason(
                        "little_outro",
                        f"singing ends at {singing_ends:.1f}s of {seconds:.0f}s, too little outro",
                        seconds=singing_ends,
                    ),
                )
            else:
                self.logger.info(
                    "AI Radio talk-over armed on %s: singing ends at %.1fs of %.0fs, the break "
                    "starts over its last %.1fs",
                    song.name,
                    singing_ends,
                    seconds,
                    overlap,
                )
                self._plans()[clip_id] = LeadInPlan(
                    song_item_id=song.queue_item_id,
                    song_seconds=seconds,
                    lead_in=LeadIn(seconds=overlap, fade_in=False, duck_depth=_duck_depth(effects)),
                    talks_over=True,
                )
                self._note_from_song(queue_item, "talk_over", overlap)
                return
        if not crossfade:
            return
        overlap = min(coerce_float(effects.get("lead_in_seconds"), DEFAULT_LEAD_IN_SECONDS), reach)
        if outro is not None:
            overlap = min(overlap, outro)
        if overlap < LEAD_IN_MIN_SECONDS:
            too_sung = BreakReason("singing_to_end", "its singing runs to the end")
            self.logger.info("AI Radio crossfade left out on %s: %s", song.name, too_sung.text)
            self._note_from_song(queue_item, "cut", reason=too_sung)
            return
        self._plans()[clip_id] = LeadInPlan(
            song_item_id=song.queue_item_id,
            song_seconds=seconds,
            lead_in=LeadIn(seconds=overlap),
        )
        self._note_from_song(queue_item, "crossfade", overlap)

    def _talks_over(self, queue_item: QueueItem) -> bool:
        """Return whether a break starts over the outro of the song before it."""
        plan = self._current_lead_in(queue_item)
        return plan is not None and plan.talks_over

    def _talk_over_seconds(self, queue_item: QueueItem) -> float:
        """Return how long the song before plays on under the voice of a break, 0 for not."""
        plan = self._current_lead_in(queue_item)
        if plan is None or not plan.talks_over or plan.lead_in is None:
            return 0.0
        return plan.lead_in.seconds

    def _forget_lead_in(self, clip_id: str) -> None:
        """Drop the plan of a clip that is done with."""
        self._plans().pop(clip_id, None)

    def _current_lead_in(self, queue_item: QueueItem) -> LeadInPlan | None:
        """Return the plan made for a break, None when there is none for the song before it."""
        clip_id = queue_item.media_item.item_id if queue_item.media_item else ""
        if (plan := self._plans().get(clip_id)) is None:
            return None
        song = self._item_before(queue_item)
        return plan if song is not None and song.queue_item_id == plan.song_item_id else None

    def _plans(self) -> dict[str, LeadInPlan]:
        """Return the lead-in plans, creating the record on first use."""
        if not hasattr(self, "_lead_in_plans"):
            self._lead_in_plans = {}
        return self._lead_in_plans

    def _item_before(self, queue_item: QueueItem) -> QueueItem | None:
        """Return the queue item that plays before a clip, None when it opens the queue."""
        queues = self.mass.player_queues
        index = queues.index_by_id(queue_item.queue_id, queue_item.queue_item_id)
        return queues.get_item(queue_item.queue_id, index - 1) if index else None

    def _lead_in_reach(
        self, queue_id: str, song_seconds: float
    ) -> tuple[float, BreakReason | None]:
        """Return how far from its end a song can blend into a break, and why when it cannot."""
        if song_seconds <= 0:
            return 0.0, BreakReason("unknown_length", "its length is unknown")
        # the queue holds a song's end back for its crossfade, a break reaches no further
        queue = self.mass.player_queues.get(queue_id)
        mode = self.mass.streams.get_crossfade_mode(queue) if queue else CrossfadeMode.DISABLED
        if mode == CrossfadeMode.DISABLED:
            return 0.0, BreakReason("crossfade_off", "crossfade is off in this queue")
        if not self._mixes_item_boundaries(queue_id):
            return 0.0, PLAYER_DOES_NOT_MIX
        held = (
            SMART_CROSSFADE_DURATION
            if mode == CrossfadeMode.SMART_CROSSFADE
            else get_standard_crossfade_duration(self.mass)
        )
        return min(float(held), song_seconds / 2), None

    def _talk_over_skipped(
        self, queue_item: QueueItem, item_name: str, reason: BreakReason
    ) -> None:
        """Log why an opted-in break does not start over the song before it."""
        self.logger.info("AI Radio talk-over skipped on %s: %s", item_name, reason.text)
        self._note_from_song(queue_item, "cut", reason=reason)


def _talk_over_overlap(outro: float, reach: float, effects: dict[str, Any]) -> float:
    """Return how long a break may talk over the end of a song, as its host is set up to."""
    overlap = min(outro, reach)
    if (longest := coerce_float(effects.get("post_max_seconds"), 0.0)) > 0:
        overlap = min(overlap, longest)
    return overlap


def _duck_depth(effects: dict[str, Any]) -> float:
    """Return the fraction of a song's level a host removes under its voice."""
    return coerce_float(effects.get("post_duck_percent"), DEFAULT_POST_DUCK_PERCENT) / 100


def _song_seconds(queue_item: QueueItem) -> float:
    """Return how long a song runs, from its stream when it has one, 0 when unknown."""
    streamdetails = queue_item.streamdetails
    if streamdetails is not None and streamdetails.duration:
        return float(streamdetails.duration)
    return float(queue_item.duration or 0)
