"""The jingles and the music bed around an AI Radio break."""
# mypy: disable-error-code="attr-defined"

from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from music_assistant_models.errors import InvalidDataError
from music_assistant_models.media_items import Track

from music_assistant.helpers.tags import async_parse_tags

from .constants import (
    ATTR_HOST_ID,
    ATTR_JINGLE,
    ATTR_JINGLE_AFTER,
    ATTR_JINGLE_AFTER_MODE,
    ATTR_JINGLE_BEFORE_MODE,
    ATTR_SLOT_WHEN,
    DEFAULT_EFFECT_LOUDNESS,
    DEFAULT_JINGLE_AFTER_GAP_MINUTES,
    DEFAULT_JINGLE_SLOT_MODE,
    DEFAULT_MUSIC_BED_LEVEL,
    EFFECT_MEASURE_SECONDS,
    LOUDNESS_MEASURE_TIMEOUT,
    WEATHER_PLACEHOLDER_TOKENS,
)
from .effects import (
    ClipEffects,
    EffectSound,
    JingleChoice,
    after_jingle_candidates,
    jingle_candidates,
    jingle_choice_prompt,
    jingle_occasion,
    pick_jingle,
    resolve_source,
    strip_jingle_words,
    take_jingle_choices,
    wants_after_jingle,
)
from .helpers import coerce_float, coerce_int

if TYPE_CHECKING:
    import datetime

    from music_assistant_models.queue_item import QueueItem

    from music_assistant.mass import MusicAssistant

    from .break_log import BreakReason


@dataclass(slots=True)
class JinglePlan:
    """The jingles a break may open and close with, decided around its script."""

    before: list[dict[str, Any]]
    after: list[dict[str, Any]]
    # the break's section asks for a closing jingle every time
    after_always: bool
    # whether the break closes with a jingle when the LLM leaves it open
    rule_wants_after: bool
    # the block asking the LLM to pick, "" when it is not asked
    prompt: str
    # the genres of the track after the break, lowercase
    genres: set[str]


class AIRadioClipEffectsMixin:
    """Picks, levels and settles the sounds a host dresses its breaks with."""

    if TYPE_CHECKING:
        mass: MusicAssistant
        logger: logging.Logger
        _hosts: dict[str, dict[str, Any]]

        def _configured_now(self) -> datetime.datetime: ...

        def _wanted_loudness(self, queue_id: str) -> float | None: ...

        def _talks_over(self, queue_item: QueueItem) -> bool: ...

        def _post_fits(self, queue_item: QueueItem, vocal_onset: float | None) -> bool: ...

        async def _resolve_vocal_onset(
            self, queue_item: QueueItem
        ) -> tuple[float | None, BreakReason]: ...

        async def _measure_loudness(
            self,
            path: str,
            verify_ssl: bool = True,
            prefilter: str = "",
            max_seconds: int | None = None,
        ) -> float | None: ...

    # path or URL of a sound -> its length in seconds and its loudness
    _effect_assets: dict[str, tuple[float, float]]
    _last_jingles: dict[str, str]
    _last_after_jingles: dict[str, float]

    async def _clip_effects(
        self, queue_item: QueueItem, voice_loudness: float | None
    ) -> ClipEffects | None:
        """Return the sounds the host dresses this break with, or None when it airs bare."""
        attributes = queue_item.extra_attributes
        host = self._hosts.get(str(attributes.get(ATTR_HOST_ID) or "")) or {}
        if not has_effects(host):
            return None
        # the jingles were picked together with the script, so a replay airs the same ones
        return await self._measured_effects(
            host["effects"],
            str(attributes.get(ATTR_JINGLE) or ""),
            str(attributes.get(ATTR_JINGLE_AFTER) or ""),
            queue_item.queue_id,
            voice_loudness,
        )

    async def _measured_effects(
        self,
        effects: dict[str, Any],
        jingle: str,
        jingle_after: str,
        queue_id: str,
        voice_loudness: float | None,
    ) -> ClipEffects | None:
        """
        Return the given jingles and a host's bed, levelled against the voice.

        :param effects: The normalized effects of the host.
        :param jingle: The source of the opening jingle, empty for none.
        :param jingle_after: The source of the closing jingle, empty for none.
        :param queue_id: The queue the break plays in.
        :param voice_loudness: The level of the voice in LUFS, None when unknown.
        """
        jingle_path = resolve_source(jingle)
        after_path = resolve_source(jingle_after)
        bed_path = resolve_source(str(effects.get("music_bed") or ""))
        if not jingle_path and not after_path and not bed_path:
            return None
        # the sounds sit relative to the voice, so they follow whatever level it airs at
        reference = self._wanted_loudness(queue_id)
        if reference is None:
            reference = voice_loudness if voice_loudness is not None else DEFAULT_EFFECT_LOUDNESS
        bed_level = coerce_float(effects.get("music_bed_level"), DEFAULT_MUSIC_BED_LEVEL)
        opener = await self._effect_sound(jingle_path, reference) if jingle_path else None
        bed = await self._effect_sound(bed_path, reference + bed_level) if bed_path else None
        closer = await self._effect_sound(after_path, reference) if after_path else None
        if opener is None and bed is None and closer is None:
            return None
        return ClipEffects(jingle=opener, bed=bed, after=closer)

    async def _plan_jingles(
        self, queue_item: QueueItem, host_id: str, news: bool, prompt: str
    ) -> JinglePlan:
        """Return the jingles a break may open and close with, and what to ask the LLM."""
        host = self._hosts.get(host_id) or {}
        effects: dict[str, Any] = host.get("effects") or {}
        occasion = self._jingle_occasion_of(queue_item, news, prompt)
        before = self._jingle_candidates(queue_item, host_id, effects, occasion)
        after, after_always = self._after_jingle_candidates(queue_item, host_id, effects, occasion)
        # the song's timing only matters to a closing jingle a post may still take over from
        open_to_post = bool(after) and (
            not after_always or _jingle_mode(queue_item, ATTR_JINGLE_AFTER_MODE) == "no_post"
        )
        vocal_onset = await self._next_vocal_onset(queue_item) if open_to_post else None
        # a break that can carry over the song's intro does that rather than close with a
        # jingle, which would keep it off the intro
        if open_to_post and self._post_fits(queue_item, vocal_onset):
            after, after_always = [], False
        # everything is decided in the call that writes the script, so it costs no extra
        # request, only the few lines listing the jingles
        ask_llm = bool(before or after) and effects.get("jingle_selection") == "ai"
        return JinglePlan(
            before=before,
            after=after,
            after_always=after_always,
            rule_wants_after=wants_after_jingle(occasion, vocal_onset),
            prompt=(
                jingle_choice_prompt(before, after, after_always, vocal_onset) if ask_llm else ""
            ),
            genres=await self._next_track_genres(queue_item) if before or after else set(),
        )

    def _settle_jingles(
        self, queue_item: QueueItem, host_id: str, plan: JinglePlan, text: str
    ) -> str:
        """Record the jingles around a break, returning its script without the choice lines."""
        choice = JingleChoice()
        if plan.prompt:
            choice, text = take_jingle_choices(text, plan.before, plan.after)
        jingle = choice.before
        if plan.before and jingle is None:
            jingle = pick_jingle(plan.before, plan.genres)
        closer = _closing_jingle(
            choice, plan.after, plan.after_always, plan.rule_wants_after, jingle, plan.genres
        )
        attributes = queue_item.extra_attributes
        attributes[ATTR_JINGLE] = jingle["source"] if jingle else ""
        attributes[ATTR_JINGLE_AFTER] = closer["source"] if closer else ""
        if jingle:
            self._last_jingles_by_host()[host_id] = jingle["source"]
        if closer:
            self._last_after_jingles_by_host()[host_id] = time.monotonic()
        # the listeners know every jingle of the station, and the LLM saw the words of all it
        # was offered, so no jingle's words are read out, played now or not
        library = (self._hosts.get(host_id) or {}).get("effects", {}).get("jingles") or []
        return strip_jingle_words(text, library)

    @staticmethod
    def _jingle_occasion_of(queue_item: QueueItem, news: bool, prompt: str) -> str:
        """Return what a break is as far as its jingles go, see jingle_occasion."""
        weather = any(token in prompt for token in WEATHER_PLACEHOLDER_TOKENS)
        slot_when = str(queue_item.extra_attributes.get(ATTR_SLOT_WHEN) or "")
        return jingle_occasion(news, weather, slot_when)

    def _jingle_candidates(
        self,
        queue_item: QueueItem,
        host_id: str,
        effects: dict[str, Any],
        occasion: str,
    ) -> list[dict[str, Any]]:
        """Return the jingles this break may open with, empty when it opens without one."""
        if not effects.get("jingles"):
            return []
        mode = _jingle_mode(queue_item, ATTR_JINGLE_BEFORE_MODE)
        # a break that starts over the song before it has that song's outro for an opener,
        # unless its section asks for a jingle every time
        if mode == "never" or (mode != "always" and self._talks_over(queue_item)):
            return []
        always = mode in ("always", "no_post")
        # news, weather and a show's ends always get theirs, a plain transition only now and
        # then, unless its section asks for one every time
        chance = coerce_int(effects.get("jingle_chance"), 0)
        if not always and occasion == "transition" and not _lucky(chance):
            return []
        last = self._last_jingles_by_host().get(host_id, "")
        return jingle_candidates(effects, occasion, self._configured_now().hour, last, always)

    def _after_jingle_candidates(
        self,
        queue_item: QueueItem,
        host_id: str,
        effects: dict[str, Any],
        occasion: str,
    ) -> tuple[list[dict[str, Any]], bool]:
        """
        Return the jingles this break may close with, and whether it closes with one for sure.

        Left to itself a break closes with a jingle only now and then: never twice within the
        host's gap, and never when no song follows to lead into.
        """
        if not effects.get("jingles"):
            return [], False
        mode = _jingle_mode(queue_item, ATTR_JINGLE_AFTER_MODE)
        if mode == "never":
            return [], False
        # "no_post" closes with one for sure unless a post takes its place, see _plan_jingles
        always = mode in ("always", "no_post")
        if not always:
            next_item = self.mass.player_queues.get_next_item(
                queue_item.queue_id, queue_item.queue_item_id
            )
            if next_item is None:
                return [], False
            gap_minutes = coerce_int(
                effects.get("jingle_after_gap_minutes"), DEFAULT_JINGLE_AFTER_GAP_MINUTES
            )
            last = self._last_after_jingles_by_host().get(host_id)
            if last is not None and time.monotonic() - last < gap_minutes * 60:
                return [], False
        hour = self._configured_now().hour
        return after_jingle_candidates(effects, occasion, hour, always), always

    async def _next_vocal_onset(self, queue_item: QueueItem) -> float | None:
        """
        Return the second the song after a clip starts singing, None when unknown.

        Lets a jingle bridge into a song that sings right away. The timing comes from the
        song's synced lyrics, the same that place a post.

        :param queue_item: The clip whose next song to look at.
        """
        next_item = self.mass.player_queues.get_next_item(
            queue_item.queue_id, queue_item.queue_item_id
        )
        if next_item is None or not isinstance(next_item.media_item, Track):
            return None
        onset, _reason = await self._resolve_vocal_onset(next_item)
        return onset

    async def _next_track_genres(self, queue_item: QueueItem) -> set[str]:
        """Return the lowercase genres of the track after a clip, empty when unknown."""
        next_item = self.mass.player_queues.get_next_item(
            queue_item.queue_id, queue_item.queue_item_id
        )
        media_item = next_item.media_item if next_item is not None else None
        genres = media_item.metadata.genres if media_item is not None else None
        if not genres and isinstance(media_item, Track):
            # the queue holds its tracks without metadata until they are about to play
            library_track = await self.mass.music.tracks.get_library_item_by_prov_id(
                media_item.item_id, media_item.provider
            )
            genres = library_track.metadata.genres if library_track is not None else None
        return {genre.lower() for genre in genres or ()}

    def _last_jingles_by_host(self) -> dict[str, str]:
        """Return the jingle each host played last, creating the record on first use."""
        if not hasattr(self, "_last_jingles"):
            self._last_jingles = {}
        return self._last_jingles

    def _last_after_jingles_by_host(self) -> dict[str, float]:
        """Return when each host last closed a break with a jingle, in monotonic seconds."""
        if not hasattr(self, "_last_after_jingles"):
            self._last_after_jingles = {}
        return self._last_after_jingles

    async def _effect_sound(self, path: str, target: float) -> EffectSound | None:
        """
        Return a jingle or bed levelled to the given loudness, or None when it cannot be used.

        A sound that is missing or unreadable is left out, the break still airs without it.

        :param path: The file path or URL of the sound.
        :param target: The loudness in LUFS the sound should play at.
        """
        if not hasattr(self, "_effect_assets"):
            self._effect_assets = {}
        if (cached := self._effect_assets.get(path)) is None:
            try:
                async with asyncio.timeout(LOUDNESS_MEASURE_TIMEOUT):
                    tags = await async_parse_tags(path, require_duration=True)
            except (InvalidDataError, OSError, TimeoutError) as err:
                self.logger.warning(
                    "AI Radio sound %s cannot be played, leaving it out: %s", path, err
                )
                return None
            loudness = await self._measure_loudness(
                path, prefilter="", max_seconds=EFFECT_MEASURE_SECONDS
            )
            if not tags.duration or loudness is None:
                self.logger.warning("AI Radio sound %s could not be measured, leaving it out", path)
                return None
            cached = (float(tags.duration), loudness)
            self._effect_assets[path] = cached
        seconds, loudness = cached
        return EffectSound(path=path, seconds=seconds, gain_db=target - loudness)


def _lucky(chance: int) -> bool:
    """Return whether something with the given chance in percent happens this time."""
    return random.random() * 100 < chance  # noqa: S311


def has_effects(host: dict[str, Any]) -> bool:
    """Return whether a host dresses its breaks with any sound."""
    effects = host.get("effects") or {}
    return bool(effects.get("jingles") or effects.get("music_bed"))


def _jingle_mode(queue_item: QueueItem, key: str) -> str:
    """Return what a clip's section says about one of its jingles, see JINGLE_SLOT_MODES."""
    return str(queue_item.extra_attributes.get(key) or DEFAULT_JINGLE_SLOT_MODE)


def _closing_jingle(
    choice: JingleChoice,
    after: list[dict[str, Any]],
    always: bool,
    rule_wants_one: bool,
    opener: dict[str, Any] | None,
    genres: set[str],
) -> dict[str, Any] | None:
    """
    Return the jingle that closes a break, None when it goes straight into the song.

    :param choice: What the LLM answered, if it was asked.
    :param after: The jingles offered to close the break.
    :param always: The break's section asks for a closing jingle every time.
    :param rule_wants_one: Whether the break closes with one when the LLM did not decide.
    :param opener: The jingle opening the same break.
    :param genres: The genres of the next song, lowercase.
    """
    if not after:
        return None
    closer = choice.after
    if closer is None and (always or (not choice.after_answered and rule_wants_one)):
        # the same jingle at both ends sounds like a mistake, so another one closes if it can
        others = [jingle for jingle in after if opener is None or jingle is not opener]
        closer = pick_jingle(others or after, genres)
    if closer is not None and closer is opener and not always:
        return None
    return closer
