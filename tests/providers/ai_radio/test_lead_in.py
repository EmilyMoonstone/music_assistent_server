"""Tests for how an AI Radio break blends with the song before it."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from music_assistant_models.enums import ContentType, CrossfadeMode, MediaType
from music_assistant_models.media_items import AudioFormat, ProviderMapping, SoundEffect, Track
from music_assistant_models.queue_item import QueueItem
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.helpers.dsp import ComplexFilter
from music_assistant.models.plugin import LeadIn
from music_assistant.providers.ai_radio.break_log import AIRadioBreakLogMixin, BreakReason
from music_assistant.providers.ai_radio.constants import (
    ATTR_ALLOW_TALK_OVER,
    ATTR_HOST_ID,
    JINGLE_VOICE_OVERLAP_SECONDS,
    POST_TAIL_GAP,
)
from music_assistant.providers.ai_radio.effects import (
    ClipEffects,
    EffectSound,
    bed_after_song,
    effect_filters,
    normalize_effects,
)
from music_assistant.providers.ai_radio.lead_in import AIRadioLeadInMixin

if TYPE_CHECKING:
    from collections.abc import Callable

_QUEUE_ID = "player_a"
_CLIP_ID = "sess_1"
_SONG_SECONDS = 200
_VOCAL_END = 180.0
_TALK_OVER = _SONG_SECONDS - _VOCAL_END - POST_TAIL_GAP


class LeadInPlanner(AIRadioLeadInMixin, AIRadioBreakLogMixin):
    """Minimal harness around one queue, with the lyrics and the crossfade settings stubbed."""

    def __init__(self, order: list[QueueItem], effects: dict[str, Any]) -> None:
        """Initialize the harness around one queue played in the given order."""
        self.logger = logging.getLogger("tests.ai_radio.lead_in")
        self.order = order
        self.effects = effects
        self.vocal_end: float | None = _VOCAL_END
        self.lookups = 0
        self.mixes = True
        self.crossfade_mode = CrossfadeMode.STANDARD_CROSSFADE
        self.crossfade_seconds = 30
        cast("Any", self).mass = SimpleNamespace(
            player_queues=SimpleNamespace(
                index_by_id=self._index_by_id,
                get_item=self._get_item,
                get=lambda queue_id: SimpleNamespace(queue_id=queue_id),
            ),
            streams=SimpleNamespace(get_crossfade_mode=lambda _queue: self.crossfade_mode),
            config=SimpleNamespace(get_raw_core_config_value=lambda *_args: self.crossfade_seconds),
        )

    def _index_by_id(self, queue_id: str, queue_item_id: str) -> int | None:
        assert queue_id == _QUEUE_ID
        ids = [item.queue_item_id for item in self.order]
        return ids.index(queue_item_id) if queue_item_id in ids else None

    def _get_item(self, queue_id: str, index: int) -> QueueItem | None:
        assert queue_id == _QUEUE_ID
        return self.order[index] if 0 <= index < len(self.order) else None

    def _find_clip_item(self, clip_id: str) -> QueueItem | None:
        return next(
            (i for i in self.order if i.media_item and i.media_item.item_id == clip_id), None
        )

    def _host_effects(self, queue_item: QueueItem) -> dict[str, Any]:
        return self.effects

    def _mixes_item_boundaries(self, queue_id: str) -> bool:
        return self.mixes

    async def _lyric_time(
        self, media_item: Track, read: Callable[[str | None], float | None]
    ) -> tuple[float | None, BreakReason]:
        self.lookups += 1
        return self.vocal_end, BreakReason("no_lyrics", "no lyrics found")


def _break_item(*, allow: bool = True) -> QueueItem:
    media_item = SoundEffect(
        item_id=_CLIP_ID,
        provider="ai_radio--test",
        name="Back announce",
        provider_mappings={
            ProviderMapping(
                item_id=_CLIP_ID, provider_domain="ai_radio", provider_instance="ai_radio--test"
            )
        },
    )
    return QueueItem(
        queue_id=_QUEUE_ID,
        queue_item_id="qi_break",
        name="Back announce",
        duration=None,
        media_item=media_item,
        extra_attributes={ATTR_ALLOW_TALK_OVER: allow, ATTR_HOST_ID: "mika"},
    )


def _track_item(name: str) -> QueueItem:
    media_item = Track(
        item_id=name,
        provider="library",
        name=name,
        provider_mappings={
            ProviderMapping(item_id=name, provider_domain="filesystem", provider_instance="fs")
        },
    )
    return QueueItem(
        queue_id=_QUEUE_ID,
        queue_item_id=f"qi_{name}",
        name=name,
        duration=_SONG_SECONDS,
        media_item=media_item,
    )


def _break_streamdetails() -> StreamDetails:
    return StreamDetails(
        provider="ai_radio--test",
        item_id=_CLIP_ID,
        audio_format=AudioFormat(content_type=ContentType.MP3),
        media_type=MediaType.SOUND_EFFECT,
    )


def _planner(*, allow: bool = True, **effects: Any) -> tuple[LeadInPlanner, QueueItem]:
    song, clip = _track_item("song"), _break_item(allow=allow)
    return LeadInPlanner([song, clip, _track_item("next")], normalize_effects(effects)), clip


async def test_a_break_starts_over_the_outro_once_the_singing_is_over() -> None:
    """The record plays on under the break, held down, from just after its last sung line."""
    planner, clip = _planner(post_duck_percent=50)

    await planner._plan_lead_in(clip, _CLIP_ID)

    assert planner._talks_over(clip)
    assert planner._talk_over_seconds(clip) == pytest.approx(_TALK_OVER)
    assert planner.get_lead_in(_break_streamdetails()) == LeadIn(
        seconds=_TALK_OVER, fade_in=False, duck_depth=0.5
    )


async def test_the_next_song_is_turned_down_as_the_host_is_set_up_to() -> None:
    """The duck of the host applies to a break carrying over the next song's intro too."""
    planner, _clip = _planner(post_duck_percent=35)

    assert planner.get_tail_duck_depth(_break_streamdetails()) == pytest.approx(0.35)


@pytest.mark.parametrize(
    ("effects", "crossfade_mode", "crossfade_seconds", "expected"),
    [
        pytest.param(
            {"post_max_seconds": 6}, CrossfadeMode.STANDARD_CROSSFADE, 30, 6.0, id="host's longest"
        ),
        pytest.param({}, CrossfadeMode.STANDARD_CROSSFADE, 8, 8.0, id="crossfade length"),
        pytest.param(
            {"post_gap_seconds": 3}, CrossfadeMode.STANDARD_CROSSFADE, 30, 17.0, id="host's gap"
        ),
        pytest.param({}, CrossfadeMode.SMART_CROSSFADE, 8, _TALK_OVER, id="smart fades reach on"),
    ],
)
async def test_what_limits_a_talk_over(
    effects: dict[str, Any], crossfade_mode: CrossfadeMode, crossfade_seconds: int, expected: float
) -> None:
    """The host's settings and what the queue holds back of a song limit the talk-over."""
    planner, clip = _planner(**effects)
    planner.crossfade_mode = crossfade_mode
    planner.crossfade_seconds = crossfade_seconds

    await planner._plan_lead_in(clip, _CLIP_ID)

    assert planner._talk_over_seconds(clip) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param({"crossfade_mode": CrossfadeMode.DISABLED}, "crossfade", id="no crossfade"),
        pytest.param({"mixes": False}, "does not mix tracks", id="player does not mix"),
        pytest.param({"vocal_end": None}, "no lyrics found", id="no lyrics"),
        pytest.param({"vocal_end": 198.5}, "too little outro", id="sings to the end"),
    ],
)
async def test_a_talk_over_that_cannot_be_done_is_skipped_and_logged_once(
    change: dict[str, Any], reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The break then starts after the song, and the log says why, however often it is asked."""
    planner, clip = _planner()
    for key, value in change.items():
        setattr(planner, key, value)

    with caplog.at_level(logging.INFO):
        await planner._plan_lead_in(clip, _CLIP_ID)
        await planner._plan_lead_in(clip, _CLIP_ID)

    assert not planner._talks_over(clip)
    assert planner.get_lead_in(_break_streamdetails()) is None
    assert caplog.text.count("talk-over skipped") == 1
    assert reason in caplog.text


async def test_a_song_of_unknown_length_is_not_talked_over(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without the length of the song there is no telling where its outro is."""
    planner, clip = _planner()
    planner.order[0].duration = None

    with caplog.at_level(logging.INFO):
        await planner._plan_lead_in(clip, _CLIP_ID)

    assert not planner._talks_over(clip)
    assert "its length is unknown" in caplog.text


@pytest.mark.parametrize("effects", [{}, {"lead_in": "cut"}], ids=["default", "cut"])
async def test_a_break_that_blends_with_nothing_needs_no_lyrics(effects: dict[str, Any]) -> None:
    """Without the section's say-so or a crossfade the lyrics are not even looked up."""
    planner, clip = _planner(allow=False, **effects)

    await planner._plan_lead_in(clip, _CLIP_ID)

    assert planner.get_lead_in(_break_streamdetails()) is None
    assert planner.lookups == 0


async def test_the_plan_is_kept_until_the_length_of_the_song_changes() -> None:
    """A repeat request reuses the plan, the song's real length replaces it."""
    planner, clip = _planner()

    await planner._plan_lead_in(clip, _CLIP_ID)
    await planner._plan_lead_in(clip, _CLIP_ID)
    assert planner.lookups == 1

    planner.order[0].duration = _SONG_SECONDS - 5
    await planner._plan_lead_in(clip, _CLIP_ID)

    assert planner.lookups == 2
    assert planner._talk_over_seconds(clip) == pytest.approx(_TALK_OVER - 5)


async def test_a_moved_song_takes_the_talk_over_away() -> None:
    """A plan made for one song never applies to another that ends up before the break."""
    planner, clip = _planner()
    await planner._plan_lead_in(clip, _CLIP_ID)

    planner.order.insert(1, _track_item("other"))

    assert not planner._talks_over(clip)
    assert planner.get_lead_in(_break_streamdetails()) is None


async def test_a_break_that_opens_the_queue_does_not_talk_over(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no song before it there is nothing to talk over."""
    planner, clip = _planner()
    planner.order.pop(0)

    with caplog.at_level(logging.INFO):
        await planner._plan_lead_in(clip, _CLIP_ID)
        await planner._plan_lead_in(clip, _CLIP_ID)

    assert not planner._talks_over(clip)
    assert caplog.text.count("no song before the break") == 1


@pytest.mark.parametrize("allow", [False, True], ids=["crossfade only", "talk-over fails"])
@pytest.mark.parametrize(
    ("vocal_end", "seconds"),
    [
        pytest.param(None, 5.0, id="unknown singing keeps the crossfade"),
        pytest.param(198.3, 1.3, id="shortened to the outro"),
        pytest.param(199.5, None, id="singing to the end leaves it out"),
    ],
)
async def test_the_hosts_crossfade_never_reaches_into_the_singing(
    allow: bool, vocal_end: float | None, seconds: float | None
) -> None:
    """Without a talk-over the host's crossfade applies, but only over the outro."""
    planner, clip = _planner(allow=allow, lead_in="crossfade", lead_in_seconds=5)
    planner.vocal_end = vocal_end

    await planner._plan_lead_in(clip, _CLIP_ID)

    assert not planner._talks_over(clip)
    lead_in = planner.get_lead_in(_break_streamdetails())
    if seconds is None:
        assert lead_in is None
    else:
        assert lead_in == LeadIn(seconds=pytest.approx(seconds))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("allow", "vocal_end", "expected"),
    [
        pytest.param(
            True, _VOCAL_END, {"kind": "talk_over", "seconds": round(_TALK_OVER, 1)}, id="talk-over"
        ),
        pytest.param(False, None, {"kind": "crossfade", "seconds": 5.0}, id="crossfade"),
        pytest.param(
            False, 199.5, {"kind": "cut", "reason": {"code": "singing_to_end"}}, id="left out"
        ),
    ],
)
async def test_the_log_tells_how_the_break_met_the_song_before_it(
    allow: bool, vocal_end: float | None, expected: dict[str, Any]
) -> None:
    """The transition is logged with its length, or with the reason it was left out."""
    planner, clip = _planner(allow=allow, lead_in="crossfade", lead_in_seconds=5)
    planner.vocal_end = vocal_end

    await planner._plan_lead_in(clip, _CLIP_ID)
    planner._note_break_due(clip, "Good evening.")

    [entry] = await planner.get_break_log()
    assert entry["from_song"] == expected


async def test_the_log_tells_why_a_break_did_not_talk_over() -> None:
    """A reason comes as a code with the second it is about."""
    planner, clip = _planner()
    planner.vocal_end = 198.52

    await planner._plan_lead_in(clip, _CLIP_ID)
    planner._note_break_due(clip, "Good evening.")

    [entry] = await planner.get_break_log()
    assert entry["from_song"] == {
        "kind": "cut",
        "reason": {"code": "little_outro", "seconds": 198.5},
    }


def _sound(path: str, seconds: float) -> EffectSound:
    return EffectSound(path=path, seconds=seconds, gain_db=0.0)


def test_the_bed_comes_in_as_the_song_under_the_voice_ends() -> None:
    """The bed waits for the talk-over, less what the opener already took of it."""
    effects = ClipEffects(jingle=_sound("/j.mp3", 3.0), bed=_sound("/bed.mp3", 60.0))

    dressed = bed_after_song(effects, 10.0, voice_seconds=30)

    assert dressed is not None
    assert dressed.bed_delay == pytest.approx(10.0 - (3.0 - JINGLE_VOICE_OVERLAP_SECONDS))


def test_a_bed_that_would_only_come_in_after_the_voice_is_left_out() -> None:
    """A talk-over longer than the voice leaves no room for the bed at all."""
    effects = ClipEffects(bed=_sound("/bed.mp3", 60.0))

    assert bed_after_song(effects, 12.0, voice_seconds=10) is None


def test_a_held_back_bed_is_delayed_in_the_mix() -> None:
    """The bed is faded in first and then delayed, so it fades in when it starts."""
    effects = ClipEffects(bed=_sound("/bed.mp3", 60.0), bed_delay=7.5)

    bed_mix = effect_filters(effects, voice_seconds=20)[1]

    assert isinstance(bed_mix, ComplexFilter)
    assert bed_mix.inputs[0].filters.endswith("afade=t=in:d=1.0,adelay=7500:all=1")
