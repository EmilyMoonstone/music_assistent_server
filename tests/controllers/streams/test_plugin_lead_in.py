"""Tests for how a plugin shapes the transitions around its own sound effects."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
from music_assistant_models.enums import ContentType, CrossfadeMode, MediaType
from music_assistant_models.errors import QueueEmpty
from music_assistant_models.media_items import AudioFormat

from music_assistant.controllers.streams.audio import StreamsAudio
from music_assistant.controllers.streams.smart_fades.fades import StandardCrossFade, VoiceOverFade
from music_assistant.controllers.streams.smart_fades.filters import MIX_CEILING_DB
from music_assistant.controllers.streams.smart_fades.helpers import LEAD_IN_DUCK_SECONDS
from music_assistant.controllers.streams.smart_fades.mixer import SmartFadesMixer
from music_assistant.models.plugin import LeadIn, PluginProvider
from tests.controllers.streams.transition_rig import (
    CLIP_SECONDS,
    SAMPLE_SIZE,
    STANDARD_CROSSFADE_DURATION,
    TEST_PCM_FORMAT,
    TRACK_SECONDS,
    drain_flow_stream,
    install_item_streams,
    open_item_stream,
    track_without_overlap,
    voice_over_clip,
    voice_over_flow_audio,
    voice_over_item_audio,
)

if TYPE_CHECKING:
    from music_assistant_models.streamdetails import StreamDetails

PCM = AudioFormat(content_type=ContentType.PCM_F32LE, sample_rate=44100, bit_depth=32, channels=2)
LEAD_IN = LeadIn(seconds=3, fade_in=False, duck_depth=0.6)


class ShapingPlugin(PluginProvider):
    """Plugin stand-in with a fixed answer, or error, for both transition hooks."""

    def __init__(
        self, lead_in: LeadIn | Exception | None = None, duck: float | Exception | None = None
    ) -> None:
        """Initialize with the answers to give."""
        self.lead_in = lead_in
        self.duck = duck

    def get_lead_in(self, streamdetails: StreamDetails) -> LeadIn | None:
        """Give the fixed lead-in."""
        if isinstance(self.lead_in, Exception):
            raise self.lead_in
        return self.lead_in

    def get_tail_duck_depth(self, streamdetails: StreamDetails) -> float | None:
        """Give the fixed duck depth."""
        if isinstance(self.duck, Exception):
            raise self.duck
        return self.duck


def _audio(provider: object) -> StreamsAudio:
    """Build the audio controller with one provider behind every provider id."""
    mass = MagicMock()
    mass.get_provider.return_value = provider
    return StreamsAudio(cast("Any", mass))


def _song_and_clip() -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build a song and the plugin's sound effect that follows it."""
    song = track_without_overlap("item-1", "Song")
    song.streamdetails.duration = TRACK_SECONDS
    clip = voice_over_clip()
    clip.queue_item_id = "item-2"
    clip.streamdetails.tail_overlap = None
    return song, clip


@pytest.mark.parametrize(
    ("media_type", "answer", "is_plugin", "expected"),
    [
        (MediaType.SOUND_EFFECT, LEAD_IN, True, LEAD_IN),
        (MediaType.SOUND_EFFECT, None, True, None),
        (MediaType.SOUND_EFFECT, LeadIn(seconds=0), True, None),
        (MediaType.SOUND_EFFECT, RuntimeError("broken"), True, None),
        (MediaType.SOUND_EFFECT, LEAD_IN, False, None),
        (MediaType.TRACK, LEAD_IN, True, None),
        (MediaType.RADIO, LEAD_IN, True, None),
    ],
)
def test_only_a_plugins_own_sound_effect_gets_a_lead_in(
    media_type: MediaType,
    answer: LeadIn | Exception | None,
    is_plugin: bool,
    expected: LeadIn | None,
) -> None:
    """Everything else keeps its cut, also when the plugin declines or fails."""
    _song, clip = _song_and_clip()
    clip.media_type = media_type
    provider: object = ShapingPlugin(answer) if is_plugin else MagicMock()

    assert _audio(provider).plugin_lead_in(cast("Any", clip)) == expected


def test_an_unresolved_sound_effect_gets_no_lead_in() -> None:
    """Without stream details there is nothing to ask the plugin about."""
    _song, clip = _song_and_clip()
    clip.streamdetails = None

    assert _audio(ShapingPlugin(LEAD_IN)).plugin_lead_in(cast("Any", clip)) is None


@pytest.mark.parametrize(
    ("duck", "expected"), [(0.4, 0.4), (3, 1.0), (None, None), (RuntimeError("broken"), None)]
)
def test_a_plugin_sets_how_far_its_tail_ducks_the_next_track(
    duck: float | Exception | None, expected: float | None
) -> None:
    """The depth is kept within 0 and 1, and a failing plugin gets the default."""
    clip = voice_over_clip()

    assert _audio(ShapingPlugin(duck=duck)).plugin_tail_duck_depth(clip.streamdetails) == expected


async def test_the_sound_effect_starts_over_the_end_of_the_song(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In the flow stream the song's end is held for the lead-in, not for the queue's fade."""
    song, clip = _song_and_clip()
    audio, queue, mass = voice_over_flow_audio(
        monkeypatch,
        next_item=clip,
        load_next=[clip, QueueEmpty],
        crossfade_mode=CrossfadeMode.SMART_CROSSFADE,
    )
    mass.get_provider.return_value = ShapingPlugin(LEAD_IN)
    install_item_streams(monkeypatch, audio)

    await drain_flow_stream(
        audio.get_queue_flow_stream(
            cast("Any", queue), cast("Any", song), TEST_PCM_FORMAT, session_id="session-1"
        )
    )

    build = cast("Any", audio.smart_fades_mixer.build)
    build.assert_awaited_once()
    kwargs = build.await_args.kwargs
    assert kwargs["mode"] == CrossfadeMode.STANDARD_CROSSFADE
    assert kwargs["fade_in_bytes_len"] == LEAD_IN.seconds * SAMPLE_SIZE
    assert kwargs["lead_in"] == LEAD_IN


@pytest.mark.parametrize(
    ("lead_in", "crossfade_mode"),
    [(None, CrossfadeMode.STANDARD_CROSSFADE), (LEAD_IN, CrossfadeMode.DISABLED)],
)
async def test_the_song_plays_out_without_a_lead_in_or_a_crossfade(
    monkeypatch: pytest.MonkeyPatch, lead_in: LeadIn | None, crossfade_mode: CrossfadeMode
) -> None:
    """A plugin that wants a cut gets one, and so does a queue that does not crossfade."""
    song, clip = _song_and_clip()
    audio, queue, mass = voice_over_flow_audio(
        monkeypatch, next_item=clip, load_next=[clip, QueueEmpty], crossfade_mode=crossfade_mode
    )
    mass.get_provider.return_value = ShapingPlugin(lead_in)
    install_item_streams(monkeypatch, audio)

    output = await drain_flow_stream(
        audio.get_queue_flow_stream(
            cast("Any", queue), cast("Any", song), TEST_PCM_FORMAT, session_id="session-1"
        )
    )

    cast("Any", audio.smart_fades_mixer.build).assert_not_awaited()
    assert len(output) == (TRACK_SECONDS + CLIP_SECONDS) * SAMPLE_SIZE


async def test_the_songs_own_stream_mixes_the_lead_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a player that plays item streams the song's stream carries the lead-in."""
    song, clip = _song_and_clip()
    audio, mass = voice_over_item_audio(monkeypatch, next_item=clip, load_next=[clip])
    mass.get_provider.return_value = ShapingPlugin(LEAD_IN)
    install_item_streams(monkeypatch, audio)

    await drain_flow_stream(open_item_stream(audio, song, CrossfadeMode.STANDARD_CROSSFADE))

    build = cast("Any", audio.smart_fades_mixer.build)
    build.assert_awaited_once()
    assert build.await_args.kwargs["lead_in"] == LEAD_IN
    assert len(build.await_args.kwargs["fade_out_data"]) == (
        STANDARD_CROSSFADE_DURATION * SAMPLE_SIZE
    )


def test_a_sound_effect_never_fades_out_into_the_next_song() -> None:
    """Only the transition into the plugin's item is opened up, not the one out of it."""
    song, clip = _song_and_clip()

    assert not _audio(ShapingPlugin(LEAD_IN)).crossfade_allowed(
        cast("Any", clip),
        CrossfadeMode.STANDARD_CROSSFADE,
        flow_mode=True,
        next_queue_item=cast("Any", song),
    )


def _square(level: float, seconds: float) -> bytes:
    """Return a stereo square wave, whose RMS equals its level."""
    frames = int(PCM.sample_rate * seconds)
    mono = np.where(np.arange(frames) % 100 < 50, level, -level).astype(np.float32)
    return np.repeat(mono, 2).tobytes()


async def _render(
    fade: StandardCrossFade | VoiceOverFade, outgoing: bytes, incoming: bytes
) -> np.ndarray:
    """Apply a built fade and return the rendered samples."""
    chunks = [chunk async for chunk in fade.apply(outgoing, incoming, PCM)]
    return np.frombuffer(b"".join(chunks), dtype=np.float32)


def _rms(mix: np.ndarray, start: float, end: float) -> float:
    """Return the RMS between two points in seconds."""
    window = mix[int(start * PCM.sample_rate) * 2 : int(end * PCM.sample_rate) * 2]
    return float(np.sqrt(np.mean(window.astype(np.float64) ** 2)))


async def _build_lead_in(outgoing: bytes, incoming: bytes, lead_in: LeadIn) -> StandardCrossFade:
    """Let the mixer build the fade for a lead-in."""
    fade = await SmartFadesMixer(cast("Any", SimpleNamespace(logger=logging.getLogger()))).build(
        fade_in_streamdetails=MagicMock(),
        fade_out_streamdetails=MagicMock(),
        pcm_format=PCM,
        standard_crossfade_duration=STANDARD_CROSSFADE_DURATION,
        mode=CrossfadeMode.STANDARD_CROSSFADE,
        fade_out_data=outgoing,
        fade_in_bytes_len=len(incoming),
        lead_in=lead_in,
    )
    assert isinstance(fade, StandardCrossFade)
    return fade


async def test_a_talk_over_holds_the_song_down_until_it_ends() -> None:
    """The song dips to the ducked level, stays there and is gone by the end of the overlap."""
    outgoing, incoming = _square(0.2, 8), _square(0.0, 4)
    lead_in = LeadIn(seconds=4, fade_in=False, duck_depth=0.6)

    mix = await _render(await _build_lead_in(outgoing, incoming, lead_in), outgoing, incoming)

    assert len(mix) == len(outgoing) // 4
    assert _rms(mix, 0, 4) == pytest.approx(0.2, abs=0.005)
    assert _rms(mix, 4 + LEAD_IN_DUCK_SECONDS + 0.1, 8 - LEAD_IN_DUCK_SECONDS - 0.1) == (
        pytest.approx(0.08, abs=0.005)
    )
    assert _rms(mix, 7.95, 8) < 0.01


async def test_the_voice_starts_at_full_level_and_never_clips() -> None:
    """Without a fade-in the item is at its own level from the start, and the sum is limited."""
    loud, voice = _square(1.0, 6), _square(1.0, 3)
    lead_in = LeadIn(seconds=3, fade_in=False, duck_depth=0.2)

    # an audible outgoing part, or its end would count as silence to cut off
    quiet = _square(0.02, 6)
    mix = await _render(await _build_lead_in(quiet, voice, lead_in), quiet, voice)
    assert _rms(mix, 3.0, 3.2) > 0.9

    mix = await _render(await _build_lead_in(loud, voice, lead_in), loud, voice)
    # the song alone before the overlap and the voice alone after it are their own audio
    overlap = mix[int(3.1 * PCM.sample_rate) * 2 : int(5.7 * PCM.sample_rate) * 2]
    peak = 20 * np.log10(float(np.max(np.abs(overlap))))
    assert peak <= MIX_CEILING_DB + 0.05


async def test_silence_at_the_end_of_the_song_shortens_the_lead_in() -> None:
    """A lead-in counts from the end of the track, so the item never reaches further back."""
    outgoing, incoming = _square(0.2, 6) + _square(0.0, 2), _square(0.2, 5)

    fade = await _build_lead_in(outgoing, incoming, LeadIn(seconds=5, fade_in=False))

    # it starts at 3 seconds of the 8, whether or not the last 2 are cut off
    assert fade.timing_info.pre_crossfade_duration == pytest.approx(3, abs=0.1)
    assert fade.timing_info.crossfade_duration == pytest.approx(3, abs=0.1)


async def test_a_tail_ducks_the_next_track_by_the_plugins_depth() -> None:
    """A voice over uses the depth it is given instead of the default."""
    outgoing, incoming = _square(0.0, 3), _square(0.2, 3)
    fade = VoiceOverFade(logging.getLogger(), duck_depth=0.25)
    fade.build(len(outgoing), len(incoming), PCM)

    mix = await _render(fade, outgoing, incoming)

    assert _rms(mix, fade.timing_info.pre_crossfade_duration + 0.2, 2.8) == pytest.approx(
        0.15, abs=0.005
    )
