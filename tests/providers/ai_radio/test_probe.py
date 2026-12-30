"""Tests for rehearsing an AI Radio segment in the editor."""

from __future__ import annotations

import datetime
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from music_assistant_models.enums import ContentType, MediaType, StreamType
from music_assistant_models.errors import InvalidDataError, MusicAssistantError
from music_assistant_models.media_items import AudioFormat

from music_assistant.constants import ANNOUNCE_ALERT_FILE
from music_assistant.providers.ai_radio.clip_effects import AIRadioClipEffectsMixin
from music_assistant.providers.ai_radio.constants import (
    NO_WEATHER_DATA_INSTRUCTION,
    PROBE_CLIP_PREFIX,
    PROBE_EXAMPLE_SONGS,
)
from music_assistant.providers.ai_radio.effects import EffectSound
from music_assistant.providers.ai_radio.probe import AIRadioProbeMixin

_PLAYER = "player_a"
_QUEUE = "queue_of_player_a"
_JINGLE = "/media/intro.mp3"
_HOST = {
    "id": "mika",
    "instructions": "Du bist Mika.",
    "tts_engine": "tts.mika",
    "effects": {"jingles": [{"source": _JINGLE, "tags": []}]},
}


class ProbeRenderer(AIRadioProbeMixin, AIRadioClipEffectsMixin):
    """Harness with the AI and the voice stubbed out; the voice is the built-in gong."""

    def __init__(self, queue: list[tuple[str, MediaType]] | None = None) -> None:
        """Initialize the harness around a player playing the given queue."""
        self.prompts: list[str] = []
        self.spoken: list[tuple[str, str]] = []
        self.sounds: list[str] = []
        self.served: list[Path] = []
        self.reply = "Guten Abend, hier ist Mika."
        items = [
            SimpleNamespace(queue_item_id=f"qi_{index}", name=name, media_type=media_type)
            for index, (name, media_type) in enumerate(queue or [])
        ]
        by_id = {item.queue_item_id: index for index, item in enumerate(items)}

        def get_active_queue(player_id: str) -> Any:
            assert player_id == _PLAYER
            return SimpleNamespace(queue_id=_QUEUE, current_item=items[0]) if items else None

        def get_next_item(queue_id: str, item_id: str) -> Any:
            assert queue_id == _QUEUE
            index = by_id[item_id] + 1
            return items[index] if index < len(items) else None

        self.announce = AsyncMock()
        cast("Any", self).mass = SimpleNamespace(
            player_queues=SimpleNamespace(
                get_active_queue=get_active_queue,
                get_next_item=get_next_item,
                queue_id_for=lambda _player_id: _QUEUE,
            ),
            players=SimpleNamespace(play_announcement=self.announce),
        )

    def _configured_now(self) -> datetime.datetime:
        return datetime.datetime(2026, 9, 30, 20, 0, tzinfo=datetime.UTC)

    async def _resolve_deferred_placeholders(
        self, prompt: str, seconds_until_airtime: float
    ) -> dict[str, str]:
        assert seconds_until_airtime == 0
        return {"<timestamp>": "Mittwoch, 20:00", "<weather_hourly>": ""}

    def _apply_break_memory(self, prompt: str, host_id: str, news: bool) -> str:
        return prompt

    async def _generate_text(
        self, instructions: str, prompt: str, web_mode: str, language: str | None = None
    ) -> str:
        self.prompts.append(prompt)
        return self.reply

    def _tts_language(self, host_language: str | None = None) -> str | None:
        return host_language or "de-DE"

    async def _get_tts_engine(self, engine_uid: str | None = None) -> Any:
        return SimpleNamespace(uid=engine_uid)

    async def _render_tts_media(
        self,
        text: str,
        engine: Any,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, StreamType, AudioFormat, bool]:
        self.spoken.append((engine.uid, text))
        audio_format = AudioFormat(content_type=ContentType.MP3)
        return ANNOUNCE_ALERT_FILE, StreamType.LOCAL_FILE, audio_format, True

    async def _probe_duration(self, path: str, verify_ssl: bool = True) -> int | None:
        return 1

    async def _measure_loudness(
        self,
        path: str,
        verify_ssl: bool = True,
        prefilter: str = "",
        max_seconds: int | None = None,
    ) -> float | None:
        return -20.0

    def _wanted_loudness(self, queue_id: str) -> float | None:
        assert queue_id == _QUEUE
        return -14.0

    def _loudness_gain(self, queue_id: str, loudness: float | None) -> float | None:
        assert queue_id == _QUEUE
        return 6.0

    async def _effect_sound(self, path: str, target: float) -> EffectSound | None:
        self.sounds.append(path)
        return EffectSound(path=ANNOUNCE_ALERT_FILE, seconds=1.0, gain_db=0.0)

    def _jingle_preview_url(self, path: Path) -> str:
        self.served.append(path)
        return f"http://ma.invalid/{path.name}"


@pytest.fixture(autouse=True)
def _temp_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the rehearsals of these tests out of the system's temp folder."""
    monkeypatch.setattr("music_assistant.providers.ai_radio.probe.tempfile.tempdir", str(tmp_path))


async def test_a_rehearsal_is_played_on_the_player() -> None:
    """The script is spoken by the host's voice, opened by its jingle and announced."""
    renderer = ProbeRenderer()

    result = await renderer.probe_segment(_HOST, {"prompt": "Sag hallo."}, _PLAYER)

    assert renderer.spoken == [("tts.mika", "Guten Abend, hier ist Mika.")]
    assert renderer.sounds == [_JINGLE]
    [path] = renderer.served
    assert path.name.startswith(PROBE_CLIP_PREFIX)
    renderer.announce.assert_awaited_once_with(
        _PLAYER, f"http://ma.invalid/{path.name}", pre_announce=False
    )
    with wave.open(str(path)) as wav:
        seconds = wav.getnframes() / wav.getframerate()
    assert seconds > 1
    assert result == {
        "text": "Guten Abend, hier ist Mika.",
        "jingle": _JINGLE,
        "seconds": pytest.approx(seconds, abs=0.06),
    }


async def test_a_rehearsal_names_the_songs_on_the_player() -> None:
    """The songs around the break come from the player's queue, clips passed over."""
    renderer = ProbeRenderer(
        [
            ("A - One", MediaType.TRACK),
            ("clip", MediaType.SOUND_EFFECT),
            ("B - Two", MediaType.TRACK),
        ]
    )
    section = {"prompt": "Nach <prev_songinfo> kommt <next_songinfo>, dann <very_next_songinfo>."}

    await renderer.probe_segment(_HOST, section, _PLAYER)

    assert renderer.prompts == [f"Nach A - One kommt B - Two, dann {PROBE_EXAMPLE_SONGS[2]}."]


async def test_a_rehearsal_opens_bare_when_the_segment_never_has_a_jingle() -> None:
    """A segment set to never open with a jingle is rehearsed without one."""
    renderer = ProbeRenderer()

    result = await renderer.probe_segment(
        _HOST, {"prompt": "Sag hallo.", "jingle_before": "never"}, _PLAYER
    )

    assert result["jingle"] == ""
    assert renderer.sounds == []


async def test_only_the_latest_rehearsal_is_kept() -> None:
    """A new rehearsal replaces the file of the one before."""
    renderer = ProbeRenderer()

    await renderer.probe_segment(_HOST, {"prompt": "Eins."}, _PLAYER)
    await renderer.probe_segment(_HOST, {"prompt": "Zwei."}, _PLAYER)

    first, second = renderer.served
    assert not first.exists()
    assert second.exists()


async def test_a_rehearsal_keeps_to_the_segments_length() -> None:
    """The script is cut to the segment's character limit like a break on air."""
    renderer = ProbeRenderer()
    renderer.reply = "Erster Satz ist kurz. " * 20
    section = {"prompt": "Rede.", "constraints": {"max_chars": 60}}

    result = await renderer.probe_segment(_HOST, section, _PLAYER)

    assert len(result["text"]) <= 80


async def test_the_weather_is_left_out_when_there_is_none() -> None:
    """An empty weather placeholder tells the AI to skip the weather."""
    renderer = ProbeRenderer()

    await renderer.probe_segment(_HOST, {"prompt": "Wetter: <weather_hourly>"}, _PLAYER)

    assert renderer.prompts == [f"Wetter: {NO_WEATHER_DATA_INSTRUCTION}"]


@pytest.mark.parametrize(
    ("prompt", "reply", "error"),
    [
        pytest.param("  ", "Hallo.", InvalidDataError, id="no prompt"),
        pytest.param("Rede.", " ", MusicAssistantError, id="nothing written"),
    ],
)
async def test_nothing_is_played_without_a_script(
    prompt: str, reply: str, error: type[Exception]
) -> None:
    """A rehearsal that has nothing to say fails instead of playing silence."""
    renderer = ProbeRenderer()
    renderer.reply = reply

    with pytest.raises(error):
        await renderer.probe_segment(_HOST, {"prompt": prompt}, _PLAYER)

    renderer.announce.assert_not_awaited()
