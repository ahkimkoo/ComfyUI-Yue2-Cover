"""Unit and integration tests for ComfyUI-Yue2-Cover."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yue2_cover_plugin.abc_tools import (
    beat_tempo,
    one_section,
    parse_abc,
    sanitize_target_abc,
    strip_chords,
)
from yue2_cover_plugin.compose_score import compose
from yue2_cover_plugin.generator import cut_prefix_and_trim_seam, seam_start
from yue2_cover_plugin.lyrics_planner import build_composite_lyrics_and_ties
from yue2_cover_plugin.nodes import NODE_CLASS_MAPPINGS, YuE2AddTimbre, YuE2AudioToLyrics, YuE2StyleBuilder, YuE2VoiceCover


REF_ABC = """X:1
T:
M:4/4
L:1/16
Q:1/4=80
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:C
% verse
V: Vocal
z4"C"G4c4e4|"G"d4c4B4z4|
V: Ins
Z2|
"""

TARGET_ABC_FULL = """X:1
T:
M:4/4
L:1/16
Q:1/4=96
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:G
% intro
V: Vocal
Z2|
V: Ins
g4f4e4d4|c4B4A4G4|
% verse
V: Vocal
"G"G4B4d4d4|"Em"e4e4d4d4|
V: Ins
Z2|
% chorus
V: Vocal
"C"c4c4B4B4|"D7"A4A4"G"G4G4|
V: Ins
Z2|
"""


def test_node_schema_matches_requirements():
    assert "YuE2VoiceCover" in NODE_CLASS_MAPPINGS
    assert "YuE2AddTimbre" in NODE_CLASS_MAPPINGS
    assert "YuE2AudioToLyrics" in NODE_CLASS_MAPPINGS
    assert "YuE2StyleBuilder" in NODE_CLASS_MAPPINGS

    cover_schema = YuE2VoiceCover.INPUT_TYPES()
    assert list(cover_schema["required"].keys()) == ["model", "clip", "vae", "abc", "style", "lyrics"]
    assert list(cover_schema["optional"].keys()) == [
        "seed",
        "steps",
        "max_retries",
        "trim_seam",
        "transpose_semitones",
        "cfg_scale",
        "max_duration",
        "timbre_lib",
    ]
    assert cover_schema["optional"]["transpose_semitones"][1]["default"] == 0
    assert cover_schema["optional"]["transpose_semitones"][1]["min"] == -12
    assert cover_schema["optional"]["transpose_semitones"][1]["max"] == 12
    assert cover_schema["optional"]["cfg_scale"][1]["default"] == 1.8
    assert cover_schema["optional"]["cfg_scale"][1]["min"] == 1.0
    assert cover_schema["optional"]["cfg_scale"][1]["max"] == 3.0
    assert cover_schema["optional"]["max_duration"][1]["default"] == 360.0
    assert cover_schema["optional"]["max_duration"][1]["min"] == 0.0
    assert cover_schema["optional"]["max_duration"][1]["max"] == 900.0
    for removed in ("ckpt_name", "timbre", "timbre_lyrics", "timbre_2", "timbre_3", "timbre_4", "source_audio", "lyrics_lookup", "asr_language", "whisper_model", "auto_key_match", "audio_encoder"):
        assert removed not in cover_schema["optional"]
    assert YuE2VoiceCover.RETURN_TYPES == ("AUDIO", "STRING")
    assert YuE2VoiceCover.RETURN_NAMES == ("audio", "selected_timbre")

    add_schema = YuE2AddTimbre.INPUT_TYPES()
    assert list(add_schema["required"].keys()) == ["audio", "abc"]
    assert list(add_schema["optional"].keys()) == ["lyrics", "name", "timbre_lib"]
    assert YuE2AddTimbre.RETURN_TYPES == ("YUE2_TIMBRE_LIB",)
    assert YuE2AddTimbre.RETURN_NAMES == ("timbre_lib",)

    # Test chainable YuE2AddTimbre non-destructive behavior (including optional empty lyrics)
    adder = YuE2AddTimbre()
    dummy_a1 = {"waveform": np.zeros((1, 2, 16000), dtype=np.float32), "sample_rate": 16000}
    dummy_a2 = {"waveform": np.ones((1, 2, 16000), dtype=np.float32), "sample_rate": 16000}
    (lib1,) = adder.add_timbre(audio=dummy_a1, abc=REF_ABC, lyrics="", name="ballad")
    (lib2,) = adder.add_timbre(audio=dummy_a2, abc=REF_ABC, lyrics="line two", name="", timbre_lib=lib1)
    assert len(lib1) == 1 and lib1[0]["name"] == "ballad" and lib1[0]["lyrics"] == "" and lib1[0]["abc"].startswith("X:1")
    assert len(lib2) == 2 and lib2[0]["name"] == "ballad" and lib2[1]["name"] == "timbre_2"

    # When ref_lyrics is empty, composite_abc labels prefix `% intro` and `[Intro]` has no ref lyrics
    comp_abc, _, _, _, timing = compose(REF_ABC, TARGET_ABC_FULL, reference_audio_seconds=6.0)
    empty_ref_abc, empty_ref_lyrics, _ = build_composite_lyrics_and_ties(
        comp_abc, TARGET_ABC_FULL, Fraction(timing["reference_boundary_quarters"]), [], "[Verse]\n第一句新歌词\n\n[Chorus]\n第二句新歌词"
    )
    assert "% intro\n" in empty_ref_abc
    assert empty_ref_lyrics.startswith("[Intro]\n\n")
    assert "第一句新歌词" in empty_ref_lyrics and "第二句新歌词" in empty_ref_lyrics

    # format_style preserves official Language -> Genre -> Vocal -> Instruments order
    from yue2_cover_plugin.lyrics_planner import format_style
    ordered = "Mandarin, C-pop, ballad, solo female vocal, piano, strings"
    assert format_style(ordered, "zh", bpm=90) == ordered

    asr_schema = YuE2AudioToLyrics.INPUT_TYPES()
    assert list(asr_schema["required"].keys()) == ["audio"]
    assert list(asr_schema["optional"].keys()) == ["whisper_model", "asr_language", "lyrics_lookup"]
    assert "style_hint" not in asr_schema["optional"]
    assert "abc" not in asr_schema["optional"]
    assert asr_schema["optional"]["asr_language"][0] == ["auto", "zh", "en", "ja", "ko", "yue"]
    assert asr_schema["optional"]["whisper_model"][1]["default"] == "whisper-small"
    assert "whisper-small" in asr_schema["optional"]["whisper_model"][0]
    assert "whisper-medium" in asr_schema["optional"]["whisper_model"][0]
    assert YuE2AudioToLyrics.RETURN_TYPES == ("STRING",)
    assert YuE2AudioToLyrics.RETURN_NAMES == ("lyrics",)


def test_sanitize_target_abc_handles_missing_section_and_single_voice():
    raw = """```abc
X:1
T:
M:4/4
L:1/16
Q:1/4=95.6
V: Vocal
K:C
c4d4e4f4|g8g8|
```"""
    cleaned = sanitize_target_abc(raw)
    parsed = parse_abc(cleaned)
    assert parsed.bpm == 96
    assert len(parsed.voices["Vocal"].bars) == 2
    assert len(parsed.voices["Ins"].bars) == 2
    assert "% verse" in cleaned


def test_compose_aligns_to_exact_25hz_codec_frame_and_preserves_target():
    joined, _, _, inv, timing = compose(REF_ABC, TARGET_ABC_FULL, reference_audio_seconds=6.0)
    assert inv["pass"] is True
    assert timing["target_and_composite_bpm"] == 96
    assert abs(timing["reference_normalized_seconds"] * 25 - timing["reference_codec_frames"]) < 1e-9
    assert timing["reference_samples_48khz"] == int(round(timing["reference_normalized_seconds"] * 48000))


def test_melody_only_mode_strips_chords_cleanly():
    target_melody = strip_chords(TARGET_ABC_FULL)
    ref_melody = strip_chords(REF_ABC)
    joined, _, _, inv, _ = compose(ref_melody, target_melody)
    assert inv["pass"] is True
    comp = parse_abc(joined)
    assert comp.voices["Vocal"].chords == []


def test_official_yue2_tagged_lyrics_leave_instrumental_intro_empty():
    joined, _, _, _, timing = compose(REF_ABC, TARGET_ABC_FULL)
    user_lyrics = "[Verse]\n清晨阳光照进窗台\n微风吹过街道\n\n[Chorus]\n陪我奔向远方\n把阴影留在身后"
    final_abc, comp_lyrics, lang = build_composite_lyrics_and_ties(
        composite_abc=joined,
        target_abc=TARGET_ABC_FULL,
        boundary_quarters=Fraction(timing["reference_boundary_quarters"]),
        ref_lyrics=["歌手参考音色第一句"],
        user_lyrics=user_lyrics,
    )
    assert lang == "zh"
    # Intro must be an empty [Intro] block while Verse and Chorus carry their lyrics
    assert "[Intro]\n\n[Verse]\n清晨阳光照进窗台" in comp_lyrics
    assert "[Chorus]\n陪我奔向远方" in comp_lyrics
    assert comp_lyrics.startswith("[Verse]\n歌手参考音色第一句")
    parse_abc(final_abc)


def test_lrc_lyrics_apply_chinese_held_tail_ties():
    joined, _, _, _, timing = compose(REF_ABC, TARGET_ABC_FULL)
    # Verse starts at bar 2 = 8 quarters at 96 BPM -> 5.0s; Chorus at bar 4 = 16 quarters -> 10.0s
    # Notice Verse bar 2 has 4 notes (`e4e4d4d4`) for a 3-char line -> last same-pitch pair `d4-d4` gets tied!
    lrc = (
        "[00:05.00]看阳光\n"
        "[00:07.50]微风吹\n"
        "[00:10.00]向远方\n"
        "[00:12.50]不回头\n"
    )
    final_abc, comp_lyrics, lang = build_composite_lyrics_and_ties(
        composite_abc=joined,
        target_abc=TARGET_ABC_FULL,
        boundary_quarters=Fraction(timing["reference_boundary_quarters"]),
        ref_lyrics=["参考句"],
        user_lyrics=lrc,
    )
    assert lang == "zh"
    assert "d4-d4" in final_abc or "G4-G4" in final_abc
    assert "看阳光" in comp_lyrics


def test_cut_prefix_and_trim_seam():
    sr = 16000
    t1 = np.linspace(0, 1, sr * 2, endpoint=False)
    ref_part = 0.25 * np.sin(2 * np.pi * 220 * t1)
    echo_part = 0.2 * np.sin(2 * np.pi * 330 * np.linspace(0, 1, int(sr * 0.5), endpoint=False))
    dead_air = np.zeros(int(sr * 0.6), dtype=np.float32)
    song_part = 0.3 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr * 3, endpoint=False))
    full = np.concatenate([ref_part, echo_part, dead_air, song_part]).astype(np.float32)
    wav = torch.from_numpy(np.stack([full, full], axis=0))[None]  # [1, 2, N]

    cut_audio, trimmed = cut_prefix_and_trim_seam(
        {"waveform": wav, "sample_rate": sr},
        reference_seconds=2.0,
        enable_trim_seam=True,
    )
    assert 0.95 <= trimmed <= 1.15
    out_sec = cut_audio["waveform"].shape[-1] / sr
    assert abs(out_sec - 3.05) < 0.1
    assert seam_start(song_part[:, None], sr) is None


def test_one_section_and_beat_tempo():
    sec = one_section(TARGET_ABC_FULL)
    assert sec.count("% ") == 1 and "% verse" in sec
    beats = [0.25 + 0.5 * k for k in range(20)]
    assert abs(beat_tempo(beats) - 120.0) < 1e-3


def test_transpose_abc_shifts_all_pitches_chords_and_keys():
    from yue2_cover_plugin.abc_tools import parse_abc, transpose_abc

    orig = parse_abc(REF_ABC)
    up5 = transpose_abc(REF_ABC, 5)
    shifted = parse_abc(up5)
    assert shifted.voices["Vocal"].keys[0][1] == "F"
    assert shifted.voices["Vocal"].chords[0][1] == "F"
    assert [n[1] for n in shifted.voices["Vocal"].notes] == [n[1] + 5 for n in orig.voices["Vocal"].notes]
    assert [n[1] for n in shifted.voices["Ins"].notes] == [n[1] + 5 for n in orig.voices["Ins"].notes]


def test_lyrics_planner_never_puts_lyrics_into_zero_note_interlude():
    from yue2_cover_plugin.lyrics_planner import _assign_tagged_blocks_to_sections

    # Mirrors Xu Wei LanLianHua SheetSage2 8-section layout (interludes have 0 vocal notes!)
    sec_list = [
        {"label": "verse", "note_count": 64, "is_sung": True},
        {"label": "chorus", "note_count": 20, "is_sung": True},
        {"label": "interlude", "note_count": 0, "is_sung": False},
        {"label": "verse", "note_count": 63, "is_sung": True},
        {"label": "chorus", "note_count": 20, "is_sung": True},
        {"label": "interlude", "note_count": 0, "is_sung": False},
        {"label": "verse", "note_count": 60, "is_sung": True},
        {"label": "outro", "note_count": 30, "is_sung": True},
    ]
    user_blocks = [
        ("verse 1", ["没有什么能够阻挡", "你对自由的向往", "天马行空的生涯", "你的心了无牵挂"]),
        ("pre-chorus", ["穿过幽暗的岁月", "也曾感到彷徨", "当你低头的瞬间", "才发觉脚下的路"]),
        ("chorus", ["心中那自由的世界", "如此的清澈高远", "盛开着永不凋零", "蓝莲花"]),
        ("pre-chorus", ["穿过幽暗的岁月", "也曾感到彷徨", "当你低头的瞬间", "才发觉脚下的路"]),
        ("pre-chorus", ["穿过幽暗的岁月", "也曾感到彷徨", "当你低头的瞬间", "才发觉脚下的路"]),
        ("chorus", ["心中那自由的世界", "如此的清澈高远", "盛开着永不凋零", "蓝莲花"]),
        ("guitar solo", []),
        ("outro", []),
    ]
    assigned = _assign_tagged_blocks_to_sections(user_blocks, sec_list)
    assert assigned[2] == [], "0-note interlude must remain empty!"
    assert assigned[5] == [], "0-note interlude must remain empty!"
    assert assigned[6] == [], "trailing guitar solo must remain empty!"
    assert assigned[7] == [], "trailing outro must remain empty!"
    assert len(assigned[0]) >= 6 and len(assigned[1]) >= 2
    assert len(assigned[3]) >= 6 and len(assigned[4]) >= 2


def test_lyrics_lookup_schema_and_offline_helpers():
    from yue2_cover_plugin.lyrics_lookup import (
        extract_query_lines,
        line_overlap,
        parse_netease_lrc,
    )

    spec = YuE2AudioToLyrics.INPUT_TYPES()
    assert "lyrics_lookup" in spec["optional"]
    assert spec["optional"]["lyrics_lookup"][0] == "BOOLEAN"
    assert spec["optional"]["lyrics_lookup"][1]["default"] is True

    sample_lrc = "[00:00.40]作词：许巍\n[00:05.71]没有什么能够阻挡\n[00:11.13]你对自由的向往\n[00:16.69]天马行空的生涯\n"
    parsed = parse_netease_lrc(sample_lrc)
    assert len(parsed) == 3
    assert parsed[0] == (5.71, "没有什么能够阻挡")

    q = extract_query_lines(["没有什么能够阻挡", "你对自由的向往", "天马星空的生涯"])
    assert line_overlap(q, [t for _, t in parsed]) == 1.0


def test_smart_multi_clip_reference_selection_uses_tempo_and_drums():
    from yue2_cover_plugin.audio_features import select_best_reference

    ballad_clip = {"name": "ballad", "true_bpm": 88.0, "drums": 0.12}
    rock_clip = {"name": "rock", "true_bpm": 91.0, "drums": 0.45}
    fast_clip = {"name": "fast", "true_bpm": 140.0, "drums": 0.42}

    # For a 90 BPM rock song (drums=0.44), rock_clip beats ballad_clip even though both fit MAX_STRETCH
    chosen, rep = select_best_reference([ballad_clip, rock_clip, fast_clip], target_bpm=90, target_drums=0.44)
    assert chosen["name"] == "rock"
    assert rep["chosen_index"] == 1

    # For a 90 BPM acoustic ballad (drums=0.10), ballad_clip wins
    chosen2, _ = select_best_reference([ballad_clip, rock_clip, fast_clip], target_bpm=90, target_drums=0.10)
    assert chosen2["name"] == "ballad"


def test_source_asr_noise_filter_and_unheard_spans():
    from yue2_cover_plugin.source_asr import heard_noise, prompt_echo, unheard_spans

    assert heard_noise("词曲" * 10, 1.0) is True
    assert heard_noise("没有什么能够阻挡", 4.0) is False
    assert prompt_echo("以下是一首中文歌曲的歌词以下是一首中文歌曲", "以下是一首中文歌曲的歌词。") is True
    assert prompt_echo("没有什么能够阻挡", "以下是一首中文歌曲的歌词。") is False

    # Notes from 0-5s are heard; notes from 10-15s are unheard -> should emit 1 refill span around [9.5, 15.5]
    segs = [{"start": 0.0, "end": 5.0, "text": "没有什么能够阻挡", "words": [{"w": "没", "s": 0.5, "e": 1.0}, {"w": "挡", "s": 4.2, "e": 4.8}]}]
    notes = [(0.5, 1.0), (4.2, 4.8), (10.0, 11.0), (11.2, 13.0), (13.2, 15.0)]
    spans = unheard_spans(segs, notes)
    assert len(spans) == 1
    assert spans[0][0] == 9.5 and spans[0][1] == 15.5


def test_zero_timbre_pure_style_lyrics_planner():
    from yue2_cover_plugin.lyrics_planner import build_target_only_lyrics_and_ties

    final_abc, formatted, lang = build_target_only_lyrics_and_ties(
        REF_ABC, "[Verse]\n分手应该体面\n谁都不要说抱歉\n"
    )
    assert lang == "zh"
    assert "[Verse]" in formatted
    assert "分手应该体面" in formatted
    assert parse_abc(final_abc).bpm == 80


def test_intro_pickup_notes_are_never_silenced():
    from yue2_cover_plugin.lyrics_planner import build_target_only_lyrics_and_ties

    houlai_like = """X:1
T:
M:4/4
L:1/16
Q:1/4=75
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:Eb
% intro
V: Vocal
z4"Ab"z4"Bb"z4g2fe|
V: Ins
z6ggf4z4|
% verse
V: Vocal
"Eb"e4z2e2e2f2g2a2|"Gm"g6a2f2ef3dd|
V: Ins
Z2|
"""
    final_abc, formatted, _ = build_target_only_lyrics_and_ties(
        houlai_like, "[Verse]\n后来我总算学会了如何去爱\n"
    )
    assert "g2fe|" in final_abc, "Intro pickup notes (anacrusis) for Line 1 must NEVER be silenced!"
    assert "[Intro]" in formatted and "[Verse]\n后来我总算学会了如何去爱" in formatted


def test_hf_whisper_dir_discovery_priority(tmp_path):
    from yue2_cover_plugin.whisper_backend import resolve_hf_whisper_dir

    ckpt_dir = tmp_path / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    whisper_dir = tmp_path / "models" / "whisper"
    # Place two different versions under ComfyUI/models/whisper/
    for name in ("whisper-base", "whisper-large-v3"):
        d = whisper_dir / name
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"0")

    chosen = resolve_hf_whisper_dir(checkpoints_dir=ckpt_dir, auto_download=False)
    assert chosen.name == "whisper-large-v3"

    # Preferred whisper-small takes top priority when present
    sm = whisper_dir / "whisper-small"
    sm.mkdir(parents=True)
    (sm / "config.json").write_text("{}", encoding="utf-8")
    (sm / "model.safetensors").write_bytes(b"0")
    chosen2 = resolve_hf_whisper_dir(checkpoints_dir=ckpt_dir, auto_download=False)
    assert chosen2.name == "whisper-small"

    # Explicit model_name overrides priority
    chosen3 = resolve_hf_whisper_dir(checkpoints_dir=ckpt_dir, auto_download=False, model_name="whisper-base")
    assert chosen3.name == "whisper-base"


def test_chunks_to_segments_fallbacks_prevent_empty_asr():
    from yue2_cover_plugin.source_asr import heard_noise
    from yue2_cover_plugin.whisper_backend import _chunks_to_segments

    # 1. Empty chunks with non-empty fallback_text must still emit a segment
    segs = _chunks_to_segments([], offset_sec=5.0, word_level=False, fallback_text="没有什么能够阻挡", window_dur=10.0)
    assert len(segs) == 1
    assert segs[0]["text"] == "没有什么能够阻挡"
    assert segs[0]["start"] == 5.0 and segs[0]["end"] == 15.0

    # 2. Collapsed (0.0, 0.0) timestamp must not cause heard_noise to drop a real 16-char line
    collapsed = _chunks_to_segments(
        [{"text": "没有什么能够阻挡你对自由的向往", "timestamp": (0.0, 0.0)}],
        offset_sec=0.0,
        word_level=False,
        window_dur=10.0,
    )
    assert len(collapsed) == 1
    dur = collapsed[0]["end"] - collapsed[0]["start"]
    assert dur >= 1.5
    assert not heard_noise(collapsed[0]["text"], dur)


def test_style_builder_multiselect_and_zero_llm_chinese_translation():
    from pathlib import Path
    import importlib.util

    from yue2_cover_plugin.style_builder import (
        GENRE_TAGS,
        INSTRUMENT_TAGS,
        LANGUAGE_TAGS,
        VOCAL_TAGS,
    )

    schema = YuE2StyleBuilder.INPUT_TYPES()
    for field in ("language", "genre", "vocal", "instruments"):
        assert field in schema["optional"]
        assert schema["optional"][field][0] == "STRING"
    assert "custom_prompt" in schema["optional"]
    assert YuE2StyleBuilder.RETURN_TYPES == ("STRING",)
    assert YuE2StyleBuilder.RETURN_NAMES == ("style",)

    # Verify ComfyUI frontend extension is exported and stays in sync with Python tag maps
    repo_root = Path(__file__).resolve().parent.parent
    init_text = (repo_root / "__init__.py").read_text(encoding="utf-8")
    assert 'WEB_DIRECTORY = "./web"' in init_text
    js_path = repo_root / "web" / "yue2_style_builder.js"
    assert js_path.exists()
    js_text = js_path.read_text(encoding="utf-8")
    for tag_map in (LANGUAGE_TAGS, GENRE_TAGS, VOCAL_TAGS, INSTRUMENT_TAGS):
        for label in tag_map:
            assert f'"{label}"' in js_text, f"Missing tag {label!r} in web/yue2_style_builder.js"

    node = YuE2StyleBuilder()
    # Comma-separated multi-select strings (emitted by the interactive pill UI)
    (style,) = node.build_style(
        language="中文/国语",
        genre="华语流行, 抒情慢歌",
        vocal="独唱女声, 温暖女声",
        instruments="钢琴, 木吉他/原声吉他, 弦乐, 克制轻鼓",
        custom_prompt="伤感、92BPM，无鼓点；自然录音棚，night drive mood",
    )
    assert "Mandarin" in style
    assert "C-pop" in style and "ballad" in style
    assert "solo female vocal" in style and "warm female vocal" in style
    assert "piano" in style and "acoustic guitar" in style and "strings" in style and "restrained drums" in style
    assert "melancholic" in style and "92 BPM" in style and "no drums" in style
    assert "natural studio recording" in style and "night drive mood" in style

    # Python list inputs remain supported for programmatic/API callers
    (from_lists,) = node.build_style(
        language=["英语", "中文/国语"],
        instruments=["钢琴", "电贝斯"],
    )
    assert "English" in from_lists and "Mandarin" in from_lists
    assert "piano" in from_lists and "electric bass" in from_lists

    # Compound Chinese phrase segmentation without LLM
    (compound,) = node.build_style(custom_prompt="温暖抒情女声，重鼓点摇滚，120拍")
    assert "warm" in compound and "emotional ballad" in compound and "female vocal" in compound
    assert "heavy drums" in compound and "rock" in compound and "120 BPM" in compound
