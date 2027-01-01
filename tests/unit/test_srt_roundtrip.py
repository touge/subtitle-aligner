from subtitle_aligner.core.srt_exporter import normalize_and_validate_cues
from subtitle_aligner.core.srt_parser import parse_srt
from subtitle_aligner.core.subtitle_segmenter import build_cues_from_srt_entries
from subtitle_aligner.schemas import WordTimestamp


def test_realign_srt_preserves_multiline_and_sfx():
    old_srt = """1
00:00:00,000 --> 00:00:05,000
[音乐]

2
00:00:05,000 --> 00:00:12,000
<i>你好世界</i>
第二行保留
"""
    entries = parse_srt(old_srt)
    assert len(entries) == 2
    assert entries[0].spoken_source == ""
    assert entries[1].raw_text == "<i>你好世界</i>\n第二行保留"

    chars = list("你好世界第二行保留")
    words = [
        WordTimestamp(
            index=i,
            text=ch,
            spoken=ch,
            start_sec=6.0 + i * 0.2,
            end_sec=6.15 + i * 0.2,
        )
        for i, ch in enumerate(chars)
    ]
    cues = build_cues_from_srt_entries(entries, [None, (0, len(chars))], words)
    fixed, _ = normalize_and_validate_cues(cues, audio_duration_sec=15.0)

    assert len(fixed) == 2
    assert fixed[0].text == "[音乐]"
    assert fixed[1].text == "<i>你好世界</i>\n第二行保留"
    assert fixed[1].start_ms == 6000
    assert fixed[1].end_ms == int(round((6.15 + 8 * 0.2) * 1000))
