from subtitle_aligner.core.srt_exporter import normalize_and_validate_cues, render_srt
from subtitle_aligner.core.subtitle_segmenter import segment_words_to_cues
from subtitle_aligner.schemas import WordTimestamp


def _make_words(chars: str, puncts: dict[int, str] | None = None, step: float = 0.25):
    puncts = puncts or {}
    words = []
    t = 0.5
    for i, ch in enumerate(chars):
        words.append(
            WordTimestamp(
                index=i,
                text=ch,
                spoken=ch,
                start_sec=t,
                end_sec=t + step - 0.02,
                trailing_punct=puncts.get(i, ""),
            )
        )
        t += step
    return words


def test_segmenter_punctuation_and_validation():
    text = "第一句话讲完了第二句话非常非常长而且带着问号吗"
    words = _make_words(text, puncts={6: "。", 22: "？"})
    cues = segment_words_to_cues(
        words,
        max_chars_per_line=12.0,
        strip_trailing_punct=True,
        strip_all_punct=False,
    )
    fixed, _ = normalize_and_validate_cues(cues, audio_duration_sec=10.0)
    srt = render_srt(fixed)

    assert len(fixed) >= 2
    assert fixed[0].text == "第一句话讲完了"  # 句号已剥离
    assert fixed[-1].text.endswith("？")     # 问号保留
    assert fixed[0].start_ms == 500          # 不人为拉回 0.0s
    assert "-->" in srt
    for i in range(len(fixed)):
        assert fixed[i].start_ms < fixed[i].end_ms
        if i > 0:
            assert fixed[i - 1].end_ms <= fixed[i].start_ms


def test_segmenter_balanced_no_orphan_char():
    # 21 字无标点长句必须均衡切分，绝不能切出“20字+1字”
    text = "水分子浓度和电磁干扰全代进了量子力学公式里"
    words = _make_words(text)
    cues = segment_words_to_cues(words, max_chars_per_line=20.0)
    assert len(cues) == 2
    assert min(len(c.text) for c in cues) >= 8


def test_segmenter_prefers_comma_over_midword_wrap():
    # 应优先在逗号处断开，而不是在“犯困”中间硬折行
    text = "按常规理解这药的副作用明明是让人容易犯困乏力"
    words = _make_words(text, puncts={4: "，", 19: "、"})
    cues = segment_words_to_cues(words, max_chars_per_line=20.0, strip_trailing_punct=True)
    assert cues[0].text == "按常规理解"
    assert "犯困" in cues[1].text


def test_segmenter_never_splits_chinese_word():
    # 26 字无标点长句，正中点恰好落在“发 | 生”之间，必须利用分词保护完整词“发生”
    text = "他认为人类大脑里每秒都在发生着超越经典物理的量子活动"
    words = _make_words(text)
    cues = segment_words_to_cues(words, max_chars_per_line=20.0)
    assert len(cues) == 2
    assert any("发生" in c.text for c in cues)
    assert not cues[0].text.endswith("发")


def test_apply_cue_padding_respects_gaps_and_bounds():
    from subtitle_aligner.core.srt_exporter import apply_cue_padding
    from subtitle_aligner.schemas import SubtitleCue

    cues = [
        SubtitleCue(index=1, start_ms=50, end_ms=1000, text="第一句"),
        SubtitleCue(index=2, start_ms=1500, end_ms=2000, text="第二句"),  # gap=500ms，充足
        SubtitleCue(index=3, start_ms=2100, end_ms=2500, text="第三句"),  # gap=100ms，紧张
        SubtitleCue(index=4, start_ms=2500, end_ms=2950, text="第四句"),  # gap=0ms，不动
    ]
    padded = apply_cue_padding(cues, audio_duration_sec=3.0, pad_start_ms=80, pad_end_ms=120, min_gap_ms=40)
    # 首条不低于 0ms
    assert padded[0].start_ms == 0
    # 充足空隙吃满 pad_end=120 / pad_start=80
    assert padded[0].end_ms == 1120
    assert padded[1].start_ms == 1420
    # 紧张空隙 avail=100-40=60 按比例瓜分，仍保留 40ms 间隔
    assert padded[2].start_ms - padded[1].end_ms == 40
    # 0ms 空隙不重叠
    assert padded[2].end_ms == 2500
    assert padded[3].start_ms == 2500
    # 末条不超过音频总时长 3000ms
    assert padded[3].end_ms == 3000


def test_snap_cue_edges_covers_full_audio_duration():
    from subtitle_aligner.core.srt_exporter import snap_cue_edges
    from subtitle_aligner.schemas import SubtitleCue

    cues = [
        SubtitleCue(index=1, start_ms=1250, end_ms=3000, text="开头静音两秒后开口"),
        SubtitleCue(index=2, start_ms=3200, end_ms=7800, text="结尾留白两秒音乐"),
    ]
    snapped = snap_cue_edges(cues, audio_duration_sec=10.25)
    assert snapped[0].start_ms == 0
    assert snapped[0].end_ms == 3000
    assert snapped[1].start_ms == 3200
    assert snapped[1].end_ms == 10250


def test_segmenter_strip_all_punct_keeps_hyphen_and_mid_pause_space():
    words = [
        WordTimestamp(index=0, text="简", spoken="简", start_sec=0.0, end_sec=0.2),
        WordTimestamp(index=1, text="称", spoken="称", start_sec=0.2, end_sec=0.4),
        WordTimestamp(index=2, text="Orch", spoken="Orch", start_sec=0.4, end_sec=0.8, trailing_punct="-"),
        WordTimestamp(index=3, text="OR", spoken="OR", start_sec=0.8, end_sec=1.1, trailing_punct="。"),
        WordTimestamp(index=4, text="火", spoken="火", start_sec=1.3, end_sec=1.5),
        WordTimestamp(index=5, text="候", spoken="候", start_sec=1.5, end_sec=1.7, trailing_punct="、"),
        WordTimestamp(index=6, text="油", spoken="油", start_sec=1.7, end_sec=1.9),
        WordTimestamp(index=7, text="温", spoken="温", start_sec=1.9, end_sec=2.1, trailing_punct="？"),
    ]
    cues = segment_words_to_cues(words, max_chars_per_line=20.0, strip_all_punct=True)
    assert cues[0].text == "简称Orch-OR"
    assert cues[1].text == "火候 油温"
