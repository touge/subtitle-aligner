from subtitle_aligner.core.span_mapper import map_aligned_tokens_to_words
from subtitle_aligner.core.text_normalizer import build_normalized_text_map
from subtitle_aligner.schemas import RawAlignedToken


def test_span_mapper_handles_missing_and_zero_duration():
    tmap = build_normalized_text_map("2027年氙气实验。", language="Chinese")
    # 故意模拟：丢了“气”，且“年”是零时长 80ms bin
    raw = [
        RawAlignedToken(text="二", start_sec=0.10, end_sec=0.20),
        RawAlignedToken(text="零", start_sec=0.20, end_sec=0.30),
        RawAlignedToken(text="二", start_sec=0.30, end_sec=0.40),
        RawAlignedToken(text="七", start_sec=0.40, end_sec=0.50),
        RawAlignedToken(text="年", start_sec=0.50, end_sec=0.50),
        RawAlignedToken(text="氙", start_sec=0.60, end_sec=0.75),
        RawAlignedToken(text="实", start_sec=0.90, end_sec=1.05),
        RawAlignedToken(text="验", start_sec=1.05, end_sec=1.25),
    ]
    words, warnings, zero_repaired = map_aligned_tokens_to_words(tmap, raw, audio_duration_sec=2.0)

    assert len(words) == len(tmap.tokens)
    assert words[0].text == "2027"
    assert abs(words[0].start_sec - 0.10) < 1e-3
    assert abs(words[0].end_sec - 0.50) < 1e-3
    # 零时长“年”已修补
    assert zero_repaired >= 1
    assert words[1].end_sec > words[1].start_sec
    # 缺失“气”被局部缝隙插值修补并打 warning
    qi_word = next(w for w in words if w.text == "气")
    assert qi_word.interpolated is True
    assert 0.75 <= qi_word.start_sec < qi_word.end_sec <= 0.90
    assert any(w.code == "INTERPOLATED_TOKEN" for w in warnings)
