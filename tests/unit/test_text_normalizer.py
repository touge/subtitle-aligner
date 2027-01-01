from subtitle_aligner.core.text_normalizer import (
    build_normalized_text_map,
    normalize_for_matching,
)


def test_markdown_and_number_normalization():
    raw = "# 标题\n**2027年**增长了15%，圆周率是3.14。"
    tmap = build_normalized_text_map(raw, strip_markdown=True, language="Chinese")

    texts = [t.text for t in tmap.tokens]
    assert "2027" in texts
    assert "15%" in texts
    assert "3.14" in texts

    spoken_by_text = {t.text: t.spoken for t in tmap.tokens}
    assert spoken_by_text["2027"] == "二零二七"
    assert spoken_by_text["15%"].startswith("百分之")
    assert "点一四" in spoken_by_text["3.14"]

    # 校验 spoken_start/spoken_end 切片回映完全准确
    for dt in tmap.tokens:
        assert tmap.spoken_text[dt.spoken_start : dt.spoken_end] == dt.spoken


def test_bracketed_notes_stripping():
    raw = "氙（xiān）气是一种惰性气体。"
    kept = build_normalized_text_map(raw, strip_bracketed_notes=False)
    stripped = build_normalized_text_map(raw, strip_bracketed_notes=True)
    assert any(t.text == "xi" or t.text == "ān" or "xi" in t.text for t in kept.tokens)
    assert "".join(t.text for t in stripped.tokens) == "氙气是一种惰性气体"


def test_normalize_for_matching_same_rules():
    a = normalize_for_matching("2027年，增长15%。", language="Chinese")
    b = normalize_for_matching("二零二七年增长百分之十五", language="Chinese")
    assert a == b
