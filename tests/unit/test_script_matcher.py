import pytest

from subtitle_aligner.core.script_matcher import match_script_to_chunks
from subtitle_aligner.core.text_normalizer import build_normalized_text_map
from subtitle_aligner.exceptions import ScriptAudioMismatchError


def test_monotonic_chunk_matching_with_tn():
    script = (
        "今天我们来聊一聊2027年航天技术的新突破。第一部分讲的是推进系统，效率提升了15%。"
        "第二部分我们来看拉格朗日点轨道部署，通信延迟只有80毫秒。"
    )
    tmap = build_normalized_text_map(script, language="Chinese")

    chunk_asr = [
        "今天我们来聊一聊二零二七年航天技术的新突破第一部分讲的是推进系统效率提升了百分之十五",
        "第二部分我们来看拉格朗日点轨道部署通信延迟只有八十毫秒",
    ]
    report = match_script_to_chunks(
        tmap=tmap,
        chunk_asr_texts=chunk_asr,
        chunk_durations=[15.0, 12.0],
        language="Chinese",
    )
    assert len(report.matches) == 2
    assert report.matches[0].token_start == 0
    assert report.matches[0].token_end == report.matches[1].token_start
    assert report.matches[1].token_end == len(tmap.tokens)
    assert report.mean_similarity > 0.9


def test_script_audio_mismatch_raises():
    script = "拉格朗日点是天体力学中的特殊位置。"
    tmap = build_normalized_text_map(script, language="Chinese")
    with pytest.raises(ScriptAudioMismatchError):
        match_script_to_chunks(
            tmap=tmap,
            chunk_asr_texts=["今天晚饭吃红烧肉还是番茄炒蛋呢"],
            chunk_durations=[10.0],
            min_global_similarity=0.50,
        )
