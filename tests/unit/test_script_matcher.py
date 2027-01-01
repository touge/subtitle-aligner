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


def test_seam_refinement_prevents_boundary_drift_with_length_skew():
    # 模拟真实 19:30 故障：块 0 内有一段 ASR 写法比原稿短很多的数学/噪声文本，
    # 稀疏锚点线性插值会严重偏左；局部接缝对齐必须精确钉在“毫秒 | 这两个”之间。
    script = (
        "先说开场背景知识，这一段里有一大堆容易被识别缩短的数字表述比如十的负十三次方秒到十的负二十次方秒之间，"
        "都会被周围的热碰撞彻底打散，退回成普通的经典物理。而咱们人类产生一个念头，眨一下眼，"
        "做一次有意识的判断，大概需要几十到几百毫秒。"
        "这两个时间尺度中间，差了整整十几个数量级。这就好比你端着一口正在沸腾的开水锅。"
    )
    tmap = build_normalized_text_map(script, language="Chinese")
    chunk_asr = [
        "先说开场背景知识这一段里有一大堆容易被识别缩短的数字表述比如10秒到20秒都会被周围的热碰撞彻底打散退回成普通的经典物理而咱们人类产生一个念头眨一下眼做一次有意识的判断大概需要几十到几百毫秒",
        "这两个时间尺度中间差了整整十几个数量级这就好比你端着一口正在沸腾的开水锅",
    ]
    report = match_script_to_chunks(
        tmap=tmap,
        chunk_asr_texts=chunk_asr,
        chunk_durations=[30.0, 12.0],
        language="Chinese",
    )
    chunk0_spoken = report.matches[0].spoken_text
    chunk1_spoken = report.matches[1].spoken_text
    assert chunk0_spoken.endswith("毫秒"), f"chunk0 ended with: {chunk0_spoken[-12:]!r}"
    assert chunk1_spoken.startswith("这两个"), f"chunk1 started with: {chunk1_spoken[:12]!r}"


def test_extract_chunk_head_speech_skips_long_leading_silence():
    import numpy as np

    from subtitle_aligner.core.long_audio_aligner import extract_chunk_head_speech
    from subtitle_aligner.core.vad_chunker import AudioChunk

    sr = 16000
    # 模拟 60 秒切片：前 25 秒纯静音(0.0)，25~50 秒有语音(1.0)
    wav = np.zeros(60 * sr, dtype=np.float32)
    wav[25 * sr : 50 * sr] = 1.0
    chunk = AudioChunk(
        chunk_index=1,
        start_sec=100.0,
        end_sec=160.0,
        pad_start_sec=100.0,
        pad_end_sec=160.0,
        waveform=wav,
    )
    # 块内首段人声在全局 125.0s -> 150.0s
    head = extract_chunk_head_speech(chunk, sr, speech_segments=[(0.0, 95.0), (125.0, 150.0)], head_window_sec=20.0)
    assert head.shape[0] == 20 * sr
    # 前 0.2s 为 pre_roll，随后全是 1.0 语音，不再是全 0 静音
    assert float(head.mean()) > 0.95
