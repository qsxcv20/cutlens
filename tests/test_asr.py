"""本地 ASR 回退：无后端返回 ASR_UNAVAILABLE；假 faster_whisper 后端走真实音频抽取+分段输出。"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import types
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens import asr
from cutlens.cli import app

runner = CliRunner()

REQUIRED_HINT = (
    "跳过语音转写，notes.audio 留空即可，不要阻塞剪辑流程；"
    "如需启用安装 faster-whisper 并准备本地模型或用 --allow-download"
)


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-600:]


@pytest.fixture(scope="module")
def tone_video(tmp_path_factory) -> Path:
    """绿 4s @10fps + 440Hz 正弦音轨。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path_factory.mktemp("media") / "tone.mp4"
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=160x120:d=4:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4:sample_rate=44100",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-shortest",
            str(out),
        ]
    )
    return out


@pytest.fixture()
def isolated_model_env(tmp_path, monkeypatch):
    """隔离模型缓存/环境变量，保证测试不会读到本机真实缓存或联网。"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("CUTLENS_ASR_MODEL_DIR", raising=False)
    monkeypatch.delenv("CUTLENS_MODEL_DIR", raising=False)
    return tmp_path


def _model_dir(tmp_path: Path, name: str = "fake-model") -> Path:
    model_dir = tmp_path / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.bin").write_bytes(b"fake-model-weights")
    return model_dir


class FakeModelFactory:
    """构造假 faster_whisper 模块；记录初始化参数与每次转写收到的真实 wav。"""

    def __init__(self, segments_per_call=None):
        self.init_calls: list[dict] = []
        self.transcribe_calls: list[dict] = []
        self.segments_per_call = segments_per_call

    def make_module(self):
        factory = self

        class FakeWhisperModel:
            def __init__(
                self,
                model_size_or_path,
                *,
                device="auto",
                compute_type="default",
                local_files_only=False,
                **kwargs,
            ):
                factory.init_calls.append(
                    {
                        "model": model_size_or_path,
                        "device": device,
                        "compute_type": compute_type,
                        "local_files_only": local_files_only,
                        "kwargs": kwargs,
                    }
                )

            def transcribe(self, audio, language=None, **kwargs):
                p = Path(audio)
                with wave.open(str(p), "rb") as w:
                    frames = w.getnframes()
                    rate = w.getframerate()
                    channels = w.getnchannels()
                    width = w.getsampwidth()
                audio_meta = {
                    "exists": p.is_file(),
                    "suffix": p.suffix,
                    "rate": rate,
                    "channels": channels,
                    "width": width,
                    "seconds": frames / float(rate) if rate else 0.0,
                }
                factory.transcribe_calls.append(
                    {"audio": str(p), "language": language, **audio_meta}
                )
                idx = len(factory.transcribe_calls) - 1
                if factory.segments_per_call is not None:
                    segs = factory.segments_per_call(idx, audio_meta)
                else:
                    segs = [
                        types.SimpleNamespace(start=0.0, end=0.5, text=" 本地转写测试 ")
                    ]
                info = types.SimpleNamespace(
                    language=language or "zh",
                    language_probability=0.96,
                    duration=audio_meta["seconds"],
                )
                return iter(segs), info

        return types.SimpleNamespace(WhisperModel=FakeWhisperModel)


def test_transcribe_missing_backend_returns_unavailable(
    tmp_path, tone_video, monkeypatch
):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    ws = tmp_path / "ws"
    res = _invoke(["transcribe", tone_video, "-w", ws, "--json"])
    assert res.exit_code == 1
    lines = [line for line in res.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, "错误 --json 应单行输出"
    data = json.loads(lines[0])
    assert data["schema_version"] == 1 and data["ok"] is False
    err = data["error"]
    assert err["code"] == "ASR_UNAVAILABLE"
    assert "缺" in err["message"] and "faster" in err["message"]
    assert err["hint"] == REQUIRED_HINT
    assert "Traceback" not in res.output

    text = _invoke(["transcribe", tone_video, "-w", ws])
    assert text.exit_code == 1
    assert "ASR 本地回退不可用" in text.output
    assert REQUIRED_HINT in text.output
    assert "Traceback" not in text.output


def test_transcribe_no_local_model_does_not_touch_backend_or_network(
    tmp_path, tone_video, monkeypatch, isolated_model_env
):
    factory = FakeModelFactory()
    monkeypatch.setitem(sys.modules, "faster_whisper", factory.make_module())
    ws = tmp_path / "ws"
    res = _invoke(["transcribe", tone_video, "-w", ws, "--model", "small", "--json"])
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    err = data["error"]
    assert err["code"] == "ASR_UNAVAILABLE"
    assert "无本地模型" in err["message"] and "--allow-download" in err["message"]
    assert err["hint"] == REQUIRED_HINT
    assert factory.init_calls == []
    assert factory.transcribe_calls == []

    res2 = _invoke(
        [
            "transcribe",
            tone_video,
            "-w",
            ws,
            "--model",
            str(tmp_path / "not-a-model"),
            "--json",
        ]
    )
    assert res2.exit_code == 1
    assert json.loads(res2.stdout)["error"]["code"] == "ASR_UNAVAILABLE"
    assert factory.init_calls == []
    assert "Traceback" not in res2.output


def test_transcribe_fake_backend_extracts_audio_and_offsets_cues(
    tmp_path, tone_video, monkeypatch, isolated_model_env
):
    model_dir = _model_dir(tmp_path)

    def segments(idx, audio_meta):
        return [
            types.SimpleNamespace(start=0.1, end=0.6, text=" 第一句 "),
            types.SimpleNamespace(start=0.6, end=0.7, text="   "),
            types.SimpleNamespace(start=0.8, end=1.4, text="second"),
        ]

    factory = FakeModelFactory(segments)
    monkeypatch.setitem(sys.modules, "faster_whisper", factory.make_module())
    ws = tmp_path / "ws"
    res = _invoke(
        [
            "transcribe",
            tone_video,
            "-w",
            ws,
            "--model",
            model_dir,
            "--language",
            "zh",
            "--start",
            "0",
            "--end",
            "2",
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    lines = [line for line in res.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, "--json 应单行输出"
    data = json.loads(lines[0])
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["video_id"]
    assert Path(data["video"]).resolve() == tone_video.resolve()
    assert [c["text"] for c in data["cues"]] == ["第一句", "second"]
    assert data["cues"][0]["start_t"] == pytest.approx(0.1)
    assert data["cues"][0]["end_t"] == pytest.approx(0.6)
    assert data["cues"][1]["start_t"] == pytest.approx(0.8)
    assert data["cues"][1]["end_t"] == pytest.approx(1.4)
    meta = data["meta"]
    assert meta["backend"] == "faster_whisper"
    assert meta["model"] == str(model_dir)
    assert meta["model_source"] == "path"
    assert meta["local_files_only"] is True
    assert meta["language"] == "zh"
    assert meta["range_start_t"] == 0.0 and meta["range_end_t"] == 2.0
    assert meta["audio_seconds"] == 2.0
    assert meta["chunks"] == 1 and meta["segments"] == 2

    assert len(factory.init_calls) == 1
    init = factory.init_calls[0]
    assert init["model"] == str(model_dir)
    assert init["local_files_only"] is True

    assert len(factory.transcribe_calls) == 1
    call = factory.transcribe_calls[0]
    assert call["exists"] is True
    assert call["suffix"] == ".wav"
    assert call["rate"] == 16000 and call["channels"] == 1
    assert call["seconds"] == pytest.approx(2.0, abs=0.25)
    assert call["language"] == "zh"

    # 源视频秒偏移：--start 1.0 → 后端相对 0.1s 的输出应落到 1.1s
    res2 = _invoke(
        [
            "transcribe",
            tone_video,
            "-w",
            ws,
            "--model",
            model_dir,
            "--start",
            "1.0",
            "--end",
            "2.5",
            "--json",
        ]
    )
    assert res2.exit_code == 0, res2.output
    data2 = json.loads(res2.stdout)
    assert data2["cues"][0]["start_t"] == pytest.approx(1.1)
    assert data2["cues"][0]["end_t"] == pytest.approx(1.6)
    assert data2["meta"]["audio_seconds"] == 1.5
    call2 = factory.transcribe_calls[-1]
    assert call2["seconds"] == pytest.approx(1.5, abs=0.25)
    assert all(c["local_files_only"] is True for c in factory.init_calls)

    txt = _invoke(["transcribe", tone_video, "-w", ws, "--model", model_dir])
    assert txt.exit_code == 0, txt.output
    assert "第一句" in txt.stdout and "second" in txt.stdout
    assert "转写区间" in txt.stdout
    assert "local_files_only=True" in txt.stdout
    assert "schema_version" not in txt.stdout


def test_transcribe_chunks_long_range_with_source_offsets(
    tmp_path, tone_video, monkeypatch, isolated_model_env
):
    model_dir = _model_dir(tmp_path)

    def segments(idx, audio_meta):
        return [
            types.SimpleNamespace(start=0.1, end=0.4, text=f"第{idx + 1}块"),
        ]

    factory = FakeModelFactory(segments)
    monkeypatch.setitem(sys.modules, "faster_whisper", factory.make_module())
    monkeypatch.setattr(asr, "ASR_CHUNK_SEC", 1.0)
    ws = tmp_path / "ws"
    res = _invoke(
        [
            "transcribe",
            tone_video,
            "-w",
            ws,
            "--model",
            model_dir,
            "--start",
            "0",
            "--end",
            "3",
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["meta"]["chunks"] == 3
    assert [c["text"] for c in data["cues"]] == ["第1块", "第2块", "第3块"]
    assert [c["start_t"] for c in data["cues"]] == [
        pytest.approx(0.1),
        pytest.approx(1.1),
        pytest.approx(2.1),
    ]
    assert [c["end_t"] for c in data["cues"]] == [
        pytest.approx(0.4),
        pytest.approx(1.4),
        pytest.approx(2.4),
    ]
    assert len(factory.transcribe_calls) == 3
    for call in factory.transcribe_calls:
        assert call["exists"] is True
        assert call["rate"] == 16000 and call["channels"] == 1
        assert call["seconds"] == pytest.approx(1.0, abs=0.2)
    assert len(factory.init_calls) == 1
    assert factory.init_calls[0]["local_files_only"] is True


def test_transcribe_uses_local_cache_and_allow_download(
    tmp_path, tone_video, monkeypatch, isolated_model_env
):
    snap = (
        tmp_path
        / "hf_home"
        / "hub"
        / "models--Systran--faster-whisper-small"
        / "snapshots"
        / "rev1"
    )
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(b"fake-cache-weights")

    factory = FakeModelFactory()
    monkeypatch.setitem(sys.modules, "faster_whisper", factory.make_module())
    ws = tmp_path / "ws"
    res = _invoke(["transcribe", tone_video, "-w", ws, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["meta"]["model_requested"] == "small"
    assert data["meta"]["model_source"] == "local_cache"
    assert data["meta"]["local_files_only"] is True
    init = factory.init_calls[0]
    assert Path(init["model"]).resolve() == snap.resolve()
    assert init["local_files_only"] is True

    shutil.rmtree(tmp_path / "hf_home")
    factory2 = FakeModelFactory()
    monkeypatch.setitem(sys.modules, "faster_whisper", factory2.make_module())
    res2 = _invoke(["transcribe", tone_video, "-w", ws, "--allow-download", "--json"])
    assert res2.exit_code == 0, res2.output
    data2 = json.loads(res2.stdout)
    assert data2["meta"]["model_source"] == "download"
    assert data2["meta"]["local_files_only"] is False
    init2 = factory2.init_calls[0]
    assert init2["model"] == "small"
    assert init2["local_files_only"] is False


def test_transcribe_no_audio_and_unknown_video_are_structured_errors(
    tmp_path, monkeypatch, isolated_model_env
):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    silent = tmp_path / "silent.mp4"
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1:r=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(silent),
        ]
    )
    model_dir = _model_dir(tmp_path)
    factory = FakeModelFactory()
    monkeypatch.setitem(sys.modules, "faster_whisper", factory.make_module())
    ws = tmp_path / "ws"

    res = _invoke(["transcribe", silent, "-w", ws, "--model", model_dir, "--json"])
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    assert data["error"]["code"] == "ASR_NO_AUDIO"
    assert "跳过语音转写" in data["error"]["hint"]
    assert "Traceback" not in res.output

    res2 = _invoke(
        ["transcribe", "no-such-video", "-w", ws, "--model", model_dir, "--json"]
    )
    assert res2.exit_code == 1
    data2 = json.loads(res2.stdout)
    assert data2["error"]["code"] == "ASR_VIDEO_NOT_FOUND"
    assert "Traceback" not in res2.output
    assert factory.transcribe_calls == []
