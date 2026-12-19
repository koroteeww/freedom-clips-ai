from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import dub_video
from freedom_clips.dubbing.project import DubProject, parse_time
from freedom_clips.ffmpeg import probe_media

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """12 s at 25 fps. The picture's brightness and the tone both change at 5.00 s."""
    path = tmp_path_factory.mktemp("video") / "Фильм.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=black:s=160x90:r=25:d=5",
            "-f", "lavfi", "-i", "color=white:s=160x90:r=25:d=7",
            "-f", "lavfi", "-i", "aevalsrc='if(gte(t,5),0.5*sin(2*PI*440*t),0)':s=48000:d=12",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-g", "250", "-c:a", "aac", str(path),
        ],
        check=True,
    )
    return path


def stream(path: Path, kind: str) -> dict:
    return next(s for s in probe_media(path)["streams"] if s["codec_type"] == kind)


@pytest.mark.parametrize(
    "text, seconds",
    [("51:00", 3060.0), ("54:00", 3240.0), ("1:02:03.5", 3723.5), ("90", 90.0), ("0", 0.0)],
)
def test_parse_time(text: str, seconds: float):
    assert parse_time(text) == seconds


@pytest.mark.parametrize("text", ["", "abc", "1:2:3:4", "-5", "10:75"])
def test_parse_time_rejects_nonsense(text: str):
    with pytest.raises(ValueError, match="time"):
        parse_time(text)


@needs_ffmpeg
def test_cut_is_frame_accurate_and_keeps_its_place_in_the_source(video: Path, tmp_path: Path):
    project = DubProject.open(video, start=4.0, end=8.0, root=tmp_path)
    part = project.part()
    assert project.offset == 4.0
    assert float(stream(part, "video")["duration"]) == pytest.approx(4.0, abs=0.041)
    assert float(stream(part, "audio")["duration"]) == pytest.approx(4.0, abs=0.041)
    # The change at 5.00 s of the source must be at 1.00 s of the part: frame 24 black, frame 25 white.
    frames = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(part), "-vf", "scale=1:1,format=gray", "-f", "rawvideo", "-"],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    assert frames[24] < 40 < 200 < frames[25]


@needs_ffmpeg
@pytest.mark.parametrize("start, end", [(8.0, 4.0), (5.0, 5.0), (4.0, 99.0), (99.0, None)])
def test_impossible_range_stops_before_writing(video: Path, tmp_path: Path, start: float, end: float | None):
    root = tmp_path / "runs"
    with pytest.raises(ValueError, match="12"):
        DubProject.open(video, start=start, end=end, root=root)
    assert not root.exists()


@needs_ffmpeg
def test_whole_video_is_used_without_a_copy(video: Path, tmp_path: Path):
    project = DubProject.open(video, root=tmp_path)
    assert project.part() == video
    assert project.offset == 0.0


@needs_ffmpeg
def test_video_without_sound_is_refused(tmp_path: Path):
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x90:r=25:d=2", str(silent)], check=True
    )
    with pytest.raises(ValueError, match="sound"):
        DubProject.open(silent, root=tmp_path / "runs")


@needs_ffmpeg
def test_interrupted_cut_is_not_taken_for_a_finished_one(video: Path, tmp_path: Path, monkeypatch):
    from freedom_clips.dubbing import project as module

    real_run = module.run

    def interrupted(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"half a file")
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "run", interrupted)
    project = DubProject.open(video, start=4.0, end=8.0, root=tmp_path)
    with pytest.raises(KeyboardInterrupt):
        project.part()
    monkeypatch.setattr(module, "run", real_run)
    again = DubProject.open(video, start=4.0, end=8.0, root=tmp_path)
    assert float(stream(again.part(), "video")["duration"]) == pytest.approx(4.0, abs=0.041)


@needs_ffmpeg
def test_result_survives_edits_and_is_dropped_only_when_its_input_changes(video: Path, tmp_path: Path):
    project = DubProject.open(video, start=4.0, end=8.0, root=tmp_path)
    project.save("lines.json", {"model": "medium"}, [{"text": "Дивляюсь"}])
    project.save("cast.json", {"detector": "a"}, ["she"])

    path = project.folder / "lines.json"
    path.write_text(path.read_text(encoding="utf-8").replace("Дивляюсь", "Являюсь"), encoding="utf-8")

    reopened = DubProject.open(video, start=4.0, end=8.0, root=tmp_path)
    assert reopened.load("lines.json", {"model": "medium"}) == [{"text": "Являюсь"}]
    assert reopened.load("lines.json", {"model": "large"}) is None
    assert reopened.load("cast.json", {"detector": "a"}) == ["she"]
    assert reopened.load("missing.json", {}) is None


@needs_ffmpeg
def test_replaced_source_video_drops_old_results(video: Path, tmp_path: Path):
    copy = tmp_path / "film.mp4"
    shutil.copy2(video, copy)
    first = DubProject.open(copy, start=4.0, end=8.0, root=tmp_path / "runs")
    first.part()
    first.save("lines.json", {}, ["old"])
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-af", "volume=0.5", "-c:v", "copy", str(copy)], check=True
    )
    second = DubProject.open(copy, start=4.0, end=8.0, root=tmp_path / "runs")
    assert second.folder == first.folder
    assert second.load("lines.json", {}) is None
    before = second.folder.joinpath("part.mp4").read_bytes()
    assert second.part().read_bytes() != before


@needs_ffmpeg
def test_prepare_command_reports_progress_and_json(video: Path, tmp_path: Path, capsys, monkeypatch):
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(key, "")
    args = ["prepare", "--video", str(video), "--start", "0:04", "--end", "0:08", "--runs", str(tmp_path)]
    assert dub_video.main(args) == 0
    out = capsys.readouterr().out
    assert "[prepare 1/1]" in out
    summary = json.loads(out[out.index("{"):])
    assert summary["offset"] == 4.0
    assert summary["duration"] == 4.0
    assert Path(summary["part"]).is_file()
    assert "[prepare 1/1]" in (Path(summary["folder"]) / "run.log").read_text(encoding="utf-8")

    part = Path(summary["part"])
    first_cut = part.stat().st_mtime_ns
    assert dub_video.main(args) == 0
    assert "cut made earlier" in capsys.readouterr().out
    assert part.stat().st_mtime_ns == first_cut


@needs_ffmpeg
def test_prepare_command_explains_a_wrong_range_without_a_traceback(video: Path, tmp_path: Path, capsys):
    assert dub_video.main(["prepare", "--video", str(video), "--start", "8", "--end", "4", "--runs", str(tmp_path)]) == 2
    assert "end" in capsys.readouterr().err
