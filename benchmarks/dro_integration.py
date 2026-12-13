"""End-to-end smoke test for DRO using a private copy of frozen camera inputs."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

dro = Path.home() / "Desktop/DRO-V1.0.40"
script = dro / "Assets/StreamingAssets/SatSim/exposure.py"
history = Path.home() / "AppData/LocalLow/NoloVR/DRO/SatSim"
out = Path(__file__).resolve().parents[1] / ".test_output/dro-run"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def launch(folder, device, workers, *args):
    return subprocess.Popen([sys.executable, "-I", "-B", "-u", "-X", "utf8", str(script), *args],
                            cwd=folder, stdin=subprocess.PIPE, env=dict(os.environ,
                            DRO_SATSIM_HOME=str(dro / 'SatSimRuntime'), DRO_SATSIM_DEVICE=device,
                            DRO_SATSIM_WORKERS=str(workers)))


def record_path(folder, i, name, flat):
    if flat:
        return folder / "Records" / f"{i:08d}.{name}"
    return folder / f"{i:08d}" / name


def submit(folder, i, source, invalid=False, flat=False):
    target = record_path(folder, i, "camera.json", flat)
    job = target.parent
    job.mkdir(exist_ok=True)
    frame = read(source / "camera.json")
    if invalid:
        frame["height"] = 0
    tmp = job / "camera.tmp"
    tmp.write_text(json.dumps(frame), encoding="utf-8")
    tmp.replace(target)


def finish(proc):
    proc.stdin.close()
    assert proc.wait(timeout=240) == 0


def check(folder, device, workers, flat=False):
    def record(i, name="result.json"):
        return record_path(folder, i, name, flat)

    args = ("--sequence", "--flat") if flat else ("--sequence",)
    short, = history.glob("Series-20261212-192209-*")
    long, = history.glob("Series-20261212-182156-*")
    paths = [long / "00000001", short / "00000002", short / "00000003", long / "00000002"]
    folder.mkdir()
    proc = launch(folder, device, workers, *args)
    for i, src in enumerate(paths, 1):
        submit(folder, i, src, flat=flat)
    deadline = time.monotonic() + 90
    while not record(1).exists():
        if proc.poll() is not None or time.monotonic() >= deadline:
            finish(proc)
            raise RuntimeError("No first frame while Unity is still submitting")
        time.sleep(.05)
    submit(folder, 5, paths[0], invalid=True, flat=flat)
    finish(proc)
    progress = read(folder / "progress.json")
    print(folder, progress, flush=True)
    assert (progress["completed"], progress["failed"]) == (4, 1)
    assert record(5, "error.txt").is_file()
    pids = set()
    for i, src in enumerate(paths, 1):
        job = record(i).parent
        result = read(record(i))
        pids.add(result["pid"])
        assert result["device"] == device
        assert result["annotated_stars"] == read(src / "result.json")["annotated_stars"]
        assert hashlib.sha256((job / result["fits"]).read_bytes()).hexdigest() == result["sha256"]
    print("render PIDs", pids, flush=True)
    if workers > 1:
        assert len(pids) > 1
    stamp = record(1).stat().st_mtime_ns
    submit(folder, 5, paths[0], flat=flat)
    finish(launch(folder, device, workers, *args))
    assert record(1).stat().st_mtime_ns == stamp
    assert not record(5, "error.txt").exists()
    assert read(folder/"progress.json")["completed"] == 5
    from astropy.io import fits
    import numpy as np
    if flat:
        assert not any(d.is_dir() and d.name.isdigit() for d in folder.iterdir())
        assert not any(folder.glob("*.jpg"))
        previews = folder / "AnnotatedImages"
        assert sorted(j.name for j in previews.glob("*.jpg")) == [f"{i:08d}.jpg" for i in range(1, 6)]
        for i in range(1, 6):
            result = read(record(i))
            assert result["sequenceFrame"] == i
            assert (record(i).parent / result["jpeg"]).samefile(previews / f"{i:08d}.jpg")
            assert read(record(i).parent / result["annotations"])["data"]["file"]["filename"] == f"{i:08d}.fits"

    def data(i):
        return fits.getdata(record(i).parent / read(record(i))["fits"])
    assert data(1).shape == (512, 512) and data(2).shape == (96, 128)
    if device == "cpu":
        assert np.array_equal(data(1), data(5))
    print("PASS", device, workers, flush=True)


def benchmark(root, device, workers, count=12):
    folder = root / (device.split(":")[0] + str(workers))
    folder.mkdir()
    series, = history.glob("Series-20261212-182156-*")
    def wait_for(number):
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(folder)
            try:
                progress = read(folder / "progress.json")
            except (FileNotFoundError, PermissionError):
                progress = {}
            if progress.get("failed"):
                raise RuntimeError(progress)
            if progress.get("completed") == number:
                return
            time.sleep(.02)
        raise TimeoutError(folder)

    start = time.monotonic()
    proc = launch(folder, device, workers, "--sequence")
    try:
        for i in range(1, 5):
            submit(folder, i, series / f"{i:08d}")
        wait_for(4)
        warmed = time.monotonic()
        for i in range(1, count + 1):
            submit(folder, 4 + i, series / f"{i:08d}")
        wait_for(4 + count)
        end = time.monotonic()
    finally:
        finish(proc)
    info = [read(folder/f"{i:08d}/result.json") for i in range(5, count + 5)]
    assert all(r["device"] == device and not r["annotated_stars"] for r in info)
    assert len({r["pid"] for r in info}) == workers
    result = dict(device=device, workers=workers, frames=count, startup_and_four_s=warmed-start,
                  elapsed_s=end-warmed, fps=count/(end-warmed))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=out))
    print(root, flush=True)
    if "--benchmark" in sys.argv:
        results = []
        for device in ("cpu", "cuda:0"):
            for workers in (1, 2):
                results.append(benchmark(root, device, workers))
                (root/"timings.json").write_text(json.dumps(results, indent=2))
    else:
        flat = "--flat" in sys.argv
        check(root/"cpu", "cpu", 2, flat)
        check(root/"cuda", "cuda:0", 1, flat)
