"""Compare warmed CPU and CUDA frame generation with a local SSTR7 catalog."""
import argparse
import copy
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from satsim import image_generator, gen_images, load_json
from satsim.util.system import host


def measure(config, device):
    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    np.random.seed(42)
    torch.manual_seed(42)
    frames = image_generator(copy.deepcopy(config), with_meta=True, num_sets=1, device=device)
    times, planes, counts = [], [], []
    for index in range(config["fpa"]["num_frames"]):
        if is_cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        frame = next(frames)
        if is_cuda:
            torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
        assert str(frame[0].device) == device
        counts.append(len(frame[12]["rr"]))
        planes.append(np.stack([host(frame[4]), host(frame[5])]))
    frames.close()
    return np.stack(planes), dict(stars=counts, median_ms=median(times[1:]), frame_ms=times,
                                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if is_cuda else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Also write noisy CUDA FITS and annotation files")
    parser.add_argument("--threads", type=int, default=torch.get_num_threads())
    parser.add_argument("--mode", choices=["fftconv2p", "epsf"], default="fftconv2p")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if not (args.catalog / "sstrc.acc").is_file():
        parser.error("Expected sstrc.acc inside --catalog")
    config = load_json(str(Path(__file__).resolve().parents[1] / "tests/config_static_sttr7_sgp4.json"))
    config["geometry"]["stars"]["path"] = str(args.catalog.resolve())
    config["sim"].update(mode=args.mode, calculate_snr=True)
    if args.mode == "epsf":
        config["sim"]["epsf"] = dict(kernel_size=15, psf_generation_size=41)
    cpu, cpu_stats = measure(config, "cpu")
    gpu, gpu_stats = measure(config, "cuda:0")
    assert cpu_stats["stars"] == gpu_stats["stars"] and min(cpu_stats["stars"]) > 0
    errors = {}
    for i, name in enumerate(("stars", "targets")):
        reference = cpu[:, i].astype(np.float64)
        actual = gpu[:, i].astype(np.float64)
        assert np.isfinite(actual).all() and reference.sum() > 0
        errors[name] = dict(relative_l2=np.linalg.norm(actual-reference)/np.linalg.norm(reference),
                            relative_flux=abs(actual.sum()/reference.sum()-1))
    print(json.dumps(dict(mode=args.mode, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                          threads=args.threads, cpu=cpu_stats, cuda=gpu_stats,
                          speedup=cpu_stats["median_ms"]/gpu_stats["median_ms"],
                          pre_noise_errors=errors), indent=2), flush=True)
    if args.output:
        print(gen_images(config, device="cuda:0", output_dir=str(args.output)))


if __name__ == "__main__":
    main()
