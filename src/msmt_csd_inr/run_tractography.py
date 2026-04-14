#!/usr/bin/env python3
"""INR-based whole-brain tractography on BIDS wmfod files.

Pipeline per subject / session / FOD variant:
  1. Train an ImageINR on the wmfod volume (skipped when checkpoint exists).
  2. Evaluate the INR on the full spatial grid → smooth SH coefficient array.
  3. Run probabilistic tractography via dipy LocalTracking.
  4. Save tractogram as .trk (StatefulTractogram, RASMM space).

Parallel tracking
-----------------
Use --n-jobs N to split seeds across N CPU workers.  The SH array is placed
in shared memory so workers read it without copying the 2+ GB buffer.

SH convention
-------------
wmfod files produced by MRtrix3 use the Tournier (tournier07) SH basis.
Dipy's ProbabilisticDirectionGetter.from_shcoeff() accepts this via
``basis_type='tournier07', legacy=True``.

Usage
-----
python run_tractography.py \\
    --bids /media/andrey/data/FaceTract/data/bids \\
    [--output-dir /path/to/out]            \\
    [--subjects sub-FacTrac001]            \\
    [--sessions EGON Holland Klinische]    \\
    [--fod-variants tournier dhollander]   \\
    [--epochs 200]                         \\
    [--seed-density 2]                     \\
    [--max-angle 30]                       \\
    [--step-size 0.5]                      \\
    [--min-length 20] [--max-length 200]   \\
    [--n-jobs 8]                           \\
    [--dry-run]
"""

import argparse
import sys
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np

INR_REPO = Path(__file__).parent
sys.path.insert(0, str(INR_REPO))
from .inr_pmf_gen import evaluate_on_grid, load_checkpoint, train_inr_on_fod

SESSIONS = ["EGON", "Holland", "Klinische"]


# ─────────────────────────────────────────────────────────────────────────────
# Job discovery
# ─────────────────────────────────────────────────────────────────────────────


def discover_jobs(
    bids_dir: Path,
    subjects: Optional[list] = None,
    sessions: Optional[list] = None,
    fod_variants: Optional[list] = None,
) -> list:
    """Return list of (sub, ses, fod_path, mask_path) for every wmfod found."""
    if sessions is None:
        sessions = SESSIONS
    if fod_variants is None:
        fod_variants = ["tournier"]

    jobs = []
    for sub_dir in sorted(bids_dir.glob("sub-*")):
        if not sub_dir.is_dir():
            continue
        sub = sub_dir.name
        if subjects and sub not in subjects:
            continue
        for ses in sessions:
            ses_dir = sub_dir / f"ses-{ses}"
            if not ses_dir.is_dir():
                continue
            dwi_dir = ses_dir / "dwi"
            if not dwi_dir.is_dir():
                continue
            mask = dwi_dir / f"{sub}_mask.nii.gz"
            if not mask.exists():
                print(f"  [warn] mask not found: {mask}")
                continue
            for variant in fod_variants:
                fod = dwi_dir / f"{sub}_wmfod_{variant}.nii.gz"
                if fod.exists():
                    jobs.append((sub, ses, fod, mask))
    return jobs


# ─────────────────────────────────────────────────────────────────────────────
# Parallel tracking helpers
# ─────────────────────────────────────────────────────────────────────────────


def _worker_track_chunk(args):
    """Worker: attach to shared SH array, track a seed chunk, return streamlines."""
    (shm_name, sh_shape, sh_dtype,
     seeds_chunk, mask, affine,
     max_angle, step_size, min_steps, max_steps,
     pmf_threshold, random_seed) = args

    from multiprocessing.shared_memory import SharedMemory

    import numpy as np
    from dipy.data import get_sphere
    from dipy.direction import ProbabilisticDirectionGetter
    from dipy.tracking.local_tracking import LocalTracking
    from dipy.tracking.stopping_criterion import BinaryStoppingCriterion
    from dipy.tracking.streamline import Streamlines

    # Attach to shared memory — zero-copy read of the SH array
    shm = SharedMemory(name=shm_name)
    sh_array = np.ndarray(sh_shape, dtype=sh_dtype, buffer=shm.buf)

    sphere = get_sphere(name="repulsion724")
    dg = ProbabilisticDirectionGetter.from_shcoeff(
        sh_array,
        max_angle=max_angle,
        sphere=sphere,
        basis_type="tournier07",
        legacy=True,
        pmf_threshold=pmf_threshold,
    )
    sc = BinaryStoppingCriterion(mask)

    raw = LocalTracking(
        dg, sc, seeds_chunk, affine,
        step_size=step_size,
        max_cross=1,
        maxlen=max_steps,
        fixedstep=True,
        return_all=False,
        random_seed=random_seed,
    )
    result = [s for s in raw if len(s) >= min_steps]
    shm.close()
    return result


def track_parallel(
    sh_array: np.ndarray,
    mask: np.ndarray,
    seeds: np.ndarray,
    affine: np.ndarray,
    *,
    max_angle: float,
    step_size: float,
    min_length: float,
    max_length: float,
    pmf_threshold: float,
    n_jobs: int,
    verbose: bool = True,
):
    """Run LocalTracking in parallel across seed chunks using shared memory.

    The SH array is placed in a shared memory block so workers read it
    without a 2+ GB copy per process.

    Returns
    -------
    streamlines : list of ndarray
    """
    import multiprocessing as mp
    from dipy.tracking.streamline import Streamlines

    min_steps = int(min_length / step_size)
    max_steps = int(max_length / step_size)

    # ── Copy SH array into shared memory ─────────────────────────────────────
    shm = SharedMemory(create=True, size=sh_array.nbytes)
    shared_view = np.ndarray(sh_array.shape, dtype=sh_array.dtype, buffer=shm.buf)
    np.copyto(shared_view, sh_array)
    del shared_view  # workers access via shm.name

    # ── Split seeds into chunks ───────────────────────────────────────────────
    chunks = np.array_split(seeds, n_jobs)
    args_list = [
        (shm.name, sh_array.shape, sh_array.dtype.str,
         chunk, mask, affine,
         max_angle, step_size, min_steps, max_steps,
         pmf_threshold, idx)  # idx used as random_seed per chunk
        for idx, chunk in enumerate(chunks)
        if len(chunk) > 0
    ]

    if verbose:
        print(f"  [track] {len(seeds):,} seeds split across {len(args_list)} workers")

    # ── Run in parallel ───────────────────────────────────────────────────────
    ctx = mp.get_context("fork")  # fork: workers inherit process state, no re-import
    with ctx.Pool(processes=n_jobs) as pool:
        results = pool.map(_worker_track_chunk, args_list)

    shm.close()
    shm.unlink()

    # ── Merge ─────────────────────────────────────────────────────────────────
    all_streamlines = [s for chunk_result in results for s in chunk_result]
    return all_streamlines


# ─────────────────────────────────────────────────────────────────────────────
# Single-job tractography
# ─────────────────────────────────────────────────────────────────────────────


def run_job(
    sub: str,
    ses: str,
    fod_path: Path,
    mask_path: Path,
    output_dir: Path,
    *,
    epochs: int,
    seed_density: int,
    max_angle: float,
    step_size: float,
    min_length: float,
    max_length: float,
    pmf_threshold: float,
    device: Optional[str],
    skip_training: bool,
    n_jobs: int,
    verbose: bool,
) -> Path:
    """Run one tractography job. Returns path to saved tractogram."""
    import torch
    from dipy.io.stateful_tractogram import Space, StatefulTractogram
    from dipy.io.streamline import save_tractogram
    from dipy.tracking.streamline import Streamlines
    from dipy.tracking.utils import seeds_from_mask

    stem = fod_path.name.replace(".nii.gz", "")

    job_dir = output_dir / sub / f"ses-{ses}"
    job_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = job_dir / f"{stem}_inr.pt"
    tract_path = job_dir / f"{stem}_inr_tractogram.trk"

    if tract_path.exists():
        print(f"  [skip] tractogram already exists: {tract_path.name}")
        return tract_path

    # ── 1. Train INR (or load existing checkpoint) ────────────────────────────
    if ckpt_path.exists():
        print(f"  [load] checkpoint: {ckpt_path.name}")
    else:
        if skip_training:
            raise FileNotFoundError(f"No checkpoint found: {ckpt_path}")
        print(f"  [train] {stem}  ({epochs} epochs) …")
        t0 = time.time()
        train_inr_on_fod(
            fod_path=fod_path,
            output_dir=job_dir,
            checkpoint_name=ckpt_path.name,
            epochs=epochs,
            device=device,
        )
        print(f"  [train] finished in {(time.time()-t0)/60:.1f} min")

    model, ckpt, dev = load_checkpoint(ckpt_path, device)
    spatial_shape = tuple(ckpt["image_shape"][:3])  # (X, Y, Z)

    # ── 2. Evaluate INR on full spatial grid ──────────────────────────────────
    print(f"  [eval]  INR on {spatial_shape} grid …")
    t0 = time.time()
    sh_array = evaluate_on_grid(model, spatial_shape, dev, verbose=verbose)
    print(f"  [eval]  done in {time.time()-t0:.1f}s  shape={sh_array.shape}")

    # Free GPU before CPU-bound tracking
    del model
    if "cuda" in dev:
        torch.cuda.empty_cache()

    # ── 3. Load reference image and mask ──────────────────────────────────────
    fod_img = nib.load(fod_path)
    affine = fod_img.affine
    mask_data = np.asarray(nib.load(mask_path).dataobj, dtype=bool)

    # ── 4. Build seed mask: FA > 0.2 within brain mask (WM seeding) ──────────
    # The brain mask is too large for whole-brain seeding at density≥1.
    # FA files are co-registered to DWI space and provide a reliable WM proxy.
    fa_path = mask_path.parent / mask_path.name.replace("_mask", "_FA")
    if fa_path.exists():
        fa_data = np.asarray(nib.load(fa_path).dataobj)
        seed_mask = (fa_data > 0.2) & mask_data
        print(f"  [seed]  WM seed mask from FA>0.2: {seed_mask.sum():,} voxels")
    else:
        print(f"  [seed]  FA not found, using full brain mask for seeding")
        seed_mask = mask_data

    seeds = seeds_from_mask(seed_mask, affine, density=seed_density)
    print(f"  [track] {len(seeds):,} seeds  (density={seed_density})")

    # ── 5. Track ──────────────────────────────────────────────────────────────
    print(f"  [track] max_angle={max_angle}°  step={step_size}mm  "
          f"length=[{min_length}, {max_length}]mm  n_jobs={n_jobs} …")
    t0 = time.time()

    if n_jobs > 1:
        streamlines = track_parallel(
            sh_array, mask_data, seeds, affine,
            max_angle=max_angle,
            step_size=step_size,
            min_length=min_length,
            max_length=max_length,
            pmf_threshold=pmf_threshold,
            n_jobs=n_jobs,
            verbose=verbose,
        )
    else:
        from dipy.data import get_sphere
        from dipy.direction import ProbabilisticDirectionGetter
        from dipy.tracking.local_tracking import LocalTracking
        from dipy.tracking.stopping_criterion import BinaryStoppingCriterion

        sphere = get_sphere(name="repulsion724")
        dg = ProbabilisticDirectionGetter.from_shcoeff(
            sh_array,
            max_angle=max_angle,
            sphere=sphere,
            basis_type="tournier07",
            legacy=True,
            pmf_threshold=pmf_threshold,
        )
        sc = BinaryStoppingCriterion(mask_data)
        min_steps = int(min_length / step_size)
        max_steps = int(max_length / step_size)
        raw = LocalTracking(
            dg, sc, seeds, affine,
            step_size=step_size,
            max_cross=1,
            maxlen=max_steps,
            fixedstep=True,
            return_all=False,
        )
        streamlines = [s for s in raw if len(s) >= min_steps]

    print(f"  [track] {len(streamlines):,} streamlines  "
          f"in {time.time()-t0:.1f}s")

    # ── 6. Save tractogram ────────────────────────────────────────────────────
    sft = StatefulTractogram(Streamlines(streamlines), fod_img, Space.RASMM)
    save_tractogram(sft, str(tract_path), bbox_valid_check=False)
    print(f"  [save]  {tract_path}")
    return tract_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--bids", required=True, type=Path,
                   help="Path to the BIDS root directory.")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Output root. Default: {bids}/derivatives/inr_tractography")
    p.add_argument("--subjects", nargs="+", default=None, metavar="SUB",
                   help="Process only these subjects (e.g. sub-FacTrac001).")
    p.add_argument("--sessions", nargs="+", default=None,
                   choices=SESSIONS, metavar="SES",
                   help="Process only these sessions. Default: all three.")
    p.add_argument("--fod-variants", nargs="+", default=["tournier"],
                   metavar="VARIANT",
                   help="wmfod variant suffixes to process "
                        "(tournier / dhollander). Default: tournier")

    g_train = p.add_argument_group("INR training")
    g_train.add_argument("--epochs", type=int, default=200,
                         help="Training epochs per FOD volume. Default: 200")
    g_train.add_argument("--skip-training", action="store_true",
                         help="Raise an error if a checkpoint is missing "
                              "instead of training.")
    g_train.add_argument("--device", default=None,
                         help="PyTorch device (auto-detected when omitted).")

    g_track = p.add_argument_group("tractography")
    g_track.add_argument("--seed-density", type=int, default=2,
                         help="Seeds per voxel dimension in WM mask "
                              "(2 → 8 seeds/voxel). Default: 2")
    g_track.add_argument("--max-angle", type=float, default=30.0,
                         help="Max turning angle per step in degrees. Default: 30")
    g_track.add_argument("--step-size", type=float, default=0.5,
                         help="Step size in mm. Default: 0.5")
    g_track.add_argument("--min-length", type=float, default=20.0,
                         help="Minimum streamline length in mm. Default: 20")
    g_track.add_argument("--max-length", type=float, default=200.0,
                         help="Maximum streamline length in mm. Default: 200")
    g_track.add_argument("--pmf-threshold", type=float, default=0.1,
                         help="PMF directions below this are discarded. "
                              "Default: 0.1")
    g_track.add_argument("--n-jobs", type=int, default=1,
                         help="CPU workers for parallel tracking. Seeds are "
                              "split across workers; SH array is in shared "
                              "memory (no copy). Default: 1")

    p.add_argument("--dry-run", action="store_true",
                   help="List jobs without running them.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-batch progress bars.")
    return p


def main():
    args = build_parser().parse_args()

    bids = args.bids.resolve()
    if not bids.is_dir():
        sys.exit(f"BIDS directory not found: {bids}")

    out_dir = (
        args.output_dir or bids / "derivatives" / "inr_tractography"
    ).resolve()

    jobs = discover_jobs(bids, args.subjects, args.sessions, args.fod_variants)
    print(f"Found {len(jobs)} job(s)")
    print(f"Output : {out_dir}")

    if args.dry_run:
        print()
        for sub, ses, fod, mask in jobs:
            print(f"  {sub}  ses-{ses}  {fod.name}")
        return

    errors = []
    for i, (sub, ses, fod, mask) in enumerate(jobs, 1):
        print(f"\n[{i}/{len(jobs)}] {sub}  ses-{ses}  {fod.name}")
        t_job = time.time()
        try:
            run_job(
                sub, ses, fod, mask, out_dir,
                epochs=args.epochs,
                seed_density=args.seed_density,
                max_angle=args.max_angle,
                step_size=args.step_size,
                min_length=args.min_length,
                max_length=args.max_length,
                pmf_threshold=args.pmf_threshold,
                device=args.device,
                skip_training=args.skip_training,
                n_jobs=args.n_jobs,
                verbose=not args.quiet,
            )
            print(f"  [done] {(time.time()-t_job)/60:.1f} min total")
        except Exception as exc:
            msg = f"{sub} ses-{ses} {fod.name}: {exc}"
            print(f"  [ERROR] {msg}")
            errors.append(msg)

    print(f"\n{'─'*60}")
    print(f"Completed {len(jobs)-len(errors)}/{len(jobs)} jobs")
    if errors:
        print(f"\nFailed jobs ({len(errors)}):")
        for e in errors:
            print(f"  {e}")


if __name__ == "__main__":
    main()
