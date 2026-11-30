"""Watch the E-P3 recipe screens on Kaggle while they train, and stop the clearly bad ones early
(user, 1 Dec: "if the run looks too bad then quit it to save time").

Every --every seconds, for each screen still running: its validation curve against the 60k
baseline's (e-p3-base, then e-p3-base-2) at equal steps, from the Kaggle logs (val_compare.py).

Stop rule, fixed on 1 Dec before any screen reported (month plan 6.1):
- from step 20k, over the last 3 common validations, behind the baseline on EVERY DINOv2 and PSNR
  score (-5 / 0 / +5 dB) by more than 0.02 DINOv2 / 0.2 dB; or
- a non-finite training loss.
A screen that is behind on only some scores, or by less, trains to 60k and is judged on the test
set. On a stop: the evidence goes to results/gen/analysis/screen_watch.log; the job is marked in
the queue (outcome set, so kaggle_queue.py --watch does not retry it; its -2 session skipped);
then the Kaggle notebook is deleted, which ends the session.

usage: screen_watch.py [--every 1800] [--dry-run]
"""
import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "gen_analysis"))
import kaggle_jobs as kj  # noqa: E402
import kaggle_queue as kq  # noqa: E402
from val_compare import curves  # noqa: E402

BASE_RUN = "dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s60k_s0"
SCREENS = {
    "e-p3-haste": "dit-S-v_cbr48_qam16_blind-5to5_repa0.5_haste40k_s60k_s0",
    "e-p3-irepa": "dit-S-v_cbr48_qam16_blind-5to5_repa0.5_irepa_s60k_s0",
    "e-p3-ln": "dit-S-v_cbr48_qam16_blind-5to5_repa0.5_ln_s60k_s0",
    "e-p3-rope": "dit-S-v_cbr48_qam16_blind-5to5_repa0.5_qkn_rope_s60k_s0",
}
MIN_STEP, LAST, THR = 20000, 3, {"dino": 0.02, "psnr": 0.2}
QUEUE = ROOT / ".kaggle_jobs" / "queue.json"
LOG = ROOT / "results" / "gen" / "analysis" / "screen_watch.log"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def note(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{now()}] {msg}\n")


def log_text(job: str) -> str:
    try:
        j = kj.load_job(job)
        return kj.kaggle("kernels", "logs", j["kernel"], token_file=kj._token(j), capture=True)
    except SystemExit:
        return ""


def losses(text: str) -> list[float]:
    out = []
    for m in re.finditer(r"STEP run=\S+ .*?\bloss=(\S+)", text.replace("\\n", "\n")):
        try:
            out.append(float(m.group(1)))
        except ValueError:
            out.append(float("nan"))
    return out


def verdict(base: dict, new: dict) -> tuple[bool, str]:
    steps = sorted(s for s in set(base) & set(new) if s >= MIN_STEP)
    if len(steps) < LAST:
        return False, f"{len(steps)} common validations from {MIN_STEP // 1000}k"
    last = steps[-LAST:]
    keys = [k for k in new[last[-1]] if re.fullmatch(r"(dino|psnr)@-?[\d.]+", k) and k in base[last[-1]]]
    gaps = {k: sum(new[s][k] - base[s][k] for s in last) / LAST for k in keys}
    behind = all(g < -THR[k.split("@")[0]] for k, g in gaps.items()) and len(gaps) == 6
    detail = ", ".join(f"{k} {g:+.3f}" for k, g in sorted(gaps.items()))
    return behind, f"steps {last[0]}-{last[-1]}: {detail}"


def mark_stopped(job: str, why: str) -> None:
    """Edit the queue right after the runner writes it (it rewrites the file every pass)."""
    m0 = QUEUE.stat().st_mtime
    t0 = time.time()
    while QUEUE.stat().st_mtime == m0 and time.time() - t0 < 900:
        time.sleep(2)
    time.sleep(3)
    q = json.loads(QUEUE.read_text(encoding="utf-8"))
    for e in q:
        if e["name"] == job:
            e["outcome"] = f"{now()}: stopped by screen_watch: {why}"
        if e["name"] == f"{job}-2" and e.get("state") is None:
            e.update(state="skipped", why=f"{now()}: {job} stopped by screen_watch")
    QUEUE.write_text(json.dumps(q, indent=1), encoding="utf-8")


def stop(job: str, why: str, dry: bool) -> None:
    note(f"STOP {job}: {why}")
    if dry:
        return
    mark_stopped(job, why)
    j = kj.load_job(job)
    kj.kaggle("kernels", "delete", j["kernel"], "-y", token_file=kj._token(j))
    note(f"deleted notebook {j['kernel']} (session ended)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--every", type=int, default=1800)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    done: set[str] = set()
    while True:
        base_text = log_text("e-p3-base") + "\n" + log_text("e-p3-base-2")
        try:
            _, base = curves(base_text, BASE_RUN)
        except SystemExit:
            base = {}
        for job, run in SCREENS.items():
            if job in done:
                continue
            s = kq.status(job)
            if s in ("complete", "error", "cancel"):
                note(f"{job} {s}")
                done.add(job)
                continue
            if s != "running":
                continue
            text = log_text(job)
            ls = losses(text)
            if ls and not math.isfinite(ls[-1]):
                stop(job, f"non-finite loss {ls[-1]}", a.dry_run)
                done.add(job)
                continue
            try:
                _, new = curves(text, run)
            except SystemExit:
                continue  # no validation yet
            bad, detail = verdict(base, new)
            note(f"{job} at {max(new) // 1000}k: {'BEHIND ON EVERY SCORE' if bad else 'keep'} ({detail})")
            if bad:
                stop(job, detail, a.dry_run)
                done.add(job)
        if len(done) == len(SCREENS):
            note("all screens finished or stopped; screen_watch exits")
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
