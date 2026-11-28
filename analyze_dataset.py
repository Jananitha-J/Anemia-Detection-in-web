from __future__ import annotations

import argparse
import hashlib
import re
import statistics as stats
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# CONFIG  (edit only if your paths change)
# --------------------------------------------------------------------------
BASE_DIR    = Path(r"C:\Users\CRESCENT DEV\Desktop\Anemia-Detection")
DATASET_DIR = BASE_DIR / "dataset"
REPORT_DIR  = BASE_DIR / "reports"

REGION_DIRS = {
    "Fingernails": DATASET_DIR / "Fingernails",
    "Palm":        DATASET_DIR / "Palm",
    "Eyes":        DATASET_DIR / "Eyes",
}

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".jpe", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".jfif", ".heic", ".heif",
}

LABEL_HINTS = {
    "anemia", "anaemia", "anemic", "anaemic",
    "normal", "healthy", "nonanemia", "nonanemic",
    "noanemia", "no", "yes", "positive", "negative",
    "0", "1", "true", "false",
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def norm_stem(s: str) -> str:
    """Lowercase, alnum-only stem – used for fuzzy cross-region matching."""
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def safe_stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "n":    len(values),
        "min":  min(values),
        "max":  max(values),
        "mean": stats.mean(values),
        "med":  stats.median(values),
    }


def fmt_stats(d, unit=""):
    if not d:
        return "n/a"
    return (f"min={d['min']}{unit}  max={d['max']}{unit}  "
            f"mean={d['mean']:.1f}{unit}  median={d['med']}{unit}")


def write_txt(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(x) for x in lines) + "\n", encoding="utf-8")


def hr(title: str, ch: str = "=", width: int = 78) -> str:
    return f"\n{ch * width}\n{title}\n{ch * width}"


# --------------------------------------------------------------------------
# Image inspection
# --------------------------------------------------------------------------
def inspect_image(path: Path, want_phash: bool = False) -> dict:
    """Return dict: readable, w, h, ch, dtype, err, phash."""
    info = {"readable": False, "w": None, "h": None, "ch": None,
            "dtype": None, "err": None, "phash": None}

    # 1) Pillow verify (cheap corruption check)
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
    except Exception as e:
        info["err"] = f"PIL: {e!r}"

    # 2) OpenCV decode (actual usability check)
    try:
        import cv2
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            info["err"] = (info["err"] or "") + " | cv2: imread returned None"
            return info
        if img.ndim == 2:
            info["h"], info["w"], info["ch"] = img.shape[0], img.shape[1], 1
        else:
            info["h"], info["w"], info["ch"] = img.shape
        info["dtype"] = str(img.dtype)
        info["readable"] = True
    except Exception as e:
        info["err"] = (info["err"] or "") + f" | cv2: {e!r}"

    # 3) Optional perceptual hash
    if want_phash and info["readable"]:
        try:
            import imagehash
            from PIL import Image
            with Image.open(path) as im:
                info["phash"] = str(imagehash.phash(im))
        except Exception:
            pass

    return info


# --------------------------------------------------------------------------
# Scanning
# --------------------------------------------------------------------------
def iter_images(root: Path):
    if not root.exists():
        return
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def candidate_keys(parts, stem: str) -> dict:
    """
    Patient-ID candidates derived from filenames / folders.
    'parts' is the relative path parts tuple (filename last).
    """
    keys = {
        "stem":      stem,
        "norm_stem": norm_stem(stem),
    }
    parent = parts[-2] if len(parts) >= 2 else None
    if parent is not None:
        keys["parent"]      = parent
        keys["norm_parent"] = norm_stem(parent)
    return keys


def scan_region(region: str, root: Path, args) -> list:
    recs = []
    files = list(iter_images(root))
    n = len(files)
    if n == 0:
        return recs
    print(f"[scan] {region:<12} {root}  ({n} images)")
    t0 = time.time()
    for i, p in enumerate(files, 1):
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        rel = p.relative_to(root)
        parts = rel.parts

        md5 = None if args.no_hash else md5_of(p)
        info = ({"readable": None, "w": None, "h": None, "ch": None,
                 "dtype": None, "err": None, "phash": None}
                if args.no_inspect else inspect_image(p, want_phash=args.phash))

        recs.append({
            "region": region,
            "path":   p,
            "rel":    str(rel),
            "parts":  parts,
            "stem":   p.stem,
            "size":   size,
            "md5":    md5,
            "info":   info,
            "keys":   candidate_keys(parts, p.stem),
        })
        if not args.quiet and i % 200 == 0:
            print(f"         {i}/{n}  ({time.time()-t0:.1f}s)")
    return recs


# --------------------------------------------------------------------------
# Report builders
# --------------------------------------------------------------------------
def build_region_report(region: str, root: Path, recs: list) -> list:
    L = []
    L.append(f"REGION: {region}")
    L.append(f"Root  : {root}")
    L.append(f"Images: {len(recs)}")
    if not recs:
        L.append("(no images found)")
        return L

    # size
    sizes = [r["size"] for r in recs]
    L.append(f"Total size: {human(sum(sizes))}")
    L.append(f"File size : {fmt_stats(safe_stats(sizes), ' B')}")

    # extensions
    L.append(hr("Extensions", "-"))
    ext_c = Counter(r["path"].suffix.lower() for r in recs)
    for ext, c in ext_c.most_common():
        L.append(f"  {ext or '(none)':<8} {c:>7}  ({c/len(recs)*100:5.1f}%)")

    # top-level bucket  (Indian / Italy for Eyes, else single bucket)
    L.append(hr("Top-level buckets", "-"))
    bucket_c = Counter((r["parts"][0] if len(r["parts"]) > 1 else "(root)")
                       for r in recs)
    for b, c in bucket_c.most_common():
        L.append(f"  {b:<20} {c:>7}")

    # depth
    L.append(hr("Directory depth distribution", "-"))
    depth_c = Counter(len(r["parts"]) for r in recs)
    for d, c in sorted(depth_c.items()):
        L.append(f"  depth={d:<3} {c:>7}")

    # dimensions
    dims = [(r["info"]["w"], r["info"]["h"]) for r in recs
            if r["info"] and r["info"].get("readable")]
    if dims:
        L.append(hr("Image dimensions (readable only)", "-"))
        L.append(f"  widths  : {fmt_stats(safe_stats([w for w, _ in dims]), 'px')}")
        L.append(f"  heights : {fmt_stats(safe_stats([h for _, h in dims]), 'px')}")
        L.append("  Most common (W x H):")
        for wh, c in Counter(dims).most_common(10):
            L.append(f"    {wh[0]:>5} x {wh[1]:<5}  {c:>6}")

        L.append(hr("Channels", "-"))
        for ch, c in Counter(r["info"]["ch"] for r in recs
                             if r["info"] and r["info"].get("readable")).most_common():
            L.append(f"  {ch} channel(s): {c}")

    # corruption
    bad = [r for r in recs if r["info"] and r["info"].get("readable") is False]
    L.append(hr("Unreadable images", "-"))
    L.append(f"  Count: {len(bad)}   (full list in 05_CORRUPTED_OR_UNREADABLE.txt)")

    # duplicates within region
    if not any(r["md5"] is None for r in recs):
        by_md5 = defaultdict(list)
        for r in recs:
            by_md5[r["md5"]].append(r["rel"])
        groups = {k: v for k, v in by_md5.items() if len(v) > 1}
        extra = sum(len(v) - 1 for v in groups.values())
        L.append(hr("Duplicate hashes (within region)", "-"))
        L.append(f"  Duplicate groups : {len(groups)}")
        L.append(f"  Redundant files  : {extra}")

    # top stems
    L.append(hr("Top 20 most common file stems", "-"))
    for s, c in Counter(r["stem"] for r in recs).most_common(20):
        L.append(f"  {s[:60]:<60} {c}")

    # label-like folder names
    L.append(hr("Label-like folder names detected", "-"))
    labelish = Counter()
    for r in recs:
        for part in r["parts"][:-1]:
            if part.lower() in LABEL_HINTS:
                labelish[part] += 1
    if labelish:
        for name, c in labelish.most_common():
            L.append(f"  {name:<20} {c}")
    else:
        L.append("  (none – labels must come from an external metadata/CSV file)")

    return L


def build_duplicates_report(regions: dict) -> list:
    L = []
    all_recs = []
    for region, payload in regions.items():
        all_recs.extend(payload["records"])

    hashes_ok = all(r["md5"] is not None for r in all_recs)
    if not hashes_ok:
        L.append("MD5 hashing was disabled (--no-hash). Re-run without the flag.")
        return L

    by_md5 = defaultdict(list)
    for r in all_recs:
        by_md5[r["md5"]].append(r)

    dup_groups = {k: v for k, v in by_md5.items() if len(v) > 1}

    # within-region
    L.append(hr("DUPLICATES WITHIN EACH REGION", "-"))
    for region in REGIONS_ORDER:
        sub = defaultdict(list)
        for r in regions[region]["records"]:
            if r["md5"]:
                sub[r["md5"]].append(r)
        g = {k: v for k, v in sub.items() if len(v) > 1}
        extra = sum(len(v) - 1 for v in g.values())
        L.append(f"  {region:<12} groups={len(g):<5} redundant_files={extra}")

    # cross-region
    L.append(hr("CROSS-REGION DUPLICATES (same bytes in ≥2 regions)", "-"))
    cross = {k: v for k, v in dup_groups.items()
             if len({r["region"] for r in v}) > 1}
    L.append(f"  Cross-region duplicate groups: {len(cross)}")
    for k, v in list(cross.items())[:50]:
        L.append(f"  md5={k[:10]}…")
        for r in v:
            L.append(f"      [{r['region']}] {r['rel']}")
    if len(cross) > 50:
        L.append(f"  ... {len(cross)-50} more groups truncated")

    # full within-region group listing (first 100)
    L.append(hr("DUPLICATE GROUPS (first 100)", "-"))
    for i, (k, v) in enumerate(dup_groups.items(), 1):
        if i > 100:
            L.append(f"  ... {len(dup_groups)-100} more groups truncated")
            break
        L.append(f"  [{i}] md5={k[:10]}…  n={len(v)}")
        for r in v:
            L.append(f"       [{r['region']}] {r['rel']}")
    return L


def build_corrupted_report(regions: dict) -> list:
    L = []
    total = 0
    for region, payload in regions.items():
        bad = [r for r in payload["records"]
               if r["info"] and r["info"].get("readable") is False]
        if not bad:
            continue
        L.append(hr(f"{region}  ({len(bad)} unreadable)", "-"))
        for r in bad:
            L.append(f"  {r['rel']}")
            L.append(f"      reason: {r['info'].get('err')}")
        total += len(bad)
    if total == 0:
        L.append("No unreadable images detected.")
    else:
        L.insert(0, f"TOTAL unreadable images: {total}")
    return L


def build_cross_region_matching_report(regions: dict) -> list:
    """
    Reports candidate matches across the three regions using three key schemes.
    This directly answers: 'how many genuine tri-modal patients exist?'
    """
    L = []
    keys_to_try = [
        ("exact filename stem",        "stem"),
        ("normalised filename stem",   "norm_stem"),
        ("parent folder (normalised)", "norm_parent"),
    ]

    for label, key in keys_to_try:
        L.append(hr(f"KEY SCHEME: {label}", "-"))
        sets = {}
        for region in REGIONS_ORDER:
            s = set()
            for r in regions[region]["records"]:
                v = r["keys"].get(key)
                if v:
                    s.add(v)
            sets[region] = s

        for region in REGIONS_ORDER:
            L.append(f"  unique {region:<12}: {len(sets[region])}")

        e, pa, ey = sets["Fingernails"], sets["Palm"], sets["Eyes"]
        L.append(f"  Eye ∩ Palm            : {len(ey & pa)}")
        L.append(f"  Eye ∩ Fingernail      : {len(ey & e)}")
        L.append(f"  Palm ∩ Fingernail     : {len(pa & e)}")
        L.append(f"  *** TRI-MODAL MATCHES : {len(ey & pa & e)} ***")

        tri = sorted(ey & pa & e)[:30]
        if tri:
            L.append("  sample tri-modal keys:")
            for k in tri:
                L.append(f"      {k}")

    L.append(hr("HOW TO READ THIS", "-"))
    L.append("  • If TRI-MODAL MATCHES is 0 or very small, the three Kaggle")
    L.append("    datasets cannot be honestly fused per patient.")
    L.append("  • In that case adopt one of these documented fallbacks:")
    L.append("      1) Train one model per region, then late-fuse probabilities")
    L.append("         at inference using a fixed or learned weighting.")
    L.append("      2) Train only on the region with labels, and treat the")
    L.append("         other two as auxiliary / out of scope.")
    L.append("      3) Restrict the study to two-region fusion that DOES match.")
    L.append("  • Do NOT invent shared patient IDs – that breaks your own")
    L.append("    abstract's data-integrity claim.")
    return L


def build_warnings_report(regions: dict, warnings: list) -> list:
    L = []
    if warnings:
        L.append(hr("COLLECTED WARNINGS", "-"))
        L.extend(f"  {w}" for w in warnings)

    L.append(hr("AUTOMATIC CHECKS", "-"))
    counts = {r: len(regions[r]["records"]) for r in REGIONS_ORDER}
    L.append(f"  Region image counts: {counts}")

    for r in REGIONS_ORDER:
        if counts[r] == 0:
            L.append(f"  [EMPTY] {r}: 0 images – path wrong or folder empty?")

    if counts.get("Fingernails") and counts.get("Palm") and counts.get("Eyes"):
        mn, mx = min(counts.values()), max(counts.values())
        if mx > 5 * mn:
            L.append("  [IMBALANCE] Region counts differ by >5x – "
                     "fusion may be dominated by the larger region.")

    # Eyes-specific check
    eyes = regions["Eyes"]["records"]
    if eyes:
        buckets = Counter(r["parts"][0] for r in eyes if len(r["parts"]) > 1)
        L.append(f"  Eyes subsets detected: {dict(buckets)}")
        if len(buckets) > 1:
            L.append("  [NOTE] Multiple country subsets in Eyes "
                     "(e.g. Indian vs Italy). Verify that label definitions "
                     "are identical, otherwise analyse per-subset.")

        numeric_folders = sum(
            1 for r in eyes
            if len(r["parts"]) >= 3 and r["parts"][-2].isdigit()
        )
        if numeric_folders:
            L.append(f"  [NOTE] {numeric_folders} Eye images sit inside "
                     "numeric folders (likely patient IDs). No label names "
                     "detected – labels must come from a metadata file.")

        depths = Counter(len(r["parts"]) for r in eyes)
        L.append(f"  Eyes path-depth histogram: {dict(sorted(depths.items()))}")

    # Fingernails / Palm label check
    for r in ("Fingernails", "Palm"):
        recs = regions[r]["records"]
        if not recs:
            continue
        subdirs = {p.parts[-2] for p in
                   [Path(x["rel"]) for x in recs] if len(p.parts) >= 2}
        labelish = {d for d in subdirs if d.lower() in LABEL_HINTS}
        L.append(f"  {r}: sub-folders={len(subdirs)}, "
                 f"label-like sub-folders={sorted(labelish) if labelish else 'none'}")
        if not labelish:
            L.append(f"  [NOTE] {r} has no label-looking folder names – "
                     "labels must come from an external metadata/CSV file.")

    L.append(hr("RECOMMENDED NEXT STEPS", "-"))
    L.append("  1. Delete/replace anything listed in 05_CORRUPTED.")
    L.append("  2. De-duplicate using 04_DUPLICATES before splitting.")
    L.append("  3. Use 06_CROSS_REGION_MATCHING to decide the fusion strategy.")
    L.append("  4. Build a master CSV: patient_id, age, label, eye_path,")
    L.append("     nail_path, palm_path — only for genuinely matched patients.")
    L.append("  5. Split train/val/test BY patient_id, not by image.")
    return L


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
REGIONS_ORDER = ["Fingernails", "Palm", "Eyes"]


def main():
    ap = argparse.ArgumentParser(description="Anemia dataset auditor (txt reports only)")
    ap.add_argument("--no-hash",    action="store_true", help="skip MD5 hashing")
    ap.add_argument("--no-inspect", action="store_true", help="skip image decoding")
    ap.add_argument("--phash",      action="store_true", help="compute perceptual hashes")
    ap.add_argument("--quiet",      action="store_true")
    ap.add_argument("--out",        default=None, help="override report directory")
    args = ap.parse_args()

    t_start = time.time()
    report_dir = Path(args.out) if args.out else REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Anemia-Detection dataset audit")
    print(f"Dataset : {DATASET_DIR}")
    print(f"Reports : {report_dir}")
    print(f"Flags   : no_hash={args.no_hash} no_inspect={args.no_inspect} phash={args.phash}")
    print("=" * 78)

    warnings = []
    regions = {}

    # ---- scan every region ----
    for region in REGIONS_ORDER:
        root = REGION_DIRS[region]
        if not root.exists():
            warnings.append(f"[MISSING] {region} folder not found: {root}")
            regions[region] = {"exists": False, "root": root, "records": []}
            print(f"[scan] {region:<12} MISSING -> {root}")
            continue
        recs = scan_region(region, root, args)
        regions[region] = {"exists": True, "root": root, "records": recs}

    # ---- per-region reports ----
    filename_map = {"Fingernails": "01_FINGERNAILS.txt",
                    "Palm":        "02_PALM.txt",
                    "Eyes":        "03_EYES.txt"}
    for region in REGIONS_ORDER:
        body = build_region_report(region, regions[region]["root"],
                                   regions[region]["records"])
        write_txt(report_dir / filename_map[region],
                  [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}"] + body)
        print(f"[write] {filename_map[region]}")

    # ---- duplicates ----
    write_txt(report_dir / "04_DUPLICATES.txt",
              [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}"]
              + build_duplicates_report(regions))
    print("[write] 04_DUPLICATES.txt")

    # ---- corrupted ----
    write_txt(report_dir / "05_CORRUPTED_OR_UNREADABLE.txt",
              [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}"]
              + build_corrupted_report(regions))
    print("[write] 05_CORRUPTED_OR_UNREADABLE.txt")

    # ---- cross-region matching ----
    write_txt(report_dir / "06_CROSS_REGION_MATCHING.txt",
              [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}"]
              + build_cross_region_matching_report(regions))
    print("[write] 06_CROSS_REGION_MATCHING.txt")

    # ---- warnings ----
    write_txt(report_dir / "07_WARNINGS_AND_NOTES.txt",
              [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}"]
              + build_warnings_report(regions, warnings))
    print("[write] 07_WARNINGS_AND_NOTES.txt")

    # ---- summary ----
    total_imgs = sum(len(regions[r]["records"]) for r in REGIONS_ORDER)
    total_bytes = sum(rec["size"]
                      for r in REGIONS_ORDER
                      for rec in regions[r]["records"])
    unreadable = sum(1 for r in REGIONS_ORDER
                     for rec in regions[r]["records"]
                     if rec["info"] and rec["info"].get("readable") is False)

    dup_groups = 0
    if not args.no_hash:
        by_md5 = defaultdict(list)
        for r in REGIONS_ORDER:
            for rec in regions[r]["records"]:
                if rec["md5"]:
                    by_md5[rec["md5"]].append(rec)
        dup_groups = sum(1 for v in by_md5.values() if len(v) > 1)

    summary = [
        f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Base dir  : {BASE_DIR}",
        f"Dataset   : {DATASET_DIR}",
        f"Reports   : {report_dir}",
        hr("HEADLINE NUMBERS"),
        f"  Total images           : {total_imgs}",
        f"  Total size             : {human(total_bytes)}",
        f"  Unreadable images      : {unreadable}",
        f"  Duplicate hash groups  : {dup_groups}",
    ]
    for r in REGIONS_ORDER:
        summary.append(f"  {r:<12} images    : {len(regions[r]['records'])}")
    summary.append("")
    summary.append("  See 06_CROSS_REGION_MATCHING.txt for the tri-modal")
    summary.append("  matched-patient count (critical for your fusion claim).")
    summary.append("")
    summary.append(hr("FILES IN THIS REPORT"))
    for f in ["00_SUMMARY.txt", "01_FINGERNAILS.txt", "02_PALM.txt",
              "03_EYES.txt", "04_DUPLICATES.txt",
              "05_CORRUPTED_OR_UNREADABLE.txt",
              "06_CROSS_REGION_MATCHING.txt",
              "07_WARNINGS_AND_NOTES.txt"]:
        summary.append(f"  {f}")
    summary.append("")
    summary.append(f"Runtime: {time.time() - t_start:.1f}s")

    write_txt(report_dir / "00_SUMMARY.txt", summary)
    print("[write] 00_SUMMARY.txt")

    # console echo
    print("\n" + "\n".join(summary))
    print(f"\nDone. All reports are .txt inside:\n  {report_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)