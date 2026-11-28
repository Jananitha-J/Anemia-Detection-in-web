from __future__ import annotations
import argparse, hashlib, json, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2, numpy as np, pandas as pd
from PIL import Image

# ==========================================================================
BASE_DIR    = Path(r"C:\Users\CRESCENT DEV\Desktop\Anemia-Detection")
DATASET_DIR = BASE_DIR / "dataset"
OUT_DIR     = BASE_DIR / "dataset_clean"
REPORT_DIR  = BASE_DIR / "reports"

TARGET_SIZE = 224
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
RANDOM_SEED = 42
CLASS_NAMES  = ["Normal", "Anemic"]
LABEL_TO_IDX = {"Normal": 0, "Anemic": 1}

# WHO anemia thresholds (g/dL)
HB_MALE   = 13.0
HB_FEMALE = 12.0
HB_DEFAULT = 12.0

IMAGE_EXTS = {".jpg",".jpeg",".jpe",".png",".bmp",
              ".tif",".tiff",".webp",".jfif",".heic",".heif"}

REGION_DIRS  = {"Fingernails": DATASET_DIR / "Fingernails",
                "Palm":        DATASET_DIR / "Palm",
                "Eyes":        DATASET_DIR / "Eyes"}
REGION_SHORT = {"Fingernails":"Fin","Palm":"Palm","Eyes":"Eyes"}

EXTRA_REGION_FOLDERS = {
    "Fingernails": [DATASET_DIR / "Fingernails_Normal",
                    DATASET_DIR / "Normal_Fingernails"],
    "Palm":        [DATASET_DIR / "Palm_Normal",
                    DATASET_DIR / "Normal_Palm"],
    "Eyes":        [],
}

# ==========================================================================
LABEL_MAP = {
    "anemic":"Anemic","anaemic":"Anemic","anemia":"Anemic","anaemia":"Anemic",
    "anmeic":"Anemic","anmeia":"Anemic",
    "anem":"Anemic","ane":"Anemic","positive":"Anemic","pos":"Anemic",
    "yes":"Anemic","true":"Anemic","t":"Anemic","y":"Anemic","1":"Anemic",
    "class1":"Anemic","class_1":"Anemic","c1":"Anemic",
    "abnormal":"Anemic","abn":"Anemic","low":"Anemic","lowhb":"Anemic",
    "low_hb":"Anemic","lowhemoglobin":"Anemic","mild":"Anemic",
    "moderate":"Anemic","severe":"Anemic","deficient":"Anemic",
    "normal":"Normal","healthy":"Normal","healthycontrol":"Normal",
    "healthy_control":"Normal","control":"Normal","ctrl":"Normal",
    "nonanemic":"Normal","nonanaemic":"Normal","nonanemia":"Normal",
    "nonanaemia":"Normal","notanemic":"Normal","notanaemic":"Normal",
    "non_anemic":"Normal","non_anaemic":"Normal",
    "negative":"Normal","neg":"Normal","no":"Normal","false":"Normal",
    "f":"Normal","n":"Normal","0":"Normal",
    "class0":"Normal","class_0":"Normal","c0":"Normal",
    "high":"Normal","normalhb":"Normal","normal_hb":"Normal",
    "highhb":"Normal","high_hb":"Normal","highhemoglobin":"Normal",
}


def normalize_label(s):
    if s is None: return None
    k = re.sub(r"[^a-z0-9]", "", str(s).lower())
    if not k: return None
    if k.startswith(("non","not")) and any(t in k for t in ("anem","anaem","anme")):
        return "Normal"
    if k in LABEL_MAP: return LABEL_MAP[k]
    if any(t in k for t in ("anemic","anaemic","anemia","anaemia","anmeic")):
        return "Anemic"
    if any(t in k for t in ("normal","healthy","control","negative")):
        return "Normal"
    return None


# ==========================================================================
# Pre-normalization
# ==========================================================================
def pre_normalize_stem(stem):
    s = stem
    s = re.sub(r'\b(?:non|not)[-_ ]+(an?[ae]m\w*)', r'Non\1', s, flags=re.I)
    s = re.sub(r'\bno[-_ ]+an?[ae]m\w*', 'NonAnemic', s, flags=re.I)
    s = re.sub(r'\banmeic\b', 'Anemic', s, flags=re.I)
    s = re.sub(r'\banmeia\b', 'Anemia', s, flags=re.I)
    return s


# ==========================================================================
# Regex patterns (v5 — expanded)
# ==========================================================================
NAIL_TOKENS = r"(?:Fin|Finger|Fingernail|FN|Fi|Nail|Nails|NL)"
PALM_TOKENS = r"(?:Palm|Palms|Pa|PL|Plm|PM)"
ALL_TOKENS  = rf"(?:{NAIL_TOKENS}|{PALM_TOKENS})"


def build_patterns(region):
    p = []
    if region == "Fingernails":
        p.append(("nail-token", re.compile(
            rf"^(?P<label>[A-Za-z][A-Za-z_]*?)[-_ ]+{NAIL_TOKENS}[-_ ]+(?P<num>\d+)", re.I)))
    if region == "Palm":
        p.append(("palm-token", re.compile(
            rf"^(?P<label>[A-Za-z][A-Za-z_]*?)[-_ ]+{PALM_TOKENS}[-_ ]+(?P<num>\d+)", re.I)))
    p.append(("any-token", re.compile(
        rf"^(?P<label>[A-Za-z][A-Za-z_]*?)[-_ ]+{ALL_TOKENS}[-_ ]+(?P<num>\d+)", re.I)))
    p.append(("camelCase", re.compile(
        rf"^(?P<label>[A-Za-z][A-Za-z_]*?)(?:{ALL_TOKENS})[-_ ]*(?P<num>\d+)", re.I)))
    p.append(("label-num", re.compile(
        r"^(?P<label>[A-Za-z][A-Za-z_]*?)[-_ ]+(?P<num>\d+)", re.I)))
    p.append(("num-label", re.compile(
        r"^(?P<num>\d+)[-_ ]+(?P<label>[A-Za-z][A-Za-z_]*)", re.I)))
    return p


def extract_label_and_pid(stem, region):
    norm = pre_normalize_stem(stem)
    for method, rx in build_patterns(region):
        m = rx.match(norm)
        if not m: continue
        lab = normalize_label(m.group("label"))
        if lab is None: continue
        pid = f"{REGION_SHORT[region]}_{lab}_{m.group('num')}"
        return lab, pid, method
    return None, None, None


# ==========================================================================
# Helpers
# ==========================================================================
def md5_of(p, chunk=1<<20):
    h = hashlib.md5()
    with open(p,"rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()

def to_rgb(im):
    if im.mode in ("RGBA","LA") or (im.mode=="P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255,255,255))
        bg.paste(im, mask=im.split()[-1]); return bg
    return im.convert("RGB")

def resize_image(im, target, letterbox=True):
    if not letterbox:
        return im.resize((target,target), Image.LANCZOS)
    w,h = im.size; s = target/max(w,h)
    nw,nh = max(1,int(round(w*s))), max(1,int(round(h*s)))
    im2 = im.resize((nw,nh), Image.LANCZOS)
    c = Image.new("RGB",(target,target),(255,255,255))
    c.paste(im2, ((target-nw)//2,(target-nh)//2)); return c

def blur_score(im):
    return float(cv2.Laplacian(np.asarray(im.convert("L"),dtype=np.float64), cv2.CV_64F).var())

def extract_eye_view(stem):
    s = stem.lower()
    if s.endswith("_forniceal_palpebral"): return "forniceal_palpebral"
    if s.endswith("_forniceal"):           return "forniceal"
    if s.endswith("_palpebral"):           return "palpebral"
    return ""


# ==========================================================================
# EYES patient scan + template
# ==========================================================================
def scan_eyes_patients(eyes_root):
    if not eyes_root.exists(): return []
    seen = set()
    for p in eyes_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            rel = p.relative_to(eyes_root)
            if len(rel.parts) >= 3:
                seen.add(f"{rel.parts[0]}_{rel.parts[-2]}")
            elif len(rel.parts) == 2:
                seen.add(rel.parts[-2])
    return sorted(seen)


def write_eyes_template(eyes_root, out_path):
    patients = scan_eyes_patients(eyes_root)
    if not patients: return 0
    pd.DataFrame({"patient_id": patients, "label":"", "age":""}).to_csv(out_path, index=False)
    return len(patients)


def validate_eyes_metadata(meta_path, eyes_root):
    if not meta_path.exists():
        print(f"[validate] not found: {meta_path}"); return False
    df = pd.read_csv(meta_path)
    if "patient_id" not in df.columns:
        print("[validate] missing 'patient_id' column"); return False
    expected = set(scan_eyes_patients(eyes_root))
    provided = set(df["patient_id"].astype(str).str.strip())
    missing = expected - provided
    empty = (df["label"].isna() | (df["label"].astype(str).str.strip()=="")).sum() if "label" in df else len(df)
    print(f"[validate] patients in raw : {len(expected)}")
    print(f"[validate] rows in CSV     : {len(df)}")
    print(f"[validate] missing IDs     : {len(missing)}")
    print(f"[validate] empty labels    : {empty}")
    if missing: print(f"[validate] first missing: {sorted(missing)[:10]}")
    ok = (len(missing)==0 and empty==0)
    print(f"[validate] {'OK' if ok else 'INCOMPLETE'}")
    return ok


# ==========================================================================
# Metadata parsing (Hb-based label derivation)
# ==========================================================================
def _read_table(path):
    try:
        if path.suffix.lower() in (".xlsx", ".xls"):
            return pd.read_excel(path, sheet_name=0)
        if path.suffix.lower() == ".tsv":
            return pd.read_csv(path, sep="\t")
        return pd.read_csv(path)
    except Exception as e:
        print(f"[meta] cannot read {path.name}: {e}")
        return None


def _detect_columns(df):
    cmap = {str(c).lower().strip(): c for c in df.columns}

    def pick(cands):
        for c in cands:
            if c in cmap: return cmap[c]
        return None

    # PID: 'Number' is what India.xlsx / Italy.xlsx use
    pid_c = pick(["number","num","no","n","n.","numero","patient number",
                  "patient no","patient_number","patientno","patient number.",
                  "patient_id","patientid","patient","id","folder","folder_id",
                  "subject","subject_id","image_id","filename","file","name"])
    if pid_c is None:
        for low, orig in cmap.items():
            if low in ("n°","nr","nr.","n.","#"): pid_c = orig; break

    # HB
    hb_c = pick(["hgb","hb","haemoglobin","hemoglobin","hb_level","hb_g_dl",
                 "hbvalue","hemoglobin (g/dl)","hb(g/dl)","hb (g/dl)","hbgdl",
                 "hb_g_l","hb(g/l)","hemoglobin(g/l)","emoglobin","emoglobina"])
    if hb_c is None:
        for low, orig in cmap.items():
            if "hgb" in low or "hb" in low or "emoglobin" in low or "emoglobina" in low:
                hb_c = orig; break

    lab_c = pick(["label","anemia","anaemia","anemic","diagnosis","target",
                  "class","hb_class","result","status"])
    age_c = pick(["age","patient_age","years","eta","età","anni","etá"])
    sex_c = pick(["sex","gender","sesso","genere","sex/gender"])
    country_c = pick(["country","nation","paese","country_code","nazione"])

    return {"hb":hb_c, "label":lab_c, "pid":pid_c, "age":age_c,
            "sex":sex_c, "country":country_c}


def _parse_hb(val):
    if val is None or (isinstance(val, float) and np.isnan(val)): return None
    s = str(val).strip()
    if s in ("", "_", "-", "NA", "N/A", "nan", "None",
             "Hgb not available", "hgb not available"): return None
    s = s.replace(",", ".").replace("g/dL","").replace("g/dl","") \
         .replace("g/L","").replace("g/l","").replace("g","").strip()
    try:
        v = float(s)
    except (ValueError, TypeError):
        return None
    if v > 30: v = v / 10.0   # g/L -> g/dL safety
    if v < 1 or v > 25: return None
    return v


def _derive_label_from_hb(hb_val, sex_val):
    hb = _parse_hb(hb_val)
    if hb is None: return None
    s = str(sex_val).upper().strip() if sex_val is not None else ""
    if s.startswith("M"): thresh = HB_MALE
    elif s.startswith("F"): thresh = HB_FEMALE
    else: thresh = HB_DEFAULT
    return "Anemic" if hb < thresh else "Normal"


def _row_is_eliminated(row, cols):
    for col in row.index:
        v = row[col]
        if pd.isna(v): continue
        if str(v).strip().upper() in ("ELIMINATO","ELIMINATED","EXCLUDE","EXCLUDED"):
            return True
    return False


def _parse_metadata_table(df, path_hint=""):
    cols = _detect_columns(df)
    if cols["pid"] is None: 
        print(f"[meta]   no PID column in {Path(path_hint).name} (cols: {list(df.columns)})")
        return None
    if cols["label"] is None and cols["hb"] is None:
        print(f"[meta]   no label/hb column in {Path(path_hint).name}")
        return None

    path_lower = str(path_hint).lower()
    path_country = None
    for token, name in [("india","India"),("indian","India"),
                        ("italy","Italy"),("italian","Italy")]:
        if token in path_lower: path_country = name; break

    print(f"[meta] {Path(path_hint).name if path_hint else '?'}: "
          f"pid={cols['pid']!r}  hb={cols['hb']!r}  "
          f"label={cols['label']!r}  age={cols['age']!r}  "
          f"sex={cols['sex']!r}  country={path_country}")

    meta = {}
    n_ok, n_skip = 0, 0
    for _, row in df.iterrows():
        if _row_is_eliminated(row, cols):
            n_skip += 1; continue

        pid_val = row[cols["pid"]]
        if pd.isna(pid_val): n_skip += 1; continue
        pid_str = str(pid_val).strip()
        if pid_str in ("", "_", "nan", "None"): n_skip += 1; continue
        if pid_str.lower().endswith((".png",".jpg",".jpeg")):
            pid_str = Path(pid_str).stem

        # label
        lab = None
        if cols["label"] is not None and pd.notna(row[cols["label"]]):
            lab = normalize_label(row[cols["label"]])
        if lab is None and cols["hb"] is not None:
            lab = _derive_label_from_hb(
                row[cols["hb"]],
                row[cols["sex"]] if cols["sex"] and pd.notna(row[cols["sex"]]) else None)
        if lab is None:
            n_skip += 1; continue

        # age
        age = None
        if cols["age"] is not None and pd.notna(row[cols["age"]]):
            try: age = float(row[cols["age"]])
            except (ValueError, TypeError): age = None

        entry = {"label": lab, "age": age}

        # Build candidate lookup keys
        keys = {pid_str}
        try:
            keys.add(str(int(float(pid_str))))
        except (ValueError, TypeError):
            pass
        country = (str(row[cols["country"]]).strip()
                   if cols["country"] and pd.notna(row[cols["country"]])
                   else path_country)
        if country:
            for k in list(keys):
                keys.add(f"{country}_{k}")

        for k in keys:
            meta[k] = entry
        n_ok += 1

    print(f"[meta]   -> {n_ok} labeled patients, {n_skip} skipped")
    return meta if n_ok > 0 else None


def load_eyes_metadata(explicit_list):
    eyes_root = REGION_DIRS["Eyes"]
    candidates, seen = [], set()

    print(f"[meta] scanning for metadata...")
    if explicit_list:
        for p in explicit_list:
            if p is None: continue
            if p.is_dir():
                for f in sorted(p.iterdir()):
                    if f.suffix.lower() in (".xlsx",".xls",".csv",".tsv"):
                        candidates.append(f); print(f"[meta]   dir  -> {f}")
            elif p.exists():
                candidates.append(p); print(f"[meta]   explicit -> {p}")
            else:
                print(f"[meta]   MISSING: {p}")

    for root in [eyes_root, DATASET_DIR]:
        if not root.exists(): continue
        for pat in ("*.xlsx","*.xls","*.csv","*.tsv"):
            for f in sorted(root.rglob(pat)):
                if f.name == "eyes_metadata_template.csv": continue
                candidates.append(f)
                print(f"[meta]   auto -> {f}")

    meta = {}
    for p in candidates:
        rp = p.resolve()
        if rp in seen: continue
        seen.add(rp)
        df = _read_table(p)
        if df is None: continue
        parsed = _parse_metadata_table(df, str(p))
        if parsed: meta.update(parsed)

    return meta if meta else None


# ==========================================================================
# Scanning / assigning / dedup / split / save
# ==========================================================================
def scan_region(region, root, quiet):
    records = []
    for base in [root] + EXTRA_REGION_FOLDERS.get(region, []):
        if not base.exists(): continue
        files = [p for p in base.rglob("*")
                 if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        print(f"[scan] {region:<12} {base}  ({len(files)} files)")
        for i, p in enumerate(files, 1):
            try:
                rel = p.relative_to(base)
                records.append({"path":p, "base":base, "rel":str(rel),
                                "parts":rel.parts, "stem":p.stem,
                                "md5":md5_of(p), "size":p.stat().st_size})
            except OSError: continue
            if not quiet and i % 500 == 0: print(f"         hashed {i}/{len(files)}")
    return records


def assign_metadata(region, records, eyes_meta):
    for r in records:
        r["eye_view"] = ""
        if region == "Eyes":
            country = r["parts"][0] if len(r["parts"])>1 else ""
            folder  = r["parts"][-2] if len(r["parts"])>=3 else ""
            pid     = f"Eyes_{country}_{folder}" if folder else f"Eyes_{r['stem']}"
            lab, age, hit = None, None, None
            if eyes_meta:
                candidates = [f"{country}_{folder}", folder]
                if folder.isdigit():
                    try:
                        candidates.append(str(int(folder)))
                        candidates.append(f"{country}_{int(folder)}")
                    except ValueError: pass
                candidates += [r["stem"], r["rel"]]
                for key in candidates:
                    if key in eyes_meta:
                        lab = eyes_meta[key]["label"]
                        age = eyes_meta[key]["age"]
                        hit = str(key); break
            r["label"], r["patient_id"], r["age"] = lab, pid, age
            r["eye_view"] = extract_eye_view(r["stem"])
            r["method"]   = f"eyes-meta[{hit}]" if lab else "eyes-unlabeled"
        else:
            lab, pid, method = extract_label_and_pid(r["stem"], region)
            r["label"], r["patient_id"] = lab, pid
            r["method"], r["age"] = method or "UNMATCHED", None
    return records


def dedupe(records):
    by = defaultdict(list)
    for r in records: by[r["md5"]].append(r)
    kept, dropped = [], []
    for _, g in by.items():
        if len(g)==1: kept.append(g[0]); continue
        g.sort(key=lambda r:(bool(re.search(r"\(\d+\)$", Path(r["rel"]).stem)),
                             len(Path(r["rel"]).stem), r["rel"]))
        kept.append(g[0]); dropped.extend(g[1:])
    return kept, dropped


def split_patients(records, seed=RANDOM_SEED):
    patients = defaultdict(list)
    for r in records:
        if r.get("patient_id") and r.get("label"):
            patients[r["patient_id"]].append(r)
    p_labels = {pid: Counter(x["label"] for x in recs).most_common(1)[0][0]
                for pid, recs in patients.items()}
    rng = np.random.default_rng(seed)
    by_label = defaultdict(list)
    for pid, lab in p_labels.items(): by_label[lab].append(pid)
    split_of = {}
    for _, pids in by_label.items():
        pids = sorted(pids); rng.shuffle(pids); n = len(pids)
        if n < 3:
            for pid in pids: split_of[pid] = "train"
            continue
        n_test = min(max(1,int(round(n*TEST_FRAC))), n-2)
        n_val  = min(max(1,int(round(n*VAL_FRAC))),  n-n_test-1)
        for pid in pids[:n_test]:                 split_of[pid] = "test"
        for pid in pids[n_test:n_test+n_val]:     split_of[pid] = "val"
        for pid in pids[n_test+n_val:]:           split_of[pid] = "train"
    return split_of, p_labels


def save_region(region, records, split_of, out_dir, target, letterbox, dry_run):
    written, skipped = [], []
    for r in records:
        if not r.get("patient_id") or not r.get("label"):
            skipped.append({"region":region,"filename":r["rel"],"stem":r["stem"],
                            "reason":"unlabeled" if not r.get("label") else "no_pid",
                            "method":r.get("method","")}); continue
        split = split_of.get(r["patient_id"])
        if split is None:
            skipped.append({"region":region,"filename":r["rel"],"stem":r["stem"],
                            "reason":"no_split","method":r.get("method","")}); continue
        dst_dir = out_dir/region/split/r["label"]
        safe_pid = re.sub(r"[^A-Za-z0-9._-]+","_", r["patient_id"])
        stem_c   = re.sub(r"[^A-Za-z0-9._-]+","_", Path(r["rel"]).stem)[:80]
        dst = dst_dir / f"{safe_pid}__{stem_c}.png"
        k = 1
        while dst.exists() and not dry_run:
            dst = dst_dir / f"{safe_pid}__{stem_c}__{k}.png"; k += 1
        try:
            im = Image.open(r["path"]); im = to_rgb(im)
            if min(im.size) < 16:
                skipped.append({"region":region,"filename":r["rel"],"stem":r["stem"],
                                "reason":"too_small","method":r.get("method","")}); continue
            ow, oh = im.size
            im = resize_image(im, target, letterbox)
            q  = blur_score(im)
            if not dry_run:
                dst_dir.mkdir(parents=True, exist_ok=True)
                im.save(dst, format="PNG", optimize=True)
            age = r.get("age")
            age_ok = int(age is not None and not (isinstance(age,float) and np.isnan(age)))
            written.append({
                "patient_id":r["patient_id"], "region":region,
                "label":r["label"], "label_encoded":LABEL_TO_IDX[r["label"]],
                "split":split,
                "age": float(age) if age_ok else np.nan,
                "age_available": age_ok,
                "image_path": str(dst.resolve()) if not dry_run else "",
                "orig_path":  str(r["path"].resolve()),
                "width":im.width, "height":im.height,
                "orig_width":ow, "orig_height":oh,
                "md5_prefix": r["md5"][:16],
                "eye_view":  r.get("eye_view",""),
                "blur_score": round(q,3),
                "extraction": r.get("method",""),
                "training_ready": 1,
            })
        except Exception as e:
            skipped.append({"region":region,"filename":r["rel"],"stem":r["stem"],
                            "reason":f"err:{e!r}","method":r.get("method","")})
    return written, skipped


# ==========================================================================
# CSV writers
# ==========================================================================
MANIFEST_COLUMNS = ["patient_id","region","label","label_encoded","split",
    "age","age_available","image_path","orig_path",
    "width","height","orig_width","orig_height",
    "md5_prefix","eye_view","blur_score","extraction","training_ready"]


def write_all_csvs(out_dir, all_written, all_skipped, region_stats,
                   region_summary, has_metadata, dry_run):
    man_dir = out_dir/"manifests"; man_dir.mkdir(parents=True, exist_ok=True)
    df_all = (pd.DataFrame(all_written, columns=MANIFEST_COLUMNS) if all_written
              else pd.DataFrame(columns=MANIFEST_COLUMNS))

    if not dry_run:
        df_all.to_csv(man_dir/"manifest_all.csv", index=False)
        for reg in REGION_DIRS:
            sub = df_all[df_all["region"]==reg]
            if not sub.empty:
                sub.to_csv(man_dir/f"manifest_{reg.lower()}.csv", index=False)
        for split in ("train","val","test"):
            sub = df_all[df_all["split"]==split]
            if not sub.empty:
                sub.to_csv(man_dir/f"{split}.csv", index=False)

    if not df_all.empty and not dry_run:
        rows = []
        for pid, g in df_all.groupby("patient_id"):
            regs  = set(g["region"].unique())
            label = g["label"].mode().iat[0]
            split = g["split"].mode().iat[0]
            ages  = g["age"].dropna()
            flags = {f"has_{r.lower()}":int(r in regs) for r in REGION_DIRS}
            rows.append({"patient_id":pid,"label":label,
                         "label_encoded":LABEL_TO_IDX[label],"split":split,
                         "age": float(ages.iloc[0]) if len(ages) else np.nan,
                         "age_available": int(g["age_available"].max()),
                         **flags,"n_regions":len(regs),
                         "modalities":",".join(sorted(regs)),
                         "usable_for_fusion": int(len(regs)==3),
                         "n_images":len(g)})
        pd.DataFrame(rows).sort_values("patient_id").to_csv(
            man_dir/"patients_master.csv", index=False)

    if not df_all.empty and not dry_run:
        rows = []
        for reg in REGION_DIRS:
            for split in ("train","val","test"):
                for label in CLASS_NAMES:
                    s = df_all[(df_all["region"]==reg)&(df_all["split"]==split)
                               &(df_all["label"]==label)]
                    ages = s["age"].dropna()
                    rows.append({"region":reg,"split":split,"label":label,
                        "count":len(s),
                        "unique_patients":s["patient_id"].nunique(),
                        "age_available_pct": round(float(s["age_available"].mean()*100),2)
                                             if len(s) else 0.0,
                        "age_mean": round(float(ages.mean()),2) if len(ages) else np.nan,
                        "age_min":  float(ages.min()) if len(ages) else np.nan,
                        "age_max":  float(ages.max()) if len(ages) else np.nan})
        pd.DataFrame(rows).to_csv(man_dir/"dataset_stats.csv", index=False)

    if not dry_run:
        pd.DataFrame(region_summary).to_csv(man_dir/"region_summary.csv", index=False)

    if not df_all.empty and not dry_run:
        rows = []
        for reg in REGION_DIRS:
            tr = df_all[(df_all["region"]==reg)&(df_all["split"]=="train")]
            if tr.empty: continue
            counts = tr["label"].value_counts().to_dict()
            n_tot, n_cls = sum(counts.values()), len(counts)
            for label in CLASS_NAMES:
                n_c = counts.get(label,0)
                rows.append({"region":reg,"label":label,
                             "label_encoded":LABEL_TO_IDX[label],
                             "train_count":n_c,
                             "class_weight":round(n_tot/(n_cls*n_c),6) if n_c else 0.0})
        if rows:
            pd.DataFrame(rows).to_csv(man_dir/"class_weights.csv", index=False)

    if not df_all.empty and not dry_run:
        rows = []
        for reg in REGION_DIRS:
            sub = df_all[df_all["region"]==reg]
            if sub.empty: continue
            tot, avail = len(sub), int(sub["age_available"].sum())
            rows.append({"region":reg,"total_images":tot,
                         "images_with_age":avail,
                         "images_without_age":tot-avail,
                         "age_available_pct":round(avail/tot*100,2),
                         "status":"OK" if avail==tot else "PARTIAL" if avail>0 else "MISSING"})
        if rows:
            pd.DataFrame(rows).to_csv(man_dir/"age_status.csv", index=False)

    if not dry_run:
        pd.DataFrame([{"label":k,"mapped_to":v}
                      for k,v in sorted(LABEL_MAP.items())]).to_csv(
            man_dir/"label_vocabulary.csv", index=False)

        rows = []
        for reg, s in region_stats.items():
            rows.append({"region":reg,
                         "distinct_label_prefixes":str(dict(s["prefixes"].most_common(10)))})
            for method, n in s["methods_used"].items():
                rows.append({"region":reg,"extraction":method,"n_files":n,
                             "n_files_pct":round(n/max(1,s["raw"])*100,2)})
        pd.DataFrame(rows).to_csv(man_dir/"filename_diagnostic.csv", index=False)

        if all_skipped:
            pd.DataFrame(all_skipped).to_csv(man_dir/"skipped_files.csv", index=False)

        has_age = bool(df_all["age_available"].any()) if not df_all.empty else False
        usable  = [r["region"] for r in region_summary
                   if r["usable_for_binary_training"]]
        cfg = {"target_size":TARGET_SIZE,"num_classes":len(CLASS_NAMES),
               "class_names":CLASS_NAMES,"label_to_idx":LABEL_TO_IDX,
               "all_regions":list(REGION_DIRS.keys()),
               "usable_regions":usable,
               "split_ratios":{"train":TRAIN_FRAC,"val":VAL_FRAC,"test":TEST_FRAC},
               "random_seed":RANDOM_SEED,
               "has_age_data":has_age,"has_metadata_csv":has_metadata,
               "age_policy":"masked via age_available flag",
               "hb_thresholds":{"male":HB_MALE,"female":HB_FEMALE,"default":HB_DEFAULT},
               "fusion_strategy":"late_probability_fusion",
               "tri_modal_matches":0}
        (man_dir/"training_config.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf-8")

    return man_dir, df_all


def analyze_label_prefixes(records):
    c = Counter()
    for r in records:
        m = re.match(r"^([A-Za-z][A-Za-z_]*?)(?=[-_ ]|\d|$)", r["stem"])
        if m: c[m.group(1).lower()] += 1
    return c


# ==========================================================================
# Report
# ==========================================================================
def write_report(man_dir, region_stats, region_summary, df_all,
                 all_skipped, dry_run, show_samples=20):
    lines = [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
             f"Manifests: {man_dir}", "", "="*78,
             "PER-REGION RESULT", "="*78]
    for reg, s in region_stats.items():
        lines.append(f"\n--- {reg} ---")
        lines.append(f"  raw               : {s['raw']}")
        lines.append(f"  after dedup       : {s['kept']} (dropped {s['dropped']})")
        lines.append(f"  labeled + id'd    : {s['usable']}")
        lines.append(f"  unique patients   : {s['patients']}")
        lines.append(f"  label distribution: {s['label_counts']}")
        lines.append(f"  split counts      : {s['split_counts']}")
        lines.append(f"  skipped           : {s['skipped']}")
        lines.append(f"  methods used      : {dict(s['methods_used'])}")
        lines.append(f"  distinct prefixes : {dict(s['prefixes'].most_common(10))}")
        if show_samples:
            samples = [sk["stem"] for sk in all_skipped if sk["region"] == reg][:show_samples]
            if samples:
                lines.append(f"  sample skipped stems (first {len(samples)}):")
                for st in samples:
                    lines.append(f"      {st}")

    lines += ["","="*78,"REGION SUMMARY","="*78]
    for r in region_summary:
        flag = {"OK":"OK","SINGLE_CLASS":"[!!] SINGLE CLASS","EMPTY":"[!!] EMPTY"}[r["status"]]
        lines.append(f"  {r['region']:<12} images={r['images_kept']:>5} "
                     f"patients={r['unique_patients']:>4} "
                     f"classes={r['n_classes']} {flag} {r['class_counts']}")

    has_age = bool(df_all["age_available"].any()) if not df_all.empty else False
    lines += ["","="*78,"AGE","="*78, f"  has_age_data : {has_age}"]
    if not has_age:
        lines.append("  [WARN] No age recovered. Age-aware branch will train in masked mode.")
    else:
        lines.append("  [OK] Age present (from Eyes metadata). Mask per-sample using age_available.")

    if not dry_run:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (REPORT_DIR/"08_PREPROCESS_REPORT.txt").write_text(
            "\n".join(lines)+"\n", encoding="utf-8")
        print("[write] reports/08_PREPROCESS_REPORT.txt")


# ==========================================================================
# Main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-size", type=int, default=TARGET_SIZE)
    ap.add_argument("--no-letterbox", dest="letterbox", action="store_false")
    ap.add_argument("--metadata", type=Path, action="append", default=None,
                    help="metadata file OR directory (can be given multiple times)")
    ap.add_argument("--eyes-metadata", type=Path, action="append", default=None)
    ap.add_argument("--generate-eyes-template", action="store_true")
    ap.add_argument("--validate-eyes-metadata", type=Path, default=None)
    ap.add_argument("--clean-out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--diagnose-only", action="store_true")
    ap.add_argument("--show-skipped-samples", type=int, default=20)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    out_dir = args.clean_out or OUT_DIR; out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate_eyes_template:
        p = out_dir/"manifests"/"eyes_metadata_template.csv"
        n = write_eyes_template(REGION_DIRS["Eyes"], p)
        print(f"[write] {p}  ({n} patients pre-filled)"); return

    if args.validate_eyes_metadata:
        ok = validate_eyes_metadata(args.validate_eyes_metadata, REGION_DIRS["Eyes"])
        sys.exit(0 if ok else 1)

    if args.dry_run: print("[dry-run]")

    explicit = (args.metadata or []) + (args.eyes_metadata or [])
    eyes_meta = load_eyes_metadata(explicit if explicit else None)
    if not eyes_meta:
        print("[meta] no Eyes metadata loaded — Eyes will be unlabeled")
        tpl = out_dir/"manifests"/"eyes_metadata_template.csv"
        n = write_eyes_template(REGION_DIRS["Eyes"], tpl)
        if n:
            print(f"[template] {n} rows -> {tpl}")
            print("[template] place India.xlsx / Italy.xlsx in dataset/Eyes/ and re-run")
    else:
        print(f"[meta] total lookup keys loaded: {len(eyes_meta)}")

    region_stats, all_written, all_skipped, region_summary = {}, [], [], []
    for region, root in REGION_DIRS.items():
        raw = scan_region(region, root, args.quiet)
        raw = assign_metadata(region, raw, eyes_meta if region=="Eyes" else None)
        kept, dropped = dedupe(raw)
        split_of, p_labels = split_patients(kept)
        written, skipped = save_region(region, kept, split_of, out_dir,
                                       args.target_size, args.letterbox, args.dry_run)
        methods = Counter(r.get("method") or "UNMATCHED" for r in raw)
        prefixes = analyze_label_prefixes(raw)
        label_counts = dict(Counter(r["label"] for r in kept if r.get("label")))
        n_classes = len(label_counts)
        status = ("OK" if n_classes==2 else
                  "SINGLE_CLASS" if n_classes==1 else "EMPTY")
        region_stats[region] = {
            "raw":len(raw),"kept":len(kept),"dropped":len(dropped),
            "usable":sum(1 for r in kept if r.get("label") and r.get("patient_id")),
            "patients":len(p_labels),"label_counts":label_counts,
            "split_counts":dict(Counter(w["split"] for w in written)),
            "skipped":len(skipped),"methods_used":dict(methods),
            "prefixes":prefixes}
        region_summary.append({
            "region":region,"images_kept":len(written),
            "unique_patients":len(p_labels),"n_classes":n_classes,
            "class_counts":str(label_counts),
            "usable_for_binary_training":int(status=="OK"),
            "status":status})
        all_written.extend(written); all_skipped.extend(skipped)

    man_dir, df_all = write_all_csvs(out_dir, all_written, all_skipped,
                                     region_stats, region_summary,
                                     has_metadata=bool(eyes_meta),
                                     dry_run=args.dry_run)
    write_report(man_dir, region_stats, region_summary, df_all,
                 all_skipped, args.dry_run, show_samples=args.show_skipped_samples)

    print("\n"+"="*78); print("SUMMARY"); print("="*78)
    for reg, s in region_stats.items():
        print(f"{reg:<12} raw={s['raw']:>5} kept={s['kept']:>5} "
              f"labeled={s['usable']:>5} patients={s['patients']:>4} "
              f"skipped={s['skipped']:>5}")
    print()
    for r in region_summary:
        print(f"{r['region']:<12} status={r['status']:<12} "
              f"classes={r['n_classes']}  {r['class_counts']}")
    print(f"\nDone. Manifests -> {man_dir}")


if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: print("\nInterrupted.", file=sys.stderr); sys.exit(130)