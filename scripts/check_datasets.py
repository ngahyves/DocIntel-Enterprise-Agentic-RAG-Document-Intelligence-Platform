import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

RAW = Path("data/raw")

paths = {
    "ocb_files": RAW / "ocb_files" / "reference_files",
    "cord": RAW / "cord.parquet",
    "enron": RAW / "enron_200.csv",
    "currency_json": RAW / "currencies.json",
    "currency_xml": RAW / "currencies.xml",
    "currency_yaml": RAW / "currencies.yaml",
    "currency_php": RAW / "currencies.php",
    "funsd_images": RAW / "funsd" / "images",
    "funsd_annotations": RAW / "funsd" / "annotations",
    "doclaynet_pdfs": RAW / "doclaynet" / "pdfs",
    "doclaynet_images": RAW / "doclaynet" / "images",
    "doclaynet_metadata": RAW / "doclaynet" / "metadata",
}


def _preview(value, n=200):
    if isinstance(value, (bytes, bytearray)):
        return f"<{type(value).__name__} len={len(value)}>"
    if isinstance(value, str) and len(value) > n:
        return repr(value[:n]) + "..."
    if isinstance(value, (dict, list)):
        return f"<{type(value).__name__} len={len(value)}>"
    return repr(value)


def inspect_parquet(label, path):
    print(f"\n=== {label} ===")
    if not Path(path).exists():
        print(f" Missing file: {path}")
        return
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        print(f"  Reading error: {type(e).__name__}: {e}")
        return
    print(f"  shape: {df.shape}")
    print(f"  columns: {list(df.columns)}")
    if len(df) == 0:
        print("  (empty)")
        return
    row = df.iloc[0]
    for col in df.columns:
        print(f"{col}: {_preview(row[col])}")


def inspect_ocb_files(files_dir):
    print("\n=== OCB REFERENCE FILES ===")
    root = Path(files_dir)
    if not root.exists():
        print(f"  Missing folder: {root}")
        return

    files = [f for f in root.rglob("*") if f.is_file()]
    ext_counts = Counter(f.suffix.lower() for f in files)
    total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
    print(f"  total files: {len(files)} ({total_mb:.1f} Mo)")
    print(f"  extensions: {dict(ext_counts)}")

    if files:
        print(f"  example file: {files[0].name}")


def inspect_enron(path):
    print("\n=== ENRON ===")
    if not Path(path).exists():
        print(f" Empty file: {path}")
        return
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"CSV reading error: {type(e).__name__}: {e}")
        return
    print(f"  shape: {df.shape}")
    candidates = ["message", "body", "content", "text"]
    msg_col = next((c for c in df.columns if c.lower() in candidates), None)
    if msg_col is None:
        obj_cols = [c for c in df.columns if df[c].dtype == object]
        if obj_cols:
            msg_col = max(obj_cols, key=lambda c: df[c].astype(str).str.len().mean())
    if msg_col:
        print(f"Message column detected: {msg_col!r}")
        print(f" preview:\n{str(df.iloc[0][msg_col])[:500]}")
    else:
        print("no obvious text column")


def inspect_json(path):
    print("\n=== CURRENCY JSON ===")
    if not Path(path).exists():
        print(f"  [!]Empty file: {path}")
        return
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"  [!] ERRor JSON: {type(e).__name__}: {e}")
        return
    print(f" ROOT type: {type(data).__name__}")
    if isinstance(data, dict):
        print(f" nb keys: {len(data)}, examples: {list(data.keys())[:5]}")
    elif isinstance(data, list):
        print(f" nb elements: {len(data)}")
        if data:
            print(f"  example: {str(data[0])[:300]}")


def inspect_xml(path):
    print("\n=== CURRENCY XML ===")
    if not Path(path).exists():
        print(f" Empty file: {path}")
        return
    try:
        root = ET.parse(path).getroot()
    except Exception as e:
        print(f"  [!] ERROR XML: {type(e).__name__}: {e}")
        return
    print(f"  root: <{root.tag}>, nb direct children: {len(root)}")
    for child in list(root)[:2]:
        print(f"example: <{child.tag} attrib={dict(child.attrib)}>")


def inspect_yaml(path):
    print("\n=== CURRENCY YAML ===")
    if not HAS_YAML:
        print("pyyaml not installed (pip install pyyaml)")
        return
    if not Path(path).exists():
        print(f"Empty file: {path}")
        return
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception as e:
        print(f"ERROR YAML: {type(e).__name__}: {e}")
        return
    print(f" type root: {type(data).__name__}")
    if isinstance(data, dict):
        print(f"  nb keys: {len(data)}, examples: {list(data.keys())[:5]}")
    elif isinstance(data, list):
        print(f"nb elements: {len(data)}")


def inspect_php(path):
    print("\n=== CURRENCY PHP ===")
    if not Path(path).exists():
        print(f" Empty file: {path}")
        return
    size = Path(path).stat().st_size
    print(f"  size: {size} octets")
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(400)
        print(f"preview:\n{head}")
    except Exception as e:
        print(f"Reading error: {type(e).__name__}: {e}")


def inspect_funsd(images_dir, annotations_dir):
    print("\n=== FUNSD ===")
    img_root = Path(images_dir)
    ann_root = Path(annotations_dir)

    if not img_root.exists():
        print(f"  Missing folder: {img_root}")
    if not ann_root.exists():
        print(f"  Missing folder: {ann_root}")
    if not img_root.exists() and not ann_root.exists():
        return

    jsons = sorted(ann_root.rglob("*.json")) if ann_root.exists() else []
    pngs = sorted(img_root.rglob("*.png")) if img_root.exists() else []
    jpgs = sorted(img_root.rglob("*.jpg")) if img_root.exists() else []

    print(f"  {len(jsons)} annotations JSON, {len(pngs)} PNG, {len(jpgs)} JPG")

    img_stems = {p.stem for p in pngs + jpgs}
    json_stems = {p.stem for p in jsons}
    if img_stems and json_stems:
        matched = len(img_stems & json_stems)
        print(f"  matched pairs (image <-> json): {matched}/{max(len(img_stems), len(json_stems))}")

    if jsons:
        print(f"  example annotation: {jsons[0]}")
        try:
            with open(jsons[0], encoding="utf-8") as f:
                ann = json.load(f)
            if isinstance(ann, dict):
                print(f"  keys: {list(ann.keys())}")
                if "form" in ann:
                    print(f"  nb form entries: {len(ann['form'])}")
        except Exception as e:
            print(f"  ERROR: Annotation reading error: {e}")

    if pngs:
        print(f"image example: {pngs[0]}")
    elif jpgs:
        print(f"image example: {jpgs[0]}")


def inspect_doclaynet(pdfs_dir, images_dir, metadata_dir):
    print("\n=== DOCLAYNET ===")
    pdf_root = Path(pdfs_dir)
    img_root = Path(images_dir)
    meta_root = Path(metadata_dir)

    if not any(d.exists() for d in (pdf_root, img_root, meta_root)):
        print(f"  Missing DocLayNet folders under {RAW / 'doclaynet'}")
        return

    pdfs = sorted(pdf_root.rglob("*.pdf")) if pdf_root.exists() else []
    pngs = sorted(img_root.rglob("*.png")) if img_root.exists() else []
    jsons = sorted(meta_root.rglob("*.json")) if meta_root.exists() else []

    print(f"  {len(pdfs)} PDFs, {len(pngs)} PNGs, {len(jsons)} metadata JSONs")

    cat_counts = Counter()
    non_empty_text = 0
    for jf in jsons:
        try:
            with open(jf, encoding="utf-8") as f:
                meta = json.load(f)
            cat_counts[meta.get("doc_category", "unknown")] += 1
            if meta.get("text"):
                non_empty_text += 1
        except Exception as e:
            print(f"  ERROR reading {jf.name}: {e}")

    if cat_counts:
        print(f"  categories: {dict(cat_counts)}")
        print(f"  docs with extracted text: {non_empty_text}/{len(jsons)}")

    if pdfs:
        print(f"  example PDF: {pdfs[0]}")


def summary():
    print("\n=== Summary ===")
    for name, p in paths.items():
        p = Path(p)
        if not p.exists():
            print(f"  ✗ {name}: Missing ({p})")
        elif p.is_dir():
            n = sum(1 for f in p.rglob("*") if f.is_file())
            print(f"  ✓ {name}: folder, {n} files")
        else:
            print(f"  ✓ {name}: {p.stat().st_size / 1024:.1f} Ko")


def main():
    if not RAW.exists():
        print(f"Folder {RAW} does not exist. Run it from the project root directory.")
        sys.exit(1)

    inspect_ocb_files(paths["ocb_files"])
    inspect_parquet("CORD", paths["cord"])
    inspect_enron(paths["enron"])
    inspect_json(paths["currency_json"])
    inspect_xml(paths["currency_xml"])
    inspect_yaml(paths["currency_yaml"])
    inspect_php(paths["currency_php"])
    inspect_funsd(paths["funsd_images"], paths["funsd_annotations"])
    inspect_doclaynet(
        paths["doclaynet_pdfs"],
        paths["doclaynet_images"],
        paths["doclaynet_metadata"],
    )
    summary()


if __name__ == "__main__":
    main()
