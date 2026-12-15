from pathlib import Path
from src.common.config_manager import ConfigManager
from src.parsing.config_parser import ConfigParser
from src.parsing.email_parser import EmailParser
from src.parsing.excel_parser import ExcelParser
from src.parsing.image_ocr_parser import ImageOCRParser
from src.parsing.pdf_parser import PdfParser

def inspect_doc(label: str, doc) -> None:
    print(f"\n=== {label} ===")
    print(f"doc_id : {doc.doc_id}")
    print(f"parse_method : {doc.parse_method}")
    print(f"metadata : {doc.metadata}")
    print(f"sections ({len(doc.sections)}) :")
    for s in doc.sections[:2]:
        preview = {k: (v[:80] + "..." if isinstance(v, str) and len(v) > 80 else v) for k, v in s.items()}
        print(f"  - {preview}")

def main() -> None:
    cfg = ConfigManager()

    # 1. ConfigParser (1 JSON/YAML/XML file)
    sys_dir = Path(cfg["paths"]["sources"]["system_data_dir"])
    sample_cfg = next(sys_dir.glob("*.json"))
    inspect_doc("ConfigParser", ConfigParser(cfg)._parse_single_file(sample_cfg))

    # 2. ExcelParser (1 Excel file)
    ocb_dir = Path(cfg["paths"]["sources"]["ocb_dir"])
    sample_xlsx = next(ocb_dir.rglob("*.xlsx"))
    inspect_doc("ExcelParser", ExcelParser(cfg)._parse_file(sample_xlsx))

    # 3. PdfParser (1 PDF file)
    pdf_dir = Path(cfg["paths"]["sources"]["doclaynet_pdfs"])
    sample_pdf = next(pdf_dir.glob("*.pdf"))
    inspect_doc("PdfParser", PdfParser(cfg)._parse_single_pdf(sample_pdf))

    # 4. ImageOCRParser (1 FUNSD image)
    funsd_dir = Path(cfg["paths"]["sources"]["funsd_images"])
    sample_img = next(funsd_dir.glob("*.png"))
    inspect_doc("ImageOCRParser", ImageOCRParser(cfg)._parse_single_image(sample_img, source_dataset="funsd"))

    # 5. EmailParser (first email from CSV)
    emails = EmailParser(cfg).parse()
    if emails:
        inspect_doc("EmailParser", emails[0])

if __name__ == "__main__":
    main()
