import re
import unicodedata


class TextNormalizer:
    """Produces a neutral canonical text representation free of parser signatures or formatting artifacts."""

    def normalize(self, text: str) -> str:
        if not text:
            return ""

        # 1. Unicode normalization (corrects PDF ligatures such as ‘ﬂ’ -> ‘fl’, ‘ﬁ’ -> ‘fi’)
        clean = unicodedata.normalize("NFKC", str(text))

        # 2. Removal of structural artifacts added by parsers
        clean = re.sub(r"^###\s*Sheet:.*$", " ", clean, flags=re.MULTILINE)
        clean = re.sub(r"^(From|To|Date|Subject):\s*", "", clean, flags=re.MULTILINE | re.IGNORECASE)
        clean = re.sub(r"\|[-:\s]+\|", " ", clean)   # Markdown Separator Lines |---|---|
        clean = clean.replace("|", " ")               # Pipes's tables
        clean = re.sub(r"<br\s*/?>", " ", clean, flags=re.IGNORECASE)

        # 3. Cleaning Up Residual MIME Headers and Multipart Separators (Forwarded Emails)
        clean = re.sub(
            r"^(Cc|Bcc|Message-ID|Content-Type|Content-Transfer-Encoding|"
            r"MIME-Version|Reply-To|In-Reply-To|Received|Return-Path|X-[\w-]+):.*$",
            "",
            clean,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        clean = re.sub(r"^-{3,}=?_?Part_.*$", "", clean, flags=re.MULTILINE)
        clean = re.sub(r"^[\w.+-]+@[\w-]+\.[\w.-]+\s*$", "", clean, flags=re.MULTILINE)
        clean = re.sub(
            r"^(Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s+\d{2}:\d{2}:\d{2}.*$",
            "",
            clean,
            flags=re.MULTILINE,
        )

        # 4. Removal of Residual JSON/XML/HTML Syntax
        clean = re.sub(r"</?[a-z][\w-]*(?:\s[^>]*)?>", " ", clean, flags=re.IGNORECASE)
        clean = re.sub(r'"[a-zA-Z_][\w-]*"\s*:', " ", clean)
        clean = re.sub(r"[{}\[\]]", " ", clean)

        # 5. Reassembling words that have been hyphenated at the end of a line in PDFs (e.g., finan-\ncial -> financial)
        clean = re.sub(r"-\n(?=[a-z])", "", clean)

        # 6. Cleaning Up Typographical Noise (financial dashes, spaces, and multiple blank lines)
        clean = re.sub(r"\.{3,}", " ", clean)
        clean = re.sub(r"[^\S\r\n]+", " ", clean)
        clean = re.sub(r"\n{2,}", "\n", clean)

        return clean.strip()
