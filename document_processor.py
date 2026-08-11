from pypdf import PdfReader
from docx import Document


# =========================================================
# PDF TEXT EXTRACTION
# =========================================================

def extract_pdf(file):

    reader = PdfReader(file)

    text = ""

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

        except Exception as e:
            print(
                f"Could not read page {page_number}: {e}"
            )

    return text


# =========================================================
# DOCX TEXT EXTRACTION
# =========================================================

def extract_docx(file):

    document = Document(file)

    text = ""

    # Read normal paragraphs
    for paragraph in document.paragraphs:

        paragraph_text = paragraph.text.strip()

        if paragraph_text:
            text += paragraph_text + "\n"


    # Read tables
    for table in document.tables:

        for row in table.rows:

            row_text = []

            for cell in row.cells:

                cell_text = cell.text.strip()

                if cell_text:
                    row_text.append(cell_text)

            if row_text:
                text += " | ".join(row_text) + "\n"


    return text


# =========================================================
# GENERAL TEXT EXTRACTION
# =========================================================

def extract_text(file):

    filename = file.name.lower()


    if filename.endswith(".pdf"):

        return extract_pdf(file)


    elif filename.endswith(".docx"):

        return extract_docx(file)


    else:

        raise ValueError(
            "Unsupported file type. "
            "Please upload a PDF or DOCX file."
        )


# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):

    # Remove excessive spaces
    text = " ".join(
        text.split()
    )

    return text.strip()


# =========================================================
# TEXT CHUNKING
# =========================================================

def chunk_text(
    text,
    chunk_size=500,
    overlap=100
):

    text = clean_text(text)

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(
            words[start:end]
        )

        if chunk.strip():
            chunks.append(chunk)


        # Move forward while keeping overlap
        start += chunk_size - overlap


    return chunks