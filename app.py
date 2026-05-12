from flask import Flask, render_template, request
import pdfplumber
from transformers import pipeline

app = Flask(__name__)

# Load text generation model once at startup
generator = pipeline(
    "text-generation",
    model="gpt2"
)


def extract_pdf_text(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    return text


def summarize_text(text):
    text = text[:1000]
    prompt = f"Summarize this text:\n{text}"
    result = generator(
        prompt,
        max_new_tokens=120,
        do_sample=False
    )
    return result[0]["generated_text"].strip()


@app.route("/", methods=["GET", "POST"])
def index():
    summary = None
    extracted_text = None
    error = None

    if request.method == "POST":
        if "pdf_file" not in request.files:
            error = "No file part in the request."
        else:
            pdf_file = request.files["pdf_file"]
            if pdf_file.filename == "":
                error = "Please choose a PDF file to summarize."
            else:
                try:
                    extracted_text = extract_pdf_text(pdf_file)
                    if not extracted_text:
                        error = "Unable to extract text from the provided PDF."
                    else:
                        summary = summarize_text(extracted_text)
                except Exception as exc:
                    error = f"Failed to process PDF: {exc}"

    return render_template(
        "index.html",
        summary=summary,
        extracted_text=extracted_text,
        error=error
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
