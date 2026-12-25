
from pathlib import Path

DOCS = Path(__file__).parent / "docs"


def load_chunks():
    chunks = []

    for path in sorted(DOCS.glob("*.md")):
        text = path.read_text(encoding="utf-8")

        # Simple teaching version: one paragraph = one chunk
        paragraphs = [
            p.strip()
            for p in text.split("\n\n")
            if p.strip() and not p.startswith("#")
        ]

        for n, para in enumerate(paragraphs, start=1):
            chunks.append({
                "id": f"{path.stem}_a{n}",
                "source": path.name,
                "text": para
            })

    return chunks


if __name__ == "__main__":
    for chunk in load_chunks():
        print(chunk["id"], "-", chunk["text"][:70])
