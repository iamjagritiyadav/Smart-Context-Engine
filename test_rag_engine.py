"""Offline tests: real Qdrant Local and PDF parsing, mocked Gemini responses."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rag_engine import (
    COLLECTION, DIMENSIONS, ask_question, clear_document, get_session_store,
    index_document, reset_store,
)


def pdf_bytes(text):
    """Minimal one-page, text-based PDF with a real cross-reference table."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(data)


class FakeGemini:
    def __init__(self):
        self.models = self
        self.prompt = ""

    def embed_content(self, contents, **kwargs):
        return SimpleNamespace(embeddings=[
            SimpleNamespace(values=[1.0] + [0.0] * (DIMENSIONS - 1))
            for _ in contents
        ])

    def generate_content(self, contents, **kwargs):
        self.prompt = contents
        return SimpleNamespace(text="42 trees [Page 1].")


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.first = {}
        self.second = {}
        self.ai = FakeGemini()

    def tearDown(self):
        reset_store(self.first)
        reset_store(self.second)

    def test_pdf_index_and_session_isolation(self):
        a = get_session_store(self.first)
        b = get_session_store(self.second)
        self.assertIsNot(a, b)
        self.assertIs(a, get_session_store(self.first))
        pdf = pdf_bytes("Project Maple has 42 trees.")
        doc, count = index_document(self.ai, a, pdf, "maple.pdf", self.first["vector_session_id"])
        self.assertEqual(count, 1)
        other, _ = index_document(self.ai, b, pdf_bytes("Project Birch has 11 trees."), "birch.pdf", self.second["vector_session_id"])
        index_document(self.ai, a, pdf, "maple.pdf", self.first["vector_session_id"])
        self.assertEqual(a.count(COLLECTION, exact=True).count, 1)
        self.assertEqual(b.count(COLLECTION, exact=True).count, 1)
        answer, sources = ask_question(self.ai, a, doc, "How many trees?", 5)
        self.assertEqual(answer, "42 trees [Page 1].")
        self.assertEqual(sources[0]["page"], 1)
        self.assertIn("Project Maple", self.ai.prompt)
        self.assertNotIn("Project Birch", self.ai.prompt)
        _, foreign = ask_question(self.ai, b, doc, "How many trees?", 5)
        self.assertEqual(foreign, [])
        self.assertNotEqual(doc, other)

    def test_clear_and_reset(self):
        db = get_session_store(self.first)
        doc, _ = index_document(self.ai, db, pdf_bytes("Example text."), "example.pdf", self.first["vector_session_id"])
        self.first["document_id"] = doc
        clear_document(self.first)
        self.assertFalse(db.collection_exists(COLLECTION))
        self.assertNotIn("document_id", self.first)
        old_id = self.first["vector_session_id"]
        reset_store(self.first)
        fresh = get_session_store(self.first)
        self.assertIsNot(fresh, db)
        self.assertNotEqual(old_id, self.first["vector_session_id"])
        self.assertFalse(fresh.collection_exists(COLLECTION))

    def test_cloud_requires_explicit_configuration(self):
        with self.assertRaises(ValueError):
            get_session_store(self.first, "cloud")
        with self.assertRaises(ValueError):
            get_session_store(self.first, "cloud", "http://example.com", "key")
        with patch("rag_engine.QdrantClient") as client:
            client.return_value = fake = unittest.mock.Mock()
            self.assertIs(fake, get_session_store(self.first, "cloud", "https://example.com", "key"))
            client.assert_called_once_with(url="https://example.com", api_key="key", timeout=30)
            reset_store(self.first)
            fake.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
