"""Tests for report persistence, human approval gating, and Markdown/PDF export."""

import pymupdf

from app.agents.report_writer import export_report_files
from app.memory.conversation_store import ConversationStore


def test_report_approval_and_export(tmp_path):
    store = ConversationStore()
    conv = store.create_conversation(title="Report Test Conv")
    report = store.save_report(
        conversation_id=conv.conversation_id,
        title="October 2026 Indian Sales Report",
        report_content="# Executive Summary\nOctober 2026 revenue reached ₹15,10,12,655.90.",
        report_status="draft",
    )
    assert report.report_status == "draft"

    md_path, pdf_path = export_report_files(
        report.report_id,
        report.title,
        report.report_content,
        status_label="DRAFT",
    )
    assert md_path.exists()
    assert pdf_path.exists()

    # Verify PDF is readable via PyMuPDF
    with pymupdf.open(str(pdf_path)) as doc:
        text = "\n".join(page.get_text("text") for page in doc)
        assert "Executive Summary" in text
        assert "October 2026" in text

    updated = store.update_report(report.report_id, report_status="approved")
    assert updated.report_status == "approved"

    # Cleanup
    store.delete_conversation(conv.conversation_id)
    md_path.unlink(missing_ok=True)
    pdf_path.unlink(missing_ok=True)
