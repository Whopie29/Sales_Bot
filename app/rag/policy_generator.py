"""
Synthetic Indian corporate policy PDF generator using ReportLab.

Creates 5 multi-page PDF policy documents in `data/documents/`:
1. KPI_Definitions.pdf
2. Discount_Policy.pdf
3. Return_Policy.pdf
4. Regional_Sales_Targets.pdf
5. Sales_Guidelines.pdf
"""

from pathlib import Path
from typing import Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.config import settings
from app.core.logging_config import get_logger


logger = get_logger("policy_generator")

_UNICODE_FONT_PATHS = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]


def _register_font() -> str:
    """Register a Unicode TTF font supporting the Rupee symbol (₹) when available."""
    font_name = "ArialUnicode"
    if font_name in pdfmetrics.getRegisteredFontNames():
        return font_name
    for candidate in _UNICODE_FONT_PATHS:
        if Path(candidate).exists():
            try:
                pdfmetrics.registerFont(TTFont(font_name, candidate))
                return font_name
            except Exception:
                pass
    return "Helvetica"


def _build_pdf(filename: str, title: str, subtitle: str, pages: List[List[dict]]) -> Path:
    """Render structured sections and tables into a multi-page PDF document."""
    output_path = settings.documents_dir / filename
    font_name = _register_font()
    use_rupee_symbol = font_name == "ArialUnicode"

    def fmt(text: str) -> str:
        return text if use_rupee_symbol else text.replace("₹", "INR ")

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PolicyTitle",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=18,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "PolicySubtitle",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=13,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "PolicyBody",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=8,
    )

    story = [
        Paragraph(fmt(title), title_style),
        Paragraph(fmt(subtitle), subtitle_style),
    ]

    for page_idx, blocks in enumerate(pages):
        if page_idx > 0:
            story.append(PageBreak())
        for block in blocks:
            if "heading" in block:
                story.append(Paragraph(fmt(block["heading"]), heading_style))
            for para in block.get("paragraphs", []):
                story.append(Paragraph(fmt(para), body_style))
            if "table" in block:
                table_data = [[fmt(cell) for cell in row] for row in block["table"]]
                tbl = Table(table_data, repeatRows=1)
                tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("FONTNAME", (0, 0), (-1, -1), font_name),
                            ("FONTSIZE", (0, 0), (-1, -1), 9),
                            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                            ("TOPPADDING", (0, 0), (-1, -1), 6),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ]
                    )
                )
                story.append(Spacer(1, 6))
                story.append(tbl)
                story.append(Spacer(1, 10))

    doc.build(story)
    logger.info("Generated synthetic policy PDF: %s", output_path.name)
    return output_path


def generate_synthetic_policy_pdfs(force: bool = False) -> Dict[str, Path]:
    """
    Generate all 5 Indian-market corporate policy PDFs if they do not exist.
    """
    settings.ensure_directories()

    specs = [
        (
            "KPI_Definitions.pdf",
            "BharatCommerce India Pvt. Ltd. — Official Sales KPI Definitions",
            "Document ID: POL-KPI-2026 | Effective: FY 2025-26 & FY 2026-27 | Currency: INR (₹)",
            [
                [
                    {
                        "heading": "1. Revenue & Profitability KPIs",
                        "paragraphs": [
                            "<b>Net Sales Revenue (INR):</b> Total invoiced value of all non-cancelled order items after deducting applicable line-item discounts. Formula: Revenue = SUM(order_items.total_amount) WHERE order_status != 'Cancelled'. All revenue figures are reported in Indian Rupees (₹), Lakhs (L), or Crores (Cr).",
                            "<b>Gross Profit (INR):</b> Net Sales Revenue minus total product procurement/manufacturing cost. Formula: Gross Profit = SUM(order_items.total_amount - order_items.cost_amount) for non-cancelled orders.",
                            "<b>Gross Margin (%):</b> Measures core profitability relative to net revenue. Formula: Gross Margin (%) = (Gross Profit / Revenue) x 100. Target corporate benchmark: >= 20.0% overall, >= 28.0% for Furniture and Office Supplies, and >= 18.0% for Electronics and Appliances.",
                        ],
                    },
                    {
                        "heading": "2. Order Value & Customer Efficiency KPIs",
                        "paragraphs": [
                            "<b>Average Order Value (AOV):</b> Average revenue generated per non-cancelled order. Formula: AOV = Total Revenue / Count(Distinct Non-Cancelled Orders). Healthy benchmark for pan-India blended B2C+B2B operations is >= ₹30,000 per order.",
                            "<b>Revenue Growth Rate (%):</b> Period-over-period revenue change calculated as ((Current Period Revenue - Previous Period Revenue) / Previous Period Revenue) x 100.",
                        ],
                    },
                ],
                [
                    {
                        "heading": "3. Returns, Quality & Target Achievement KPIs",
                        "paragraphs": [
                            "<b>Return Rate (%):</b> Percentage of sold order items that resulted in a recorded product return. Formula: Return Rate (%) = (Count of Returned Order Items / Total Non-Cancelled Order Items) x 100. Acceptable operational threshold is <= 5.0%. Any product exceeding 7.0% return rate triggers a mandatory Quality Assurance audit.",
                            "<b>Target Achievement (%):</b> Measures regional or monthly sales execution against official company quotas. Formula: Target Achievement (%) = (Actual Revenue / Target Revenue) x 100.",
                        ],
                        "table": [
                            ["KPI Metric", "Formula Summary", "Target Benchmark", "Alert Threshold"],
                            ["Gross Margin (%)", "(Gross Profit / Revenue) x 100", ">= 20.0%", "< 18.0%"],
                            ["Average Order Value", "Revenue / Non-Cancelled Orders", ">= ₹30,000", "< ₹25,000"],
                            ["Return Rate (%)", "(Returns / Total Items) x 100", "<= 5.0%", "> 7.0%"],
                            ["Target Achievement", "(Actual / Target) x 100", ">= 100.0%", "< 90.0%"],
                        ],
                    },
                ],
            ],
        ),
        (
            "Discount_Policy.pdf",
            "BharatCommerce India Pvt. Ltd. — Commercial Discount Policy",
            "Document ID: POL-DISC-2026 | Applies to All Indian Regions (North, South, East, West, Central)",
            [
                [
                    {
                        "heading": "1. Standard Segment-Wise Discount Ceilings",
                        "paragraphs": [
                            "To protect gross margins while remaining competitive across Indian retail and B2B markets, discounts are strictly governed by customer segment. Sales representatives may apply standard discounts up to the automated threshold without escalation.",
                            "<b>Consumer Segment:</b> Standard maximum discount is 10.0%. During the official Diwali & Festive Window (October 1 to November 30), automated promotional codes allow up to 12.0%.",
                            "<b>Small Business Segment:</b> Standard maximum discount is 15.0% across all product categories.",
                            "<b>Corporate Segment:</b> Standard maximum discount is 20.0%. Discounts between 15.1% and 20.0% require Regional Manager approval.",
                            "<b>Enterprise Segment:</b> Maximum permitted discount is 25.0%. Discounts above 20.0% (20.1% to 25.0%) require joint sign-off from the VP of Sales and Finance Controller, typically reserved for bulk orders exceeding ₹5,00,000.",
                        ],
                    },
                ],
                [
                    {
                        "heading": "2. Approval Matrix & Compliance Rules",
                        "paragraphs": [
                            "Discount stacking across multiple promotional schemes is prohibited unless explicitly authorized in writing by Finance.",
                            "Any order item where discount_percentage exceeds the segment's maximum ceiling must be flagged during monthly Policy Compliance reviews.",
                        ],
                        "table": [
                            ["Customer Segment", "Standard Auto Limit", "Max Permitted Ceiling", "Approval Required Above Auto Limit"],
                            ["Consumer", "10.0%", "12.0% (Diwali Window only)", "Promo Engine / Regional Lead"],
                            ["Small Business", "12.0%", "15.0%", "Area Sales Manager"],
                            ["Corporate", "15.0%", "20.0%", "Regional Manager"],
                            ["Enterprise", "20.0%", "25.0%", "VP Sales & Finance Controller"],
                        ],
                    },
                ],
            ],
        ),
        (
            "Return_Policy.pdf",
            "BharatCommerce India Pvt. Ltd. — Product Return & Refund Policy",
            "Document ID: POL-RET-2026 | Pan-India Logistics & Reverse Pick-Up Standards",
            [
                [
                    {
                        "heading": "1. Return Eligibility & Return Windows",
                        "paragraphs": [
                            "Customers across India may initiate a return for completed deliveries within the category-specific return window counted from the date of delivery:",
                            "<b>Electronics & Appliances:</b> 15-calendar-day return window for manufacturing defects, dead-on-arrival units, transit damage, or wrong item delivered.",
                            "<b>Furniture, Office Supplies & Accessories:</b> 30-calendar-day return window provided original packaging, accessories, and GST tax invoice are intact.",
                            "Orders marked as Cancelled prior to dispatch are not classified as returns and incur zero reverse-logistics fees.",
                        ],
                    },
                ],
                [
                    {
                        "heading": "2. Refund Processing & Rejection Criteria",
                        "paragraphs": [
                            "<b>Refund Timeline:</b> Approved and Processed returns receive 100% of the invoiced item total_amount back to the original Indian payment method (UPI refunds within 48 hours; Net Banking, Credit/Debit Card, and NEFT/RTGS refunds within 5 to 7 business days).",
                            "<b>Rejected Returns:</b> Returns are marked Rejected with ₹0.00 refund if physical damage occurred after delivery due to customer misuse, serial numbers are tampered with, or the claim is raised after the eligible window.",
                            "<b>Quality Escalation Rule:</b> Any SKU whose return rate exceeds 7.0% in a rolling quarter must be escalated to Vendor Quality Assurance and Supply Chain.",
                        ],
                        "table": [
                            ["Product Category", "Return Window", "Refund Mode", "Escalation Trigger"],
                            ["Electronics", "15 Days", "100% Original Mode (UPI 48h)", "Return Rate > 7.0%"],
                            ["Appliances", "15 Days", "100% Original Mode (5-7 days)", "Return Rate > 7.0%"],
                            ["Furniture", "30 Days", "100% NEFT/Card (5-7 days)", "Return Rate > 5.0%"],
                            ["Office Supplies & Accessories", "30 Days", "100% UPI/Original Mode", "Return Rate > 5.0%"],
                        ],
                    },
                ],
            ],
        ),
        (
            "Regional_Sales_Targets.pdf",
            "BharatCommerce India Pvt. Ltd. — FY 2026 Regional Sales Targets",
            "Document ID: POL-TGT-2026 | Approved by Executive Sales Committee | Values in INR (₹)",
            [
                [
                    {
                        "heading": "1. Pan-India Regional Quotas (FY 2026)",
                        "paragraphs": [
                            "BharatCommerce operates five Indian sales zones: West, North, South, East, and Central. Monthly and festive-season revenue targets are calibrated to regional enterprise density and festive consumer demand.",
                            "<b>North Region (Regional Manager: Arjun Mehta):</b> Key hubs include New Delhi, Gurugram, Noida, Jaipur, Chandigarh, and Lucknow. Standard Monthly Target: ₹2,75,00,000 (₹2.75 Cr). October 2026 Festive Target: ₹3,50,00,000 (₹3.50 Cr). Full-Year 12-Month Target (FY26): ₹34,50,00,000 (₹34.50 Cr).",
                            "<b>West Region (Regional Manager: Neha Joshi):</b> Key hubs include Mumbai, Pune, Ahmedabad, Surat, Vadodara, and Nagpur. Standard Monthly Target: ₹3,25,00,000 (₹3.25 Cr). October 2026 Festive Target: ₹3,90,00,000 (₹3.90 Cr). Full-Year 12-Month Target (FY26): ₹40,50,00,000 (₹40.50 Cr).",
                            "<b>South Region (Regional Manager: Lakshmi Subramanian):</b> Key hubs include Bengaluru, Chennai, Hyderabad, Kochi, Coimbatore, and Mysuru. Standard Monthly Target: ₹2,65,00,000 (₹2.65 Cr). October 2026 Festive Target: ₹3,40,00,000 (₹3.40 Cr). Full-Year 12-Month Target (FY26): ₹32,50,00,000 (₹32.50 Cr).",
                            "<b>East Region (Regional Manager: Subhash Chatterjee):</b> Key hubs include Kolkata, Bhubaneswar, Patna, Guwahati, Ranchi, and Siliguri. Standard Monthly Target: ₹1,75,00,000 (₹1.75 Cr). October 2026 Festive Target: ₹2,25,00,000 (₹2.25 Cr). Full-Year 12-Month Target (FY26): ₹21,50,00,000 (₹21.50 Cr).",
                            "<b>Central Region (Regional Manager: Rajendra Verma):</b> Key hubs include Bhopal, Indore, Raipur, Jabalpur, Gwalior, and Ujjain. Standard Monthly Target: ₹1,60,00,000 (₹1.60 Cr). October 2026 Festive Target: ₹1,85,00,000 (₹1.85 Cr). Full-Year 12-Month Target (FY26): ₹19,50,00,000 (₹19.50 Cr).",
                        ],
                    },
                ],
                [
                    {
                        "heading": "2. Regional Target Matrix & Performance Tiers",
                        "paragraphs": [
                            "Regional performance is graded monthly and quarterly using Target Achievement (%): Exceeding Expectations (>= 105%), On Track (100% - 104.9%), Watchlist (90% - 99.9%), and Intervention Required (< 90%).",
                        ],
                        "table": [
                            ["Region", "Regional Manager", "Standard Monthly Target", "Oct 2026 Festive Target", "12-Month FY26 Target"],
                            ["West", "Neha Joshi", "₹3.25 Cr", "₹3.90 Cr", "₹40.50 Cr"],
                            ["North", "Arjun Mehta", "₹2.75 Cr", "₹3.50 Cr", "₹34.50 Cr"],
                            ["South", "Lakshmi Subramanian", "₹2.65 Cr", "₹3.40 Cr", "₹32.50 Cr"],
                            ["East", "Subhash Chatterjee", "₹1.75 Cr", "₹2.25 Cr", "₹21.50 Cr"],
                            ["Central", "Rajendra Verma", "₹1.60 Cr", "₹1.85 Cr", "₹19.50 Cr"],
                        ],
                    },
                ],
            ],
        ),
        (
            "Sales_Guidelines.pdf",
            "BharatCommerce India Pvt. Ltd. — Commercial Sales & Governance Guidelines",
            "Document ID: POL-GUIDE-2026 | Operational Playbook for Sales & BI Teams",
            [
                [
                    {
                        "heading": "1. Seasonal Playbook & Payment Standards",
                        "paragraphs": [
                            "<b>Diwali & Festive Quarter (October – November):</b> Inventory for high-velocity Electronics and Appliances must be staged 3 weeks ahead in Mumbai, Delhi NCR, and Bengaluru fulfillment centers. Consumer UPI checkout capacity must be prioritized.",
                            "<b>Financial Year-End Closing (March):</b> Enterprise and Corporate teams run annual procurement refresh cycles in March, leveraging NEFT/RTGS invoicing for bulk orders.",
                            "<b>Accepted Indian Payment Rails:</b> UPI (instant settlement for orders up to ₹1,00,000), Net Banking, Credit Card, Debit Card, NEFT/RTGS (preferred for B2B invoices above ₹1,00,000), and Cash on Delivery (retail orders below ₹50,000).",
                        ],
                    },
                ],
                [
                    {
                        "heading": "2. Reporting Governance & Data Integrity",
                        "paragraphs": [
                            "All management sales reports must undergo human review and explicit approval before external circulation.",
                            "Analysts must separate verified database facts from strategic recommendations and cite official policy documents whenever referencing targets, discount caps, or return thresholds.",
                            "Customer PII and internal database credentials must never be exposed in management summaries.",
                        ],
                    },
                ],
            ],
        ),
    ]

    generated: Dict[str, Path] = {}
    for filename, title, subtitle, pages in specs:
        target = settings.documents_dir / filename
        if target.exists() and not force:
            generated[filename] = target
        else:
            generated[filename] = _build_pdf(filename, title, subtitle, pages)
    return generated
