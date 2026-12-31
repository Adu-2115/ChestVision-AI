import io
import asyncio
import logging
from xml.sax.saxutils import escape
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)

from src.models.serving import is_flagged
from app import db
from app import report_token
from app.concurrency import general_executor

router = APIRouter()
logger = logging.getLogger("chestvision.report")


def generate_pdf(report: dict) -> bytes:
    """
    Builds a styled PDF report using ReportLab, entirely in memory — no
    file is written to disk, so there's no shared path between requests
    and nothing to clean up. Text fields are XML-escaped before being
    passed to Paragraph(), since ReportLab parses a small amount of
    markup (<b>, <i>, ...) out of Paragraph text: unescaped report
    content containing '<', '&', or similar could otherwise break PDF
    rendering or alter formatting unexpectedly.
    """
    buffer = io.BytesIO()
    doc  = SimpleDocTemplate(buffer, pagesize=A4,
                              topMargin=0.75*inch, bottomMargin=0.75*inch)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'Title', parent=styles['Heading1'],
        fontSize=16, textColor=colors.HexColor('#1a5276'),
        spaceAfter=6
    )
    heading_style = ParagraphStyle(
        'Heading', parent=styles['Heading2'],
        fontSize=12, textColor=colors.HexColor('#2874a6'),
        spaceBefore=12, spaceAfter=4
    )
    body_style = ParagraphStyle(
        'Body', parent=styles['Normal'],
        fontSize=10, leading=14, spaceAfter=6
    )
    disclaimer_style = ParagraphStyle(
        'Disclaimer', parent=styles['Normal'],
        fontSize=8, textColor=colors.red,
        leading=12, spaceAfter=6
    )

    story = []

    story.append(Paragraph('ChestVision AI', title_style))
    story.append(Paragraph('Chest X-Ray Analysis Report', styles['Heading2']))
    story.append(HRFlowable(width='100%', thickness=1,
                             color=colors.HexColor('#2874a6')))
    story.append(Spacer(1, 0.1*inch))

    meta_data = [
        ['Report ID',   report['report_id']],
        ['Generated',   report['generated_at']],
        ['Patient ID',  report['patient_id']],
        ['Image',       report['image_filename']],
    ]
    meta_table = Table(meta_data, colWidths=[1.5*inch, 4.5*inch])
    meta_table.setStyle(TableStyle([
        ('FONTSIZE',    (0, 0), (-1, -1), 9),
        ('TEXTCOLOR',   (0, 0), (0, -1), colors.HexColor('#2874a6')),
        ('FONTNAME',    (0, 0), (0, -1), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.15*inch))

    story.append(Paragraph('Predictions', heading_style))
    pred_rows = [['Disease', 'Confidence', 'Status']]
    for p in report['all_predictions']:
        pct    = f"{p['probability']*100:.1f}%"
        status = 'POSITIVE' if is_flagged(p) else 'negative'
        pred_rows.append([p['disease'], pct, status])

    pred_table = Table(pred_rows, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
    pred_table.setStyle(TableStyle([
        ('BACKGROUND',  (0, 0), (-1, 0), colors.HexColor('#2874a6')),
        ('TEXTCOLOR',   (0, 0), (-1, 0), colors.white),
        ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, -1), 10),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1),
         [colors.HexColor('#eaf4fb'), colors.white]),
        ('GRID',        (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ('ALIGN',       (1, 0), (-1, -1), 'CENTER'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING',  (0, 0), (-1, -1), 6),
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 0.1*inch))

    story.append(Paragraph('Findings', heading_style))
    story.append(Paragraph(escape(report['findings']), body_style))

    story.append(Paragraph('Impression', heading_style))
    story.append(Paragraph(escape(report['impression']), body_style))

    story.append(Paragraph('Recommendations', heading_style))
    for rec in report['recommendations']:
        story.append(Paragraph(f"• {escape(rec)}", body_style))

    if report['disease_details']:
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph('Disease Information', heading_style))
        for detail in report['disease_details']:
            story.append(Paragraph(
                f"<b>{escape(detail['disease'])}</b> — {escape(detail['description'])}",
                body_style
            ))
            story.append(Paragraph(
                f"<b>Recommended Specialist:</b> {escape(detail['specialist'])}",
                body_style
            ))

    story.append(Spacer(1, 0.2*inch))
    story.append(HRFlowable(width='100%', thickness=0.5, color=colors.red))
    story.append(Paragraph(escape(report['disclaimer']), disclaimer_style))

    doc.build(story)
    return buffer.getvalue()


@router.get('/scans/{scan_id}/report.pdf')
async def download_scan_report(scan_id: int, token: str = ''):
    """
    Server-side PDF generation from the stored scan — never from
    client-supplied content. `token` must match the HMAC possession
    token returned alongside `scan_db_id` by /api/predict. Unknown
    scan_id and invalid/missing token both return an IDENTICAL 404
    response — deliberately not distinguishing them, so an attacker
    can't use the status code/message to enumerate which scan ids
    exist (a different code per case would be an existence oracle).
    """
    loop = asyncio.get_running_loop()

    if not report_token.verify_token(scan_id, token):
        raise HTTPException(status_code=404, detail="Report not found.")

    scan = await loop.run_in_executor(general_executor, db.get_scan_by_id, scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    try:
        pdf_bytes = await loop.run_in_executor(general_executor, generate_pdf, scan['report'])
    except Exception as e:
        # Full detail logged server-side only — a PDF-rendering failure
        # could otherwise leak internal data shapes or library internals
        # to the client via the error message.
        logger.error(f"PDF generation failed for scan {scan_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Report generation failed. Please try again.")

    return Response(
        content=pdf_bytes,
        media_type='application/pdf',
        headers={'Content-Disposition': f'attachment; filename="ChestVision_Report_{scan_id}.pdf"'},
    )
