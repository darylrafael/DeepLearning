import os
import shutil
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

pdfmetrics.registerFont(TTFont("TimesNewRoman", "C:/Windows/Fonts/times.ttf"))
pdfmetrics.registerFont(TTFont("TimesNewRoman-Bold", "C:/Windows/Fonts/timesbd.ttf"))
pdfmetrics.registerFont(TTFont("TimesNewRoman-Italic", "C:/Windows/Fonts/timesi.ttf"))
pdfmetrics.registerFontFamily(
    "TimesNewRoman",
    normal="TimesNewRoman",
    bold="TimesNewRoman-Bold",
    italic="TimesNewRoman-Italic",
    boldItalic="TimesNewRoman-Bold",
)


class ProgressDocTemplate(BaseDocTemplate):
    """Multi-pass document template that populates TableOfContents from heading flowables."""

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            sname = flowable.style.name
            text = flowable.getPlainText()
            if sname == "TOC_H1":
                self.notify("TOCEntry", (0, text, self.page))
            elif sname == "TOC_H2":
                self.notify("TOCEntry", (1, text, self.page))
            elif sname == "TOC_H3":
                self.notify("TOCEntry", (2, text, self.page))


def _draw_page_number(canvas_obj, doc_obj):
    if doc_obj.page > 1:
        canvas_obj.saveState()
        canvas_obj.setFont("TimesNewRoman", 10)
        canvas_obj.drawCentredString(letter[0] / 2.0, 36, str(doc_obj.page))
        canvas_obj.restoreState()


def _scaled_image(path: str, max_width: float, max_height: float) -> RLImage:
    with PILImage.open(path) as im:
        w_px, h_px = im.size
    ratio = min(max_width / float(w_px), max_height / float(h_px))
    return RLImage(path, width=w_px * ratio, height=h_px * ratio)


def _styled_table(data, col_widths, repeat_rows=1):
    tbl = Table(data, colWidths=col_widths, repeatRows=repeat_rows)
    tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCDCDC")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def build_progress_report_pdf(output_path: str):
    left_m = right_m = 68
    top_m = bottom_m = 64
    doc = ProgressDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=left_m,
        rightMargin=right_m,
        topMargin=top_m,
        bottomMargin=bottom_m,
    )
    frame = Frame(left_m, bottom_m, letter[0] - left_m - right_m, letter[1] - top_m - bottom_m, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=_draw_page_number)])

    content_w = letter[0] - left_m - right_m  # 476 pt
    styles = getSampleStyleSheet()

    # Typography styles matching reference BINUS Progress Report
    cover_header = ParagraphStyle(
        "CoverHeader", parent=styles["Normal"], fontName="TimesNewRoman-Bold",
        fontSize=11.5, leading=16, alignment=TA_CENTER
    )
    cover_title = ParagraphStyle(
        "CoverTitle", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=12.5, leading=18, alignment=TA_CENTER
    )
    cover_label = ParagraphStyle(
        "CoverLabel", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=11, leading=15, alignment=TA_CENTER
    )
    cover_name = ParagraphStyle(
        "CoverName", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=11, leading=16, alignment=2  # right align paired with NIM
    )
    cover_nim = ParagraphStyle(
        "CoverNim", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=11, leading=16, alignment=TA_LEFT
    )

    toc_title_style = ParagraphStyle(
        "TOCTitle", parent=styles["Normal"], fontName="TimesNewRoman-Bold",
        fontSize=14, leading=18, alignment=TA_CENTER, spaceAfter=14
    )
    h1_style = ParagraphStyle(
        "TOC_H1", parent=styles["Normal"], fontName="TimesNewRoman-Bold",
        fontSize=13, leading=17, spaceBefore=12, spaceAfter=5, keepWithNext=True
    )
    h2_style = ParagraphStyle(
        "TOC_H2", parent=styles["Normal"], fontName="TimesNewRoman-Bold",
        fontSize=11.5, leading=15.5, spaceBefore=9, spaceAfter=4, keepWithNext=True
    )
    h3_style = ParagraphStyle(
        "TOC_H3", parent=styles["Normal"], fontName="TimesNewRoman-Bold",
        fontSize=10.5, leading=14, leftIndent=12, spaceBefore=6, spaceAfter=3, keepWithNext=True
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=10.5, leading=14.8, alignment=TA_JUSTIFY, spaceAfter=6
    )
    formula_style = ParagraphStyle(
        "Formula", parent=styles["Normal"], fontName="TimesNewRoman-Italic",
        fontSize=10.2, leading=14.5, alignment=TA_CENTER, spaceBefore=3, spaceAfter=5
    )
    bullet_style = ParagraphStyle(
        "Bullet", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=10.2, leading=14.2, alignment=TA_JUSTIFY, leftIndent=20, firstLineIndent=-10, spaceAfter=4
    )
    sub_bullet_style = ParagraphStyle(
        "SubBullet", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=10.0, leading=13.8, alignment=TA_JUSTIFY, leftIndent=34, firstLineIndent=-10, spaceAfter=3
    )
    caption_style = ParagraphStyle(
        "Caption", parent=styles["Normal"], fontName="TimesNewRoman-Bold",
        fontSize=9.2, leading=12.5, alignment=TA_CENTER, spaceBefore=4, spaceAfter=8
    )
    th_style = ParagraphStyle(
        "TH", parent=styles["Normal"], fontName="TimesNewRoman-Bold",
        fontSize=8.0, leading=10.5, alignment=TA_CENTER
    )
    td_c = ParagraphStyle(
        "TDC", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=7.8, leading=10.2, alignment=TA_CENTER
    )
    td_l = ParagraphStyle(
        "TDL", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=7.8, leading=10.2, alignment=TA_LEFT
    )
    ref_style = ParagraphStyle(
        "Ref", parent=styles["Normal"], fontName="TimesNewRoman",
        fontSize=10.0, leading=14.0, alignment=TA_JUSTIFY, leftIndent=24, firstLineIndent=-24, spaceAfter=6
    )

    def link(url: str) -> str:
        return f'<font color="#1155CC"><u>{url}</u></font>'

    def table_block(tbl, cap_text: str, heading_p=None):
        items = [Spacer(1, 3), tbl, Paragraph(cap_text, caption_style)]
        if heading_p is not None:
            items.insert(0, heading_p)
        return KeepTogether(items)

    def fig_block(img_path: str, max_h: float, cap_text: str, heading_p=None):
        items = [
            Spacer(1, 4),
            _scaled_image(img_path, max_width=content_w, max_height=max_h),
            Paragraph(cap_text, caption_style),
        ]
        if heading_p is not None:
            items.insert(0, heading_p)
        return KeepTogether(items)

    story = []

    # =========================================================================
    # PAGE 1: COVER
    # =========================================================================
    story.append(Spacer(1, 20))
    logo_path = os.path.join(os.path.dirname(__file__), "assets", "logo_binus.png")
    if os.path.exists(logo_path):
        story.append(RLImage(logo_path, width=165, height=165))
    else:
        story.append(Spacer(1, 165))

    story.append(Spacer(1, 22))
    story.append(Paragraph("DEEP LEARNING PROGRESS REPORT", cover_header))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Unsupervised Visual Anomaly Detection for Industrial Quality Inspection: "
        "Comparing Reconstruction and Pretrained Feature Modeling on MVTec AD",
        cover_title,
    ))
    story.append(Spacer(1, 95))
    story.append(Paragraph("Proposed by:", cover_label))
    story.append(Spacer(1, 14))

    authors = [
        [Paragraph("Daryl Rafael Wiguna", cover_name), Paragraph("2802409602", cover_nim)],
        [Paragraph("Khen Gracio Daely", cover_name), Paragraph("2802475390", cover_nim)],
        [Paragraph("Kelvin Yohanes Justinus", cover_name), Paragraph("2802447576", cover_nim)],
    ]
    t_auth = Table(authors, colWidths=[165, 95])
    t_auth.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_auth)
    story.append(Spacer(1, 105))
    story.append(Paragraph("BINUS UNIVERSITY<br/>2026", cover_header))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: LIST OF CONTENTS
    # =========================================================================
    story.append(Paragraph("LIST OF CONTENTS", toc_title_style))
    toc = TableOfContents()
    toc.dotsMinLevel = 99
    toc.tableStyle = TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.0),
    ])
    toc.levelStyles = [
        ParagraphStyle("TOCL0", fontName="TimesNewRoman-Bold", fontSize=10.2, leading=13.0, leftIndent=0, spaceBefore=3),
        ParagraphStyle("TOCL1", fontName="TimesNewRoman", fontSize=9.8, leading=12.0, leftIndent=18),
        ParagraphStyle("TOCL2", fontName="TimesNewRoman", fontSize=9.5, leading=11.5, leftIndent=36),
    ]
    story.append(toc)
    story.append(PageBreak())

    # =========================================================================
    # SECTION 1: INTRODUCTION
    # =========================================================================
    story.append(Paragraph("Introduction", h1_style))

    story.append(Paragraph("1. Problem Statement", h2_style))
    story.append(Paragraph(
        "Manufacturing plants producing pharmaceutical glass vials, ceramic floor tiles, and threaded fasteners require strict "
        "visual inspection so defective parts never reach customers. Many assembly lines still rely on manual checks by human operators. "
        "Long shifts cause visual fatigue, concentration drops, and inconsistent rejection standards across inspectors.",
        body_style,
    ))
    story.append(Paragraph(
        "Conventional supervised computer vision models, such as multi-class CNN classifiers or YOLO object detectors, struggle in mature "
        "factories because physical defects are rare (Bergmann et al., 2021). Gathering and labeling thousands of examples for every failure "
        "mode halts production and increases cost. Supervised detectors also assume a closed-world label space, so novel micro-scratches, "
        "chemical spots, or stripped threads unseen during training are routinely misclassified as normal.",
        body_style,
    ))
    story.append(Paragraph(
        "Classical shallow anomaly detectors, such as One-Class SVM (Scholkopf et al., 2001) or Isolation Forest (Liu et al., 2008), "
        "are typically fitted on hand-engineered descriptors because shallow estimators degrade on high-dimensional raw pixels without "
        "feature extraction (Ruff et al., 2021). Unsupervised Deep Learning overcomes both constraints by learning only from defect-free "
        "images: Convolutional Autoencoders (CAE) learn nominal reconstruction (Bergmann et al., 2019b), while pretrained ResNet-18 models "
        "(He et al., 2016) power density modeling in PaDiM (Defard et al., 2021) and memory-bank retrieval in PatchCore (Roth et al., 2022). "
        "However, few studies compare all three paradigms together against a deep-feature classical baseline under an identical validation "
        "protocol with paired statistical tests across distinct industrial geometries.",
        body_style,
    ))

    story.append(Paragraph("2. Target User/Stakeholder", h2_style))
    story.append(Paragraph(
        "Primary target users are factory quality-control operators and production supervisors who need a rapid Automated Optical "
        "Inspection (AOI) aid. Through an interactive Streamlit web dashboard, operators inspect incoming product photos, verify PASS/REJECT "
        "decisions, adjust sensitivity thresholds, and examine heatmaps pinpointing suspicious surface areas.",
        body_style,
    ))
    story.append(Paragraph(
        "Broader stakeholders include manufacturing engineers evaluating deployment compute budgets on CPU hardware without GPUs. Because "
        "this is an academic prototype, initial usability testing will be conducted with 6 to 8 BINUS student peers and laboratory "
        "teaching assistants acting as simulated line operators.",
        body_style,
    ))

    story.append(Paragraph("3. Problem Objectives", h2_style))
    story.append(Paragraph("The objectives of this project are:", body_style))
    for idx, txt in enumerate([
        "Build a leakage-free unsupervised pipeline with a fixed 85/15 nominal split across bottle, tile, and screw categories.",
        "Compare three deep anomaly architectures (CAE, PaDiM, PatchCore) and one classical baseline (OC-SVM on deep embeddings) using unified Gaussian smoothing and 95% paired bootstrap confidence intervals.",
        "Measure real operational trade-offs, including Per-Region Overlap (PRO), factory-prior precision (0.01% defect rate), and Intel CPU inference latency.",
        "Deploy all calibrated models into a Streamlit AOI prototype and evaluate usability via the System Usability Scale (SUS).",
    ], start=1):
        story.append(Paragraph(f"{idx}. {txt}", bullet_style))

    # =========================================================================
    # SECTION 2: DATASET AND DATA PREPARATION
    # =========================================================================
    story.append(Paragraph("Dataset and Data Preparation", h1_style))

    story.append(Paragraph("1. Dataset Source and Characteristics", h2_style))
    t1_data = [
        [Paragraph("Data Aspect", th_style), Paragraph("Description", th_style)],
        [Paragraph("Source", td_l), Paragraph(
            "MVTec Anomaly Detection (MVTec AD) benchmark released by MVTec Software GmbH "
            f"({link('https://www.mvtec.com/company/research/datasets/mvtec-ad')}) and mirrored on Kaggle "
            f"({link('https://www.kaggle.com/datasets/ipythonx/mvtec-ad')}) under CC BY-NC-SA 4.0 (Bergmann et al., 2019a, 2021).", td_l
        )],
        [Paragraph("Selected Categories", td_l), Paragraph(
            "Three domains representing distinct industrial inspection challenges:<br/>"
            "- Bottle (bottle): rigid cylindrical pharmaceutical glass containers (aligned orientation).<br/>"
            "- Tile (tile): glazed ceramic marble tiles (stochastic texture without fixed alignment).<br/>"
            "- Screw (screw): threaded metal fasteners (random planar rotation angles and fine threads).", td_l
        )],
        [Paragraph("Content & Labels", td_l), Paragraph(
            "High-resolution PNG images (900x900 to 1024x1024 px). Training folders hold strictly defect-free (nominal) items. "
            "Test folders hold nominal items plus 13 defect classes (3 bottle, 5 tile, 5 screw) with pixel-level binary ground-truth masks.", td_l
        )],
    ]
    story.append(table_block(_styled_table(t1_data, [105, content_w - 105]), "Table 1. Dataset sources and characteristics"))

    story.append(Paragraph("2. Dataset Distribution and Quality", h2_style))
    story.append(Paragraph(
        "Across all three categories, the selected subset totals 1,119 images: 759 nominal training samples and 360 test samples (94 good, "
        "266 defective). Table 2 lists exact counts and defect sub-types per category.",
        body_style,
    ))
    t2_data = [
        [Paragraph("Category", th_style), Paragraph("Nominal Train", th_style), Paragraph("Test Good", th_style),
         Paragraph("Test Defect", th_style), Paragraph("Defect Sub-Types", th_style)],
        [Paragraph("Bottle", td_l), Paragraph("209", td_c), Paragraph("20", td_c), Paragraph("63", td_c),
         Paragraph("broken_large, broken_small, contamination (75.90% defective)", td_l)],
        [Paragraph("Tile", td_l), Paragraph("230", td_c), Paragraph("33", td_c), Paragraph("84", td_c),
         Paragraph("crack, glue_strip, gray_stroke, oil, rough (71.79% defective)", td_l)],
        [Paragraph("Screw", td_l), Paragraph("320", td_c), Paragraph("41", td_c), Paragraph("119", td_c),
         Paragraph("manipulated_front, scratch_head, scratch_neck, thread_side, thread_top (74.38% defective)", td_l)],
        [Paragraph("Total", td_l), Paragraph("759", td_c), Paragraph("94", td_c), Paragraph("266", td_c),
         Paragraph("1,119 total images across 13 defect morphologies", td_l)],
    ]
    story.append(table_block(_styled_table(t2_data, [58, 66, 56, 60, content_w - 240]), "Table 2. Dataset composition across categories"))

    story.append(Paragraph("3. Data Preprocessing", h2_style))
    story.append(Paragraph(
        "Every image is resized to 224x224 pixels using bilinear interpolation, while binary ground-truth masks are resized with nearest-neighbor "
        "interpolation and thresholded strictly above 0.5 so mask edges remain binary {0, 1}. Two separate normalization streams are applied "
        "according to model requirements:",
        body_style,
    ))
    story.append(Paragraph(
        "- <b>ResNet-18 Stream (OC-SVM, PaDiM, PatchCore):</b> RGB tensors in [0, 1] are standardized using ImageNet statistics "
        "(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]) to match pretrained convolutional filters.", bullet_style
    ))
    story.append(Paragraph(
        "- <b>Autoencoder Stream (CAE):</b> RGB tensors remain scaled strictly in [0, 1] without ImageNet shift. This aligns input pixel "
        "dynamic ranges with the decoder Sigmoid output [0, 1] and Structural Similarity (SSIM) dynamic range (data_range = 1.0) without clipping.", bullet_style
    ))
    story.append(Paragraph(
        "No random geometric or color augmentations are applied to nominal training data because random shifts would distort canonical "
        "bottle alignment and alter surface color textures required to spot faint oil or chemical contamination.",
        body_style,
    ))

    story.append(Paragraph("4. Train / Validation / Test Split", h2_style))
    story.append(Paragraph(
        "To eliminate hyperparameter selection leakage, nominal training images are split deterministically with Seed 42 (np.random.RandomState(42)) "
        "into 85% Training Fit and 15% Nominal Validation Hold-Out. This split is shared identically by every model. Validation samples are "
        "used solely for CAE early stopping and calibrating the operational threshold tau* (95th percentile of nominal validation scores). "
        "Test sets stay untouched until single-pass final evaluation.",
        body_style,
    ))
    t3_data = [
        [Paragraph("Category", th_style), Paragraph("Train Fit (85%)", th_style), Paragraph("Val Nominal (15%)", th_style),
         Paragraph("Test Good / Defect", th_style), Paragraph("Use of Partition", th_style)],
        [Paragraph("Bottle", td_l), Paragraph("178", td_c), Paragraph("31", td_c), Paragraph("20 / 63 (83)", td_c),
         Paragraph("Fit models / early stop + tau* / final eval", td_l)],
        [Paragraph("Tile", td_l), Paragraph("196", td_c), Paragraph("34", td_c), Paragraph("33 / 84 (117)", td_c),
         Paragraph("Fit models / early stop + tau* / final eval", td_l)],
        [Paragraph("Screw", td_l), Paragraph("272", td_c), Paragraph("48", td_c), Paragraph("41 / 119 (160)", td_c),
         Paragraph("Fit models / early stop + tau* / final eval", td_l)],
    ]
    story.append(table_block(_styled_table(t3_data, [64, 76, 84, 92, content_w - 316]), "Table 3. Fixed Seed 42 train / validation / test split"))

    story.append(Paragraph("5. Dataset Limitations", h2_style))
    for lim in [
        "<b>High artificial defect prevalence:</b> Test sets contain 71.79% to 75.90% defective items, far above real manufacturing lines (~0.01%). Raw precision hides false-alarm risks, so we report empirical FPR and prior-adjusted factory precision at pi = 0.01%.",
        "<b>Small nominal validation and good test counts:</b> Hold-out validation holds 31 to 48 images (95th percentile rests on the top 2 to 3 scores), and bottle test-good holds only 20 images (1 false alarm equals 5% FPR). Single-seed FPR therefore fluctuates discretely between 0/20 and 1/20.",
        "<b>Downsampling resolution loss on screw:</b> Shrinking 1024x1024 screw captures to 224x224 reduces microscopic head scratches and thread burrs to roughly 1 to 3 pixels.",
        "<b>Random screw rotation vs. aligned assumptions:</b> Screws appear at arbitrary angles on the tray, directly penalizing position-dependent Gaussian models like PaDiM.",
        "<b>Studio lighting bias:</b> Controlled lighting and clean backgrounds lack conveyor vibration, glare, and ambient illumination shifts seen in live factories.",
    ]:
        story.append(Paragraph(f"- {lim}", bullet_style))

    # =========================================================================
    # SECTION 3: DEEP LEARNING FUNDAMENTALS AND MODEL
    # =========================================================================
    story.append(Paragraph("Deep Learning Fundamentals and Model", h1_style))

    story.append(Paragraph("1. Selected Architecture", h2_style))
    story.append(Paragraph(
        "We compare four models spanning three paradigms: a classical kernel detector on frozen deep embeddings (One-Class SVM), a "
        "from-scratch generative reconstruction baseline (CAE), and two pretrained feature-reuse models (PaDiM and PatchCore). For fair "
        "comparison, all spatial anomaly maps are bilinearly upsampled to 224x224, smoothed with an identical separable 2D Gaussian kernel "
        "(sigma = 4.0, 33x33), and summarized per image using the global spatial maximum S = max_{(u,v)} M_smoothed(u,v).",
        body_style,
    ))
    t4_data = [
        [Paragraph("Role", th_style), Paragraph("Model", th_style), Paragraph("Params (Trainable)", th_style),
         Paragraph("Feature Dim / Latent", th_style), Paragraph("Reason for Selection", th_style)],
        [Paragraph("DL Proposed", td_l), Paragraph("PatchCore (ResNet-18)", td_l), Paragraph("2.78 M (0)", td_c),
         Paragraph("L2+L3 (384-d, 10% coreset)", td_c), Paragraph("Strongest rotation-invariant localization via nearest-neighbor memory lookup", td_l)],
        [Paragraph("DL Parametric", td_l), Paragraph("PaDiM (ResNet-18)", td_l), Paragraph("2.78 M (0)", td_c),
         Paragraph("L1-L3 (448 -> 100-d)", td_c), Paragraph("Compact Gaussian model per grid position; tests aligned vs. rotated surfaces", td_l)],
        [Paragraph("DL Baseline", td_l), Paragraph("Conv Autoencoder (CAE)", td_l), Paragraph("1.91 M (1.91 M)", td_c),
         Paragraph("Bottleneck 7x7xz (z=64)", td_c), Paragraph("From-scratch pixel reconstruction baseline trained purely on nominal images", td_l)],
        [Paragraph("ML Baseline", td_l), Paragraph("One-Class SVM (RBF)", td_l), Paragraph("11.18 M (0)", td_c),
         Paragraph("GAP 512-d vector", td_c), Paragraph("Checks if shallow RBF boundary works on pretrained ResNet-18 embeddings", td_l)],
        [Paragraph("Neg Control", td_l), Paragraph("Random-Init ResNet-18", td_l), Paragraph("2.78 M (0)", td_c),
         Paragraph("Unpretrained weights", td_c), Paragraph("Proves PaDiM and PatchCore gains rely on ImageNet representation reuse", td_l)],
    ]
    story.append(table_block(_styled_table(t4_data, [62, 92, 68, 86, content_w - 308]), "Table 4. Selected models and baseline comparisons"))

    story.append(Paragraph(
        "<b>Pretrained Backbone Origin and Freezing Strategy:</b> OC-SVM, PaDiM, and PatchCore load ResNet-18 pretrained on ImageNet-1K "
        "(roughly 1.28 million natural images across 1,000 object classes, containing no factory defects; He et al., 2016). All ResNet-18 "
        "convolutional and BatchNorm layers are kept strictly frozen (requires_grad = False). Instead of fine-tuning and risking collapse "
        "or overfitting on 178 to 272 normal images, PaDiM freezes Layers 1-3 (single-pass covariance fitting) and PatchCore freezes Layers 2-3 "
        "(3x3 neighborhood pooling + greedy coreset sampling). Only CAE updates gradient weights from scratch across all 5 encoder and 5 "
        "decoder stages (Table 5).",
        body_style,
    ))
    t5_data = [
        [Paragraph("Model", th_style), Paragraph("Pretraining Data", th_style), Paragraph("Frozen Layers", th_style),
         Paragraph("Trainable / Fitted State", th_style)],
        [Paragraph("Conv Autoencoder", td_l), Paragraph("None (Random init from scratch)", td_l), Paragraph("None", td_c),
         Paragraph("All 5 Conv encoder + 5 ConvTranspose decoder stages (AdamW / SGD)", td_l)],
        [Paragraph("PaDiM", td_l), Paragraph("ImageNet-1K (1.28M images)", td_l), Paragraph("Conv1 + Layer 1, 2, 3", td_c),
         Paragraph("Non-gradient 1-pass per-position Gaussian mean and (Sigma + eps*I)^-1", td_l)],
        [Paragraph("PatchCore", td_l), Paragraph("ImageNet-1K (1.28M images)", td_l), Paragraph("Conv1 + Layer 1, 2, 3", td_c),
         Paragraph("Non-gradient 1-pass 10% k-Center greedy coreset memory bank", td_l)],
        [Paragraph("One-Class SVM", td_l), Paragraph("ImageNet-1K (1.28M images)", td_l), Paragraph("Full ResNet-18 up to GAP", td_c),
         Paragraph("StandardScaler + RBF Support Vector boundary (nu = 0.05)", td_l)],
    ]
    story.append(table_block(_styled_table(t5_data, [82, 118, 92, content_w - 292]), "Table 5. Pretraining origin and frozen vs. trainable layers"))

    story.append(Paragraph("2. Model Components (Loss Function, Optimizer)", h2_style))
    story.append(Paragraph(
        "<b>CAE Loss Functions:</b> The default CAE optimizes an equal blend of pixel-wise Mean Squared Error and Structural Similarity "
        "(Wang et al., 2004; Bergmann et al., 2019b) on [0, 1] Sigmoid reconstructions:",
        body_style,
    ))
    story.append(Paragraph("L_CAE = 0.5 * MSE(x, x_hat) + 0.5 * (1 - SSIM(x, x_hat))", formula_style))
    story.append(Paragraph(
        "Here x and x_hat lie in [0, 1] with SSIM window 11x11 (sigma = 1.5, data_range = 1.0). During testing, pixel error averages squared "
        "RGB differences: M_CAE(u,v) = (1/3) sum_c (x_{c,u,v} - x_hat_{c,u,v})^2.",
        body_style,
    ))
    story.append(Paragraph(
        "<b>PaDiM & PatchCore Scoring:</b> PaDiM computes per-position Mahalanobis distance d_M(x_{ij}) = sqrt((f_{ij} - mu_{ij})^T "
        "(Sigma_{ij} + eps*I)^-1 (f_{ij} - mu_{ij})) (Defard et al., 2021). PatchCore selects 10% core patches via 128-dim projected k-Center "
        "greedy subsampling and computes minimum Euclidean distance s(p) = min_{m in M} ||phi(p) - m||_2 (Roth et al., 2022).",
        body_style,
    ))
    story.append(Paragraph(
        "<b>Optimizer:</b> CAE uses AdamW (Loshchilov & Hutter, 2019) with learning rate 1e-3 and decoupled weight decay 1e-4, applying "
        "weight decay directly to weights rather than adaptive gradient moments.",
        body_style,
    ))
    t6_data = [
        [Paragraph("Component", th_style), Paragraph("CAE (Default Baseline)", th_style),
         Paragraph("PaDiM / PatchCore", th_style), Paragraph("One-Class SVM", th_style)],
        [Paragraph("Input & Output", td_l), Paragraph("3x224x224 [0,1] -> Recon [0,1] + Map", td_l),
         Paragraph("3x224x224 ImageNet -> Anomaly Map", td_l), Paragraph("512-d GAP -> Global Score", td_l)],
        [Paragraph("Loss / Objective", td_l), Paragraph("0.5*MSE + 0.5*(1 - SSIM)", td_c),
         Paragraph("Closed-form Gauss / Greedy Coreset", td_c), Paragraph("RBF Margin (nu = 0.05)", td_c)],
        [Paragraph("Optimizer", td_l), Paragraph("AdamW (wd = 1e-4)", td_c),
         Paragraph("N/A (1-pass fit)", td_c), Paragraph("QP Solver", td_c)],
        [Paragraph("Learning Rate", td_l), Paragraph("1e-3 (constant)", td_c), Paragraph("N/A", td_c), Paragraph("N/A", td_c)],
        [Paragraph("Batch Size", td_l), Paragraph("16", td_c), Paragraph("32", td_c), Paragraph("32 (extract)", td_c)],
        [Paragraph("Epochs", td_l), Paragraph("Up to 100 (Early stop patience 10)", td_c),
         Paragraph("1 pass", td_c), Paragraph("1 pass + QP", td_c)],
    ]
    story.append(table_block(_styled_table(t6_data, [84, 150, 134, content_w - 368]), "Table 6. Model training and fitting specifications"))

    story.append(Paragraph("3. Why the Model was Selected", h2_style))
    for idx, why in enumerate([
        "<b>Conv Autoencoder (z = 64):</b> A 7x7x64 bottleneck provides roughly 48x spatial-channel compression, preventing trivial identity copying while remaining lightweight (~46-59 ms on Intel CPU). Combining SSIM penalizes structural distortion better than pure L2 loss.",
        "<b>ResNet-18 Backbone (2.78M truncated params):</b> Lighter backbones avoid overfitting small datasets (178-272 images) and keep CPU inference well under 500 ms. Heavier backbones like WideResNet-50 multiply memory bank distance latency on CPU.",
        "<b>PaDiM (D = 100, eps = 1e-2):</b> Concatenated Layer 1-3 depth (448) exceeds nominal training image counts, causing rank-deficient covariances. Subsampling 100 channels plus diagonal eps*I ensures invertible covariance matrices.",
        "<b>PatchCore (10% Greedy Coreset, 3x3 Pool):</b> Position-locked Gaussians break when parts rotate arbitrarily. PatchCore retrieves nearest nominal patches anywhere in the tray while cutting memory by 90% via k-Center subsampling.",
        "<b>Excluded Alternatives:</b> Supervised CNNs and YOLO require multi-class defect training labels absent in real lines; standard Isolation Forest on 150,528 raw pixels fails without spatial feature extraction.",
    ], start=1):
        story.append(Paragraph(f"{idx}) {why}", bullet_style))

    # =========================================================================
    # SECTION 4: EXPERIMENTAL METHODOLOGY
    # =========================================================================
    story.append(Paragraph("Experimental Methodology", h1_style))

    story.append(Paragraph("1. Research Questions", h2_style))
    for rq in [
        "How do PatchCore, PaDiM, CAE, and OC-SVM compare on aligned (bottle), stochastic (tile), and rotated (screw) inspection?",
        "Are Image AUROC and Pixel AUROC gains across paradigms statistically significant under 95% paired stratified bootstrap tests?",
        "How sensitive are CAE (LR, SGD, MSE, bottleneck), PaDiM (epsilon, D), and PatchCore (coreset ratio, pooling) to single-factor changes?",
        "How severely do ImageNet weight removal (Random Init) and real factory defect priors (pi = 0.01%) impact deployment reliability?",
    ]:
        story.append(Paragraph(f"- {rq}", bullet_style))

    story.append(Paragraph("2. Experimental Scenarios and Variables", h2_style))
    story.append(Paragraph(
        "Figure 1 illustrates our unified experimental pipeline. Every run evaluates the identical Seed 42 split, 33x33 Gaussian smoothing, "
        "and 95th-percentile threshold calibration so differences trace directly to the varied factor (Table 7).",
        body_style,
    ))
    t7_data = [
        [Paragraph("Type", th_style), Paragraph("Variables", th_style)],
        [Paragraph("Independent", td_l), Paragraph(
            "- Model architecture (OC-SVM, CAE, PaDiM, PatchCore) and backbone initialization (ImageNet vs. Random Init)<br/>"
            "- CAE optimization (AdamW 1e-3, AdamW 1e-4, SGD 1e-2), loss (MSE+SSIM vs. Pure MSE), bottleneck z (32, 64, 128)<br/>"
            "- PaDiM regularization eps (1e-1, 1e-2, 1e-3) and channel dimension D (50, 100, 200)<br/>"
            "- PatchCore coreset ratio (1%, 5%, 10%) and spatial neighborhood pooling (1x1 vs. 3x3)", td_l
        )],
        [Paragraph("Dependent", td_l), Paragraph(
            "Image AUROC, Pixel AUROC, PRO (<= 0.3), TPR, FPR, F1, Factory Precision (pi = 0.01%), Fit/Train Time, Params, CPU Latency", td_l
        )],
        [Paragraph("Control", td_l), Paragraph(
            "Seed 42 85/15 split, 224x224 resizing, 33x33 Gaussian smoothing (sigma=4), max spatial score, NVIDIA T4 & Intel CPU hardware", td_l
        )],
    ]
    story.append(table_block(_styled_table(t7_data, [82, content_w - 82]), "Table 7. Experimental variables"))

    fig0_path = os.path.join(os.path.dirname(__file__), "assets", "fig0_experimental_pipeline.png")
    story.append(fig_block(fig0_path, 215, "Figure 1. Experimental Pipeline"))

    t8_data = [
        [Paragraph("Group", th_style), Paragraph("Factor Varied", th_style), Paragraph("Tested Values", th_style), Paragraph("Default Baseline", th_style)],
        [Paragraph("S1 CAE Opt", td_l), Paragraph("LR & Optimizer", td_l), Paragraph("AdamW 1e-3, 1e-4; SGD 1e-2 (m=0.9)", td_l), Paragraph("AdamW 1e-3, wd 1e-4", td_c)],
        [Paragraph("S2 CAE Loss", td_l), Paragraph("Objective", td_l), Paragraph("MSE+SSIM vs. Pure MSE", td_l), Paragraph("MSE+SSIM (alpha=0.5)", td_c)],
        [Paragraph("S3 CAE Cap", td_l), Paragraph("Bottleneck z", td_l), Paragraph("32, 64, 128", td_l), Paragraph("z = 64", td_c)],
        [Paragraph("S4 PaDiM", td_l), Paragraph("eps & D", td_l), Paragraph("eps in {1e-1, 1e-2, 1e-3}; D in {50, 100, 200}", td_l), Paragraph("D = 100, eps = 1e-2", td_c)],
        [Paragraph("S5 PatchCore", td_l), Paragraph("Ratio & Pool", td_l), Paragraph("Ratio {1%, 5%, 10%}; Pool {1x1, 3x3}", td_l), Paragraph("10%, Pool 3x3", td_c)],
        [Paragraph("S6 Pretrain", td_l), Paragraph("Init Weights", td_l), Paragraph("ImageNet vs. Random Init (ResNet-18)", td_l), Paragraph("ImageNet Pretrained", td_c)],
    ]
    story.append(table_block(_styled_table(t8_data, [72, 74, 210, content_w - 356]), "Table 8. Single-factor experiment grids"))

    t9_data = [
        [Paragraph("ID", th_style), Paragraph("Variable Changed", th_style), Paragraph("Baseline -> New Value", th_style), Paragraph("Why Tested", th_style)],
        [Paragraph("B0", td_c), Paragraph("Classical Base", td_l), Paragraph("Frozen ResNet-18 GAP + RBF OC-SVM", td_l), Paragraph("Reference shallow detector on deep features", td_l)],
        [Paragraph("C1", td_c), Paragraph("CAE Default", td_l), Paragraph("AdamW 1e-3, MSE+SSIM, z=64 (3 seeds)", td_l), Paragraph("Reference from-scratch reconstruction baseline", td_l)],
        [Paragraph("E1", td_c), Paragraph("CAE LR", td_l), Paragraph("1e-3 -> 1e-4", td_l), Paragraph("Check convergence stability at lower step size", td_l)],
        [Paragraph("E2", td_c), Paragraph("CAE Optimizer", td_l), Paragraph("AdamW -> SGD (lr=1e-2, mom=0.9)", td_l), Paragraph("Compare momentum SGD vs. adaptive AdamW", td_l)],
        [Paragraph("E3", td_c), Paragraph("CAE Loss", td_l), Paragraph("MSE+SSIM -> Pure MSE", td_l), Paragraph("Measure impact of SSIM structural penalty", td_l)],
        [Paragraph("E4", td_c), Paragraph("CAE Capacity", td_l), Paragraph("z=64 -> z=128", td_l), Paragraph("Test defect over-generalization risk", td_l)],
        [Paragraph("E5", td_c), Paragraph("CAE Capacity", td_l), Paragraph("z=64 -> z=32", td_l), Paragraph("Test texture blur from tight bottleneck", td_l)],
        [Paragraph("E6", td_c), Paragraph("PaDiM Default", td_l), Paragraph("D=100, eps=1e-2 (3 channel seeds)", td_l), Paragraph("Primary parametric spatial Gaussian baseline", td_l)],
        [Paragraph("E7", td_c), Paragraph("PaDiM Offset", td_l), Paragraph("eps=1e-2 -> 1e-1, 1e-3", td_l), Paragraph("Balance covariance conditioning vs. smoothing", td_l)],
        [Paragraph("E8", td_c), Paragraph("PaDiM Dim", td_l), Paragraph("D=100 -> 50, 200", td_l), Paragraph("Trade-off between richness and memory/fit cost", td_l)],
        [Paragraph("E9", td_c), Paragraph("PatchCore Def.", td_l), Paragraph("10% greedy coreset, 3x3 pool (3 seeds)", td_l), Paragraph("Proposed rotation-invariant memory benchmark", td_l)],
        [Paragraph("E10", td_c), Paragraph("Coreset Ratio", td_l), Paragraph("10% -> 1%, 5%", td_l), Paragraph("Measure AUROC retention at 10x smaller memory", td_l)],
        [Paragraph("E11", td_c), Paragraph("PatchCore Pool", td_l), Paragraph("3x3 -> 1x1", td_l), Paragraph("Check sharp 1-3px screw scratch preservation", td_l)],
        [Paragraph("E12", td_c), Paragraph("Pretraining", td_l), Paragraph("ImageNet -> Random Init (PaDiM & PC)", td_l), Paragraph("Negative control isolating transfer learning gain", td_l)],
    ]
    story.append(table_block(_styled_table(t9_data, [30, 82, 168, content_w - 280]), "Table 9. Baseline and individual experiment scenarios (B0, C1, E1-E12)"))

    # =========================================================================
    # SECTION 4.3: RESULTS
    # =========================================================================
    story.append(Paragraph("3. Results", h2_style))
    story.append(Paragraph(
        "All 72 runs (24 CAE training runs plus 48 OC-SVM, PaDiM, PatchCore, and ablation runs) executed on Google Colab NVIDIA T4 GPU, "
        "followed by local Intel CPU inference profiling. Primary defaults use 3 seeds (42, 43, 44). To prevent small-sample 0/20 false-alarm "
        "distortions, Factory Precision at pi = 0.01% uses pooled 3-seed TPR and FPR.",
        body_style,
    ))

    story.append(Paragraph("1) Primary Multi-Category Benchmark (Default Configurations)", h3_style))
    t10_data = [
        [Paragraph("Cat", th_style), Paragraph("Model", th_style), Paragraph("Image AUROC", th_style),
         Paragraph("Pixel AUROC", th_style), Paragraph("PRO (<=0.3)", th_style), Paragraph("TPR / FPR", th_style),
         Paragraph("Fact. Prec", th_style), Paragraph("Fit (T4)", th_style), Paragraph("CPU ms", th_style)],
        [Paragraph("Bottle", td_l), Paragraph("OC-SVM", td_l), Paragraph("0.9905", td_c), Paragraph("N/A", td_c), Paragraph("N/A", td_c), Paragraph("0.984 / 0.100", td_c), Paragraph("0.10%", td_c), Paragraph("7.8s", td_c), Paragraph("112.2", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("CAE (C1)", td_l), Paragraph("0.9066 +- 0.007", td_c), Paragraph("0.9062 +- 0.013", td_c), Paragraph("0.7067 +- 0.015", td_c), Paragraph("0.672 / 0.033", td_c), Paragraph("0.20%", td_c), Paragraph("689.2s", td_c), Paragraph("47.8", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("PaDiM (E6)", td_l), Paragraph("0.9966 +- 0.001", td_c), Paragraph("<b>0.9829 +- 0.001</b>", td_c), Paragraph("<b>0.9467 +- 0.004</b>", td_c), Paragraph("1.000 / 0.067", td_c), Paragraph("0.15%", td_c), Paragraph("102.9s", td_c), Paragraph("202.4", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("<b>PatchCore</b>", td_l), Paragraph("<b>1.0000 +- 0.000</b>", td_c), Paragraph("0.9812 +- 0.000", td_c), Paragraph("0.9297 +- 0.001", td_c), Paragraph("1.000 / 0.050", td_c), Paragraph("<b>0.20%</b>", td_c), Paragraph("12.2s", td_c), Paragraph("339.8", td_c)],
        [Paragraph("Tile", td_l), Paragraph("OC-SVM", td_l), Paragraph("0.9780", td_c), Paragraph("N/A", td_c), Paragraph("N/A", td_c), Paragraph("0.881 / 0.030", td_c), Paragraph("0.29%", td_c), Paragraph("8.4s", td_c), Paragraph("121.9", td_c)],
        [Paragraph("Tile", td_l), Paragraph("CAE (C1)", td_l), Paragraph("0.7584 +- 0.094", td_c), Paragraph("0.5815 +- 0.065", td_c), Paragraph("0.4004 +- 0.010", td_c), Paragraph("0.183 / 0.010", td_c), Paragraph("0.18%", td_c), Paragraph("299.0s", td_c), Paragraph("46.2", td_c)],
        [Paragraph("Tile", td_l), Paragraph("PaDiM (E6)", td_l), Paragraph("0.9649 +- 0.003", td_c), Paragraph("0.9187 +- 0.011", td_c), Paragraph("0.7872 +- 0.012", td_c), Paragraph("0.766 / 0.020", td_c), Paragraph("<b>0.38%</b>", td_c), Paragraph("118.2s", td_c), Paragraph("145.5", td_c)],
        [Paragraph("Tile", td_l), Paragraph("<b>PatchCore</b>", td_l), Paragraph("<b>0.9957 +- 0.001</b>", td_c), Paragraph("<b>0.9349 +- 0.001</b>", td_c), Paragraph("<b>0.7959 +- 0.002</b>", td_c), Paragraph("0.956 / 0.061", td_c), Paragraph("0.16%", td_c), Paragraph("19.2s", td_c), Paragraph("292.2", td_c)],
        [Paragraph("Screw", td_l), Paragraph("OC-SVM", td_l), Paragraph("0.5811", td_c), Paragraph("N/A", td_c), Paragraph("N/A", td_c), Paragraph("0.177 / 0.122", td_c), Paragraph("0.01%", td_c), Paragraph("8.6s", td_c), Paragraph("92.4", td_c)],
        [Paragraph("Screw", td_l), Paragraph("CAE (C1)", td_l), Paragraph("0.8404 +- 0.008", td_c), Paragraph("0.9828 +- 0.001", td_c), Paragraph("0.9152 +- 0.006", td_c), Paragraph("0.339 / 0.041", td_c), Paragraph("0.08%", td_c), Paragraph("339.1s", td_c), Paragraph("58.6", td_c)],
        [Paragraph("Screw", td_l), Paragraph("PaDiM (E6)", td_l), Paragraph("0.7517 +- 0.037", td_c), Paragraph("0.9775 +- 0.002", td_c), Paragraph("0.9048 +- 0.011", td_c), Paragraph("0.356 / 0.081", td_c), Paragraph("0.04%", td_c), Paragraph("146.5s", td_c), Paragraph("260.0", td_c)],
        [Paragraph("Screw", td_l), Paragraph("<b>PatchCore</b>", td_l), Paragraph("<b>0.9439 +- 0.001</b>", td_c), Paragraph("<b>0.9897 +- 0.000</b>", td_c), Paragraph("<b>0.9455 +- 0.000</b>", td_c), Paragraph("0.787 / 0.065", td_c), Paragraph("<b>0.12%</b>", td_c), Paragraph("21.3s", td_c), Paragraph("483.5", td_c)],
    ]
    story.append(table_block(_styled_table(t10_data, [34, 52, 68, 68, 64, 58, 44, 44, 44]), "Table 10. Multi-category comparison (3-seed Mean +- SD, T4 fit time, CPU latency)"))

    fig2_path = os.path.join(os.path.dirname(__file__), "assets", "fig2_roc_curves_3cat.png")
    story.append(fig_block(fig2_path, 165, "Figure 2. Image-level ROC curves across Bottle, Tile, and Screw (Seed 42)"))

    t11_data = [
        [Paragraph("Category", th_style), Paragraph("Level", th_style), Paragraph("Comparison (A - B)", th_style),
         Paragraph("Diff", th_style), Paragraph("95% Paired Bootstrap CI", th_style), Paragraph("Significant?", th_style)],
        [Paragraph("Bottle", td_l), Paragraph("Image AUROC", td_c), Paragraph("PatchCore - CAE", td_l), Paragraph("+0.0913", td_c), Paragraph("[+0.0293, +0.1627]", td_c), Paragraph("Yes (p < 0.05)", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("Image AUROC", td_c), Paragraph("PatchCore - PaDiM", td_l), Paragraph("+0.0032", td_c), Paragraph("[0.0000, +0.0119]", td_c), Paragraph("No (ceiling)", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("Pixel AUROC", td_c), Paragraph("PatchCore - CAE", td_l), Paragraph("+0.0709", td_c), Paragraph("[+0.0530, +0.1027]", td_c), Paragraph("Yes", td_c)],
        [Paragraph("Tile", td_l), Paragraph("Image AUROC", td_c), Paragraph("PatchCore - CAE", td_l), Paragraph("+0.1937", td_c), Paragraph("[+0.1165, +0.2821]", td_c), Paragraph("Yes", td_c)],
        [Paragraph("Tile", td_l), Paragraph("Image AUROC", td_c), Paragraph("PatchCore - PaDiM", td_l), Paragraph("+0.0343", td_c), Paragraph("[+0.0090, +0.0736]", td_c), Paragraph("Yes", td_c)],
        [Paragraph("Tile", td_l), Paragraph("Pixel AUROC", td_c), Paragraph("PatchCore - CAE", td_l), Paragraph("+0.3937", td_c), Paragraph("[+0.3337, +0.4464]", td_c), Paragraph("Yes", td_c)],
        [Paragraph("Screw", td_l), Paragraph("Image AUROC", td_c), Paragraph("PatchCore - CAE", td_l), Paragraph("+0.0959", td_c), Paragraph("[+0.0461, +0.1554]", td_c), Paragraph("Yes", td_c)],
        [Paragraph("Screw", td_l), Paragraph("Image AUROC", td_c), Paragraph("PatchCore - PaDiM", td_l), Paragraph("+0.2240", td_c), Paragraph("[+0.1443, +0.3052]", td_c), Paragraph("Yes", td_c)],
        [Paragraph("Screw", td_l), Paragraph("Image AUROC", td_c), Paragraph("PatchCore - OC-SVM", td_l), Paragraph("+0.3638", td_c), Paragraph("[+0.2751, +0.4565]", td_c), Paragraph("Yes", td_c)],
        [Paragraph("Screw", td_l), Paragraph("Pixel AUROC", td_c), Paragraph("PatchCore - PaDiM", td_l), Paragraph("+0.0097", td_c), Paragraph("[+0.0070, +0.0126]", td_c), Paragraph("Yes", td_c)],
    ]
    story.append(table_block(
        _styled_table(t11_data, [48, 66, 118, 52, 118, content_w - 402]),
        "Table 11. 95% Paired Stratified Bootstrap confidence intervals (1,000 resamples, Seed 42)",
        heading_p=Paragraph("2) Statistical Validation via 95% Paired Stratified Bootstrap CIs", h3_style),
    ))

    t12_data = [
        [Paragraph("Cat", th_style), Paragraph("Scenario", th_style), Paragraph("Ep (Best)", th_style),
         Paragraph("Ep1 Tr/Val", th_style), Paragraph("Best Tr/Val", th_style), Paragraph("Img AUC", th_style),
         Paragraph("Pix AUC", th_style), Paragraph("PRO", th_style), Paragraph("Params", th_style), Paragraph("Time(s)", th_style)],
        [Paragraph("Bottle", td_l), Paragraph("C1 Default (z=64)", td_l), Paragraph("100 (100)", td_c), Paragraph("0.395/0.351", td_c), Paragraph("0.023/0.028", td_c), Paragraph("0.9087", td_c), Paragraph("<b>0.9103</b>", td_c), Paragraph("0.7037", td_c), Paragraph("1.91M", td_c), Paragraph("686.3", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("E1 (lr=1e-4)", td_l), Paragraph("100 (100)", td_c), Paragraph("0.467/0.333", td_c), Paragraph("0.031/0.036", td_c), Paragraph("0.8937", td_c), Paragraph("0.7793", td_c), Paragraph("0.5593", td_c), Paragraph("1.91M", td_c), Paragraph("703.7", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("E2 (SGD 1e-2)", td_l), Paragraph("100 (100)", td_c), Paragraph("0.538/0.347", td_c), Paragraph("0.047/0.051", td_c), Paragraph("0.8952", td_c), Paragraph("0.8602", td_c), Paragraph("0.6623", td_c), Paragraph("1.91M", td_c), Paragraph("692.9", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("E3 (Pure MSE)", td_l), Paragraph("99 (89)", td_c), Paragraph("0.097/0.085", td_c), Paragraph("0.0004/0.0005", td_c), Paragraph("<b>0.9206</b>", td_c), Paragraph("0.8870", td_c), Paragraph("0.6572", td_c), Paragraph("1.91M", td_c), Paragraph("684.0", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("E4 (z=128)", td_l), Paragraph("100 (100)", td_c), Paragraph("0.390/0.329", td_c), Paragraph("0.025/0.030", td_c), Paragraph("0.9048", td_c), Paragraph("0.8949", td_c), Paragraph("0.7010", td_c), Paragraph("2.43M", td_c), Paragraph("687.0", td_c)],
        [Paragraph("Bottle", td_l), Paragraph("E5 (z=32)", td_l), Paragraph("100 (99)", td_c), Paragraph("0.392/0.336", td_c), Paragraph("0.020/0.026", td_c), Paragraph("0.9040", td_c), Paragraph("0.9077", td_c), Paragraph("<b>0.7111</b>", td_c), Paragraph("1.64M", td_c), Paragraph("696.6", td_c)],
        [Paragraph("Tile", td_l), Paragraph("C1 Default (z=64)", td_l), Paragraph("21 (11)", td_c), Paragraph("0.422/0.405", td_c), Paragraph("0.403/0.404", td_c), Paragraph("0.8019", td_c), Paragraph("0.5409", td_c), Paragraph("0.4079", td_c), Paragraph("1.91M", td_c), Paragraph("173.6", td_c)],
        [Paragraph("Tile", td_l), Paragraph("E1 (lr=1e-4)", td_l), Paragraph("13 (3)", td_c), Paragraph("0.457/0.406", td_c), Paragraph("0.413/0.405", td_c), Paragraph("0.8752", td_c), Paragraph("0.5706", td_c), Paragraph("0.3812", td_c), Paragraph("1.91M", td_c), Paragraph("110.9", td_c)],
        [Paragraph("Tile", td_l), Paragraph("E2 (SGD 1e-2)", td_l), Paragraph("11 (1)", td_c), Paragraph("0.480/0.408", td_c), Paragraph("0.480/0.408", td_c), Paragraph("<b>0.8791</b>", td_c), Paragraph("0.5489", td_c), Paragraph("0.3697", td_c), Paragraph("1.91M", td_c), Paragraph("93.7", td_c)],
        [Paragraph("Tile", td_l), Paragraph("E3 (Pure MSE)", td_l), Paragraph("76 (66)", td_c), Paragraph("0.021/0.017", td_c), Paragraph("0.0033/0.0046", td_c), Paragraph("0.6212", td_c), Paragraph("0.5293", td_c), Paragraph("<b>0.4481</b>", td_c), Paragraph("1.91M", td_c), Paragraph("633.4", td_c)],
        [Paragraph("Tile", td_l), Paragraph("E4 (z=128)", td_l), Paragraph("85 (75)", td_c), Paragraph("0.421/0.405", td_c), Paragraph("0.070/0.131", td_c), Paragraph("0.6025", td_c), Paragraph("<b>0.6852</b>", td_c), Paragraph("0.4171", td_c), Paragraph("2.43M", td_c), Paragraph("713.0", td_c)],
        [Paragraph("Tile", td_l), Paragraph("E5 (z=32)", td_l), Paragraph("59 (49)", td_c), Paragraph("0.425/0.409", td_c), Paragraph("0.178/0.215", td_c), Paragraph("0.7150", td_c), Paragraph("0.6427", td_c), Paragraph("0.4312", td_c), Paragraph("1.64M", td_c), Paragraph("495.9", td_c)],
        [Paragraph("Screw", td_l), Paragraph("C1 Default (z=64)", td_l), Paragraph("100 (97)", td_c), Paragraph("0.216/0.246", td_c), Paragraph("0.017/0.024", td_c), Paragraph("0.8489", td_c), Paragraph("<b>0.9838</b>", td_c), Paragraph("<b>0.9183</b>", td_c), Paragraph("1.91M", td_c), Paragraph("809.2*", td_c)],
        [Paragraph("Screw", td_l), Paragraph("E1 (lr=1e-4)", td_l), Paragraph("100 (100)", td_c), Paragraph("0.302/0.151", td_c), Paragraph("0.022/0.026", td_c), Paragraph("<b>0.9863*</b>", td_c), Paragraph("0.9299", td_c), Paragraph("0.7268", td_c), Paragraph("1.91M", td_c), Paragraph("104.0", td_c)],
        [Paragraph("Screw", td_l), Paragraph("E2 (SGD 1e-2)", td_l), Paragraph("100 (100)", td_c), Paragraph("0.433/0.155", td_c), Paragraph("0.051/0.053", td_c), Paragraph("0.6419", td_c), Paragraph("0.9398", td_c), Paragraph("0.7785", td_c), Paragraph("1.91M", td_c), Paragraph("103.1", td_c)],
        [Paragraph("Screw", td_l), Paragraph("E3 (Pure MSE)", td_l), Paragraph("84 (74)", td_c), Paragraph("0.031/0.022", td_c), Paragraph("0.0003/0.0004", td_c), Paragraph("0.8418", td_c), Paragraph("0.9763", td_c), Paragraph("0.8946", td_c), Paragraph("1.91M", td_c), Paragraph("62.7", td_c)],
        [Paragraph("Screw", td_l), Paragraph("E4 (z=128)", td_l), Paragraph("98 (88)", td_c), Paragraph("0.190/0.332", td_c), Paragraph("0.014/0.023", td_c), Paragraph("0.8116", td_c), Paragraph("0.9770", td_c), Paragraph("0.8902", td_c), Paragraph("2.43M", td_c), Paragraph("104.5", td_c)],
        [Paragraph("Screw", td_l), Paragraph("E5 (z=32)", td_l), Paragraph("100 (100)", td_c), Paragraph("0.206/0.140", td_c), Paragraph("0.017/0.027", td_c), Paragraph("0.7856", td_c), Paragraph("0.8561", td_c), Paragraph("0.5107", td_c), Paragraph("1.64M", td_c), Paragraph("103.1", td_c)],
    ]
    story.append(table_block(
        _styled_table(t12_data, [32, 70, 42, 54, 60, 42, 42, 42, 42, 50]),
        "Table 12. CAE hyperparameter results (Seed 42). *Screw C1 used disk PNG decode (809.2s); later screw runs cached tensors in RAM (62.7-104.5s). Screw E1 0.9863 is post-hoc with lower PRO.",
        heading_p=Paragraph("3) CAE Tuning Scenarios (C1 vs E1-E5, Seed 42)", h3_style),
    ))

    t13_data = [
        [Paragraph("ID / Model", th_style), Paragraph("Setting", th_style),
         Paragraph("Bottle Img / Pix / PRO", th_style), Paragraph("Tile Img / Pix / PRO", th_style), Paragraph("Screw Img / Pix / PRO", th_style)],
        [Paragraph("E6 PaDiM Def.", td_l), Paragraph("D=100, eps=1e-2", td_c), Paragraph("0.9968 / 0.9828 / 0.9473", td_c), Paragraph("0.9614 / 0.9284 / 0.7841", td_c), Paragraph("0.7208 / 0.9800 / 0.9128", td_c)],
        [Paragraph("E7 PaDiM", td_l), Paragraph("eps = 1e-1", td_c), Paragraph("0.9960 / 0.9822 / 0.9509", td_c), Paragraph("0.9055 / 0.9065 / 0.7510", td_c), Paragraph("0.5768 / 0.9669 / 0.8758", td_c)],
        [Paragraph("E7 PaDiM", td_l), Paragraph("eps = 1e-3", td_c), Paragraph("0.9976 / 0.9816 / 0.9393", td_c), Paragraph("0.9650 / 0.9293 / 0.7751", td_c), Paragraph("0.7713 / 0.9828 / 0.9224", td_c)],
        [Paragraph("E8 PaDiM", td_l), Paragraph("D = 50", td_c), Paragraph("0.9968 / 0.9795 / 0.9392", td_c), Paragraph("0.9553 / 0.9408 / 0.7980", td_c), Paragraph("0.6471 / 0.9711 / 0.8852", td_c)],
        [Paragraph("E8 PaDiM", td_l), Paragraph("D = 200", td_c), Paragraph("0.9968 / 0.9837 / 0.9486", td_c), Paragraph("0.9802 / 0.9329 / 0.8112", td_c), Paragraph("0.8010 / 0.9834 / 0.9289", td_c)],
        [Paragraph("E9 PatchCore Def.", td_l), Paragraph("10%, 3x3 pool", td_c), Paragraph("1.0000 / 0.9812 / 0.9300", td_c), Paragraph("0.9957 / 0.9346 / 0.7977", td_c), Paragraph("0.9449 / 0.9897 / 0.9456", td_c)],
        [Paragraph("E10 PatchCore", td_l), Paragraph("Ratio = 1%", td_c), Paragraph("1.0000 / 0.9809 / 0.9319", td_c), Paragraph("0.9982 / 0.9329 / 0.7947", td_c), Paragraph("0.9340 / 0.9754 / 0.8608", td_c)],
        [Paragraph("E10 PatchCore", td_l), Paragraph("Ratio = 5%", td_c), Paragraph("1.0000 / 0.9812 / 0.9311", td_c), Paragraph("0.9964 / 0.9352 / 0.7948", td_c), Paragraph("0.9410 / 0.9892 / 0.9413", td_c)],
        [Paragraph("E11 PatchCore", td_l), Paragraph("Pool = 1x1 (post-hoc)", td_c), Paragraph("1.0000 / 0.9830 / 0.9496", td_c), Paragraph("0.8864 / 0.8841 / 0.7158", td_c), Paragraph("<b>0.9602 / 0.9936 / 0.9650</b>", td_c)],
        [Paragraph("E12 PaDiM Neg.", td_l), Paragraph("Random Init", td_c), Paragraph("0.9690 / 0.9365 / 0.7794", td_c), Paragraph("0.8997 / 0.8373 / 0.5831", td_c), Paragraph("<b>0.4798</b> / 0.9396 / 0.7921", td_c)],
        [Paragraph("E12 PatchCore Neg.", td_l), Paragraph("Random Init", td_c), Paragraph("0.9611 / 0.9306 / 0.7612", td_c), Paragraph("0.9708 / 0.8897 / 0.6239", td_c), Paragraph("<b>0.2484</b> / 0.9055 / 0.6576", td_c)],
    ]
    story.append(table_block(
        _styled_table(t13_data, [82, 82, 104, 104, 104]),
        "Table 13. PaDiM & PatchCore sensitivity grids and negative control ablation (Seed 42)",
        heading_p=Paragraph("4) PaDiM & PatchCore Sensitivity Grids and Negative Control (E7-E12, Seed 42)", h3_style),
    ))

    fig5_path = os.path.join(os.path.dirname(__file__), "assets", "fig5_sensitivity_ablations.png")
    story.append(fig_block(fig5_path, 160, "Figure 3. Negative control D.1 collapse, PatchCore coreset density, and PaDiM regularization sensitivity"))

    fig1_path = os.path.join(os.path.dirname(__file__), "assets", "fig1_cae_loss_curves.png")
    story.append(fig_block(
        fig1_path, 355,
        "Figure 4. CAE validation loss comparisons (left) and Default C1 train vs. validation convergence (right)",
        heading_p=Paragraph("5) Training and Validation Curves", h3_style),
    ))
    story.append(Paragraph(
        "Figure 4 shows clear domain-dependent behavior across categories. On Bottle, training (0.0233) and validation (0.0277) losses "
        "drop smoothly together through epoch 100 without divergence. On Tile, C1 Default, E1 (lr=1e-4), and E2 (SGD) stall on an early "
        "SSIM plateau near 0.404 and stop early at epochs 11, 13, and 11. Higher-capacity E4 (z=128) escapes the plateau around epoch 22 "
        "and descends to 0.1306 validation loss (with a gap over 0.0701 train loss), while E5 (z=32) reaches 0.2153. On Screw, Default C1 "
        "converges steadily from 0.2464 down to 0.0238 (best epoch 97) with mild early validation spikes.",
        body_style,
    ))

    fig3_path = os.path.join(os.path.dirname(__file__), "assets", "fig3_score_distributions_tau.png")
    story.append(fig_block(
        fig3_path, 265,
        "Figure 5. Anomaly score distributions vs. 95th-percentile threshold tau* across all three domains",
        heading_p=Paragraph("6) Threshold Calibration and Qualitative Heatmaps", h3_style),
    ))
    fig4_path = os.path.join(os.path.dirname(__file__), "assets", "fig4_qualitative_heatmaps_3cat.png")
    story.append(fig_block(fig4_path, 235, "Figure 6. Qualitative defect heatmaps showing PaDiM false tips on rotated screw vs. PatchCore localization"))

    story.append(Paragraph("7) Analysis: Stability, Overfitting/Underfitting, and Effect of Each Change", h3_style))
    story.append(Paragraph(
        "Overall convergence stability depends heavily on surface domain. Bottle and Screw CAE default runs are stable without severe "
        "overfitting (tight train-validation gap <= 0.007). Tile CAE Default suffers underfitting on the flat 0.404 SSIM saddle point, "
        "whereas E4 (z=128) on Tile demonstrates mild overfitting and excessive defect reconstruction: lower nominal validation loss (0.1306) "
        "actually reduces Image AUROC to 0.6025 because the wider decoder also reconstructs cracks and glue strips.",
        body_style,
    ))
    story.append(Paragraph("<b>Effect of each experimental change:</b>", body_style))
    for eff in [
        "<b>E1 (CAE lr=1e-4):</b> Slows optimization on Bottle (val loss 0.0358 vs. 0.0277), lowering Pixel AUROC from 0.9103 to 0.7793. On Screw, a post-hoc spike lifts Image AUROC to 0.9863 at the expense of localization (PRO drops from 0.9183 to 0.7268).",
        "<b>E2 (CAE SGD):</b> Needs noticeably slower descent on Bottle and Screw (final val loss ~0.051-0.053) and stops at epoch 11 on Tile, confirming AdamW is superior for small nominal batches.",
        "<b>E3 (Pure MSE):</b> Slightly lifts Bottle Image AUROC (0.9206 vs. 0.9087) but lowers PRO on Bottle (0.6572 vs. 0.7037) and Screw (0.8946 vs. 0.9183), showing SSIM sharpens defect boundaries.",
        "<b>E4 & E5 (Bottleneck z=128, z=32):</b> z=128 breaks the Tile saddle yet harms anomaly separation (0.6025 Image AUROC); z=32 hurts fine localization on Screw (PRO falls sharply from 0.9183 to 0.5107).",
        "<b>E7 & E8 (PaDiM eps & D):</b> Strong regularization eps=1e-1 over-smooths Tile (0.9055) and Screw (0.5768). Raising D to 200 lifts Screw Image AUROC to 0.8010 but triples fit time (152s to 384s) and VRAM (205 MB to 566 MB).",
        "<b>E9 vs. E6 vs. B0 (Architecture effect):</b> On aligned Bottle, PaDiM (0.9966), PatchCore (1.0000), and OC-SVM (0.9905) all excel. On rotated Screw, PaDiM drops to 0.7517 because grid-locked Gaussians trigger false alarms along rotated tips (Figure 6), and OC-SVM collapses to 0.5811 as global pooling erases hairline scratches. PatchCore stays rotation-invariant (0.9439 Image AUROC, 0.9897 Pixel AUROC).",
        "<b>E10 (PatchCore 1% Coreset):</b> Cuts memory 10x with zero loss on Bottle (1.0000) and minimal drop on Screw (0.9340), though Screw PRO declines from 0.9456 to 0.8608.",
        "<b>E11 (PatchCore 1x1 Pool, post-hoc):</b> Preserves 1-3px screw scratches to hit 0.9602 Image AUROC and 0.9650 PRO, but fails on stochastic Tile (0.8864 vs. 0.9957), confirming 3x3 pooling is needed for random textures.",
        "<b>E12 (Random Init Negative Control):</b> Removing ImageNet weights collapses Screw Image AUROC to 0.4798 (PaDiM) and 0.2484 (PatchCore), verifying that pretraining carries essential structural features.",
    ]:
        story.append(Paragraph(f"- {eff}", bullet_style))

    # =========================================================================
    # SECTION 4.4 - 4.6: PROCEDURE, METRICS, DEPLOYMENT PLAN
    # =========================================================================
    story.append(Paragraph("4. Experimental Procedure", h2_style))
    for idx, step in enumerate([
        "<b>Data Preparation:</b> Split train/good 85/15 with Seed 42; resize inputs to 224x224; isolate test splits.",
        "<b>Classical & Feature Fitting:</b> Run 1-pass feature extraction for OC-SVM (GAP 512-d), PaDiM (3 seeds + E7/E8/E12), and PatchCore (3 seeds + E10/E11/E12) on T4 GPU.",
        "<b>CAE Training:</b> Train 24 unique CAE runs (6 configs across 3 categories + 3 seeds on Default) for up to 100 epochs with early stopping patience 10.",
        "<b>Unified Scoring & Calibration:</b> Smooth all spatial maps with 33x33 Gaussian (sigma=4), extract max pixel scores, and set tau* at the 95th percentile on val_nominal.",
        "<b>Single-Pass Test & Bootstrap Evaluation:</b> Evaluate test sets once per run and compute 95% Paired Stratified Bootstrap CIs (1,000 resamples).",
        "<b>Local CPU Profiling:</b> Benchmark all 12 production checkpoints on local Intel CPU to confirm latency under 1,500 ms.",
    ], start=1):
        story.append(Paragraph(f"{idx}) {step}", bullet_style))

    story.append(Paragraph("5. Planned Evaluation Metrics", h2_style))
    t14_data = [
        [Paragraph("Metric", th_style), Paragraph("Definition", th_style), Paragraph("Why It Suits Industrial Anomaly Detection", th_style)],
        [Paragraph("Image & Pixel AUROC", td_l), Paragraph("Area under TPR vs. FPR curve (image & pixel levels)", td_l),
         Paragraph("Threshold-free ranking quality across defective vs. nominal goods", td_l)],
        [Paragraph("PRO (FPR <= 0.3)", td_l), Paragraph("Mean region overlap normalized up to 0.3 FPR", td_l),
         Paragraph("Weights tiny scratches equally with large cracks (Bergmann et al., 2021)", td_l)],
        [Paragraph("TPR / FPR & F1 @ tau*", td_l), Paragraph("Realized rates at 95th-pct validation threshold", td_l),
         Paragraph("Verifies empirical false-alarm control on unseen nominal parts", td_l)],
        [Paragraph("Factory Precision", td_l), Paragraph("(TPR*pi) / (TPR*pi + FPR*(1-pi)), pi = 0.01%", td_l),
         Paragraph("Exposes false-alarm volume under realistic factory defect rates", td_l)],
        [Paragraph("95% Paired Bootstrap CI", td_l), Paragraph("1,000 stratified resamples on (AUC_A - AUC_B)", td_l),
         Paragraph("Tests whether pairwise model gains differ statistically from zero", td_l)],
        [Paragraph("Latency, Params & RAM", td_l), Paragraph("Mean ms/img, Peak RSS MB, trainable count", td_l),
         Paragraph("Confirms feasibility for CPU edge AOI workstation (< 1,500 ms)", td_l)],
    ]
    story.append(table_block(_styled_table(t14_data, [102, 164, content_w - 266]), "Table 14. Evaluation metrics and rationale"))

    story.append(Paragraph("6. Deployment and User Testing Plan", h2_style))
    story.append(Paragraph("Deployment", h3_style))
    for d in [
        "<b>CPU Inference Runtime:</b> Production checkpoints for all 12 model-category pairs run in PyTorch/scikit-learn on CPU under 483.5 ms per image.",
        "<b>Interactive AOI Workstation (Streamlit):</b> Supports Bottle, Tile, and Screw selection, automated Conveyor Belt simulation, manual image upload (with grayscale/RGBA and corrupt-file guards), live tau* sensitivity sliders from thresholds.json, and tri-panel JET heatmap + red contour overlays (while displaying clear global score notices for OC-SVM).",
    ]:
        story.append(Paragraph(f"- {d}", bullet_style))

    story.append(Paragraph("User Testing", h3_style))
    for u in [
        "<b>Testers & Ethics:</b> 6 to 8 BINUS student peers and laboratory teaching assistants after signing informed consent.",
        "<b>Tasks & Measures:</b> Three structured tasks (conveyor monitoring, tau calibration on rotated screws, manual upload comparing PatchCore vs. OC-SVM), measuring Task Completion Rate (target >= 80%), Brooke (1996) 10-item System Usability Scale (SUS target >= 75 with 95% t-CI), and UI latency (< 1,500 ms).",
    ]:
        story.append(Paragraph(f"- {u}", bullet_style))

    # =========================================================================
    # SECTION 5 & 6 & 7: NEXT STEPS, AI USAGE LOG, REFERENCES
    # =========================================================================
    story.append(Paragraph("Next Steps", h1_style))
    story.append(Paragraph(
        "With initial 72-run benchmarking and CPU latency profiling finished, remaining tasks focus on live validation, final paper expansion, and demonstration:",
        body_style,
    ))
    t15_data = [
        [Paragraph("Area", th_style), Paragraph("Planned Work Before Final Submission", th_style)],
        [Paragraph("Model & Insights", td_l), Paragraph(
            "- Document final 24-run variance across Seeds 42-44 and expand failure analysis on low factory precision (0.12%-0.38%).<br/>"
            "- Explore category-aware pooling notes (1x1 on screw vs. 3x3 on stochastic tile) as future improvement recommendations.", td_l
        )],
        [Paragraph("Application / MVP", td_l), Paragraph(
            "- Complete visual QA of the Streamlit AOI dashboard (app/app.py) across all 3 categories and 4 models.<br/>"
            "- Run 6-8 participant SUS usability testing (user_testing/) and compute exact 95% confidence intervals via scripts/analyze_sus.py.", td_l
        )],
        [Paragraph("Final Report & Demo", td_l), Paragraph(
            "- Expand this draft into the complete 10-15 page IEEE/BINUS Final Technical Report with full ablation tables and contribution appendix.<br/>"
            "- Record a concise (< 5 min) demo video showing live conveyor inspection, threshold calibration, and error analysis.", td_l
        )],
    ]
    story.append(table_block(_styled_table(t15_data, [96, content_w - 96]), "Table 15. Plan before final submission"))

    story.append(Paragraph("AI Usage Log", h1_style))
    t16_data = [
        [Paragraph("AI Tool", th_style), Paragraph("Purpose", th_style), Paragraph("How We Checked the Output", th_style)],
        [Paragraph("Antigravity / Gemini", td_l), Paragraph(
            "Auditing methodology against data leakage, designing unified Gaussian smoothing and paired bootstrap evaluation, and building Colab benchmark scripts.", td_l
        ), Paragraph(
            "Verified 85/15 split counts (178/31, 196/34, 272/48), ran offline synthetic tests (smoke_test.py), and executed all 72 runs on Colab T4 GPU.", td_l
        )],
        [Paragraph("Antigravity / Gemini", td_l), Paragraph(
            "Refactoring Streamlit UI inference utilities, CPU latency profiler, and drafting/formatting progress report text and tables.", td_l
        ), Paragraph(
            "Ran test_app_inference.py (3x4 + edge cases), benchmark_cpu_latency.py (< 483.5 ms), cross-checked every table metric against CSVs, and verified DOIs via web search.", td_l
        )],
    ]
    story.append(table_block(_styled_table(t16_data, [96, 178, content_w - 274]), "Table 16. AI tools used in this project"))
    story.append(Paragraph(
        "All experimental runs, threshold calibrations, code validations, and technical conclusions were verified directly by the group.",
        body_style,
    ))

    story.append(PageBreak())
    story.append(Paragraph("References", h1_style))
    refs = [
        f'Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., & Steger, C. (2021). The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. <i>International Journal of Computer Vision</i>, 129(4), 1038-1059. {link("https://doi.org/10.1007/s11263-020-01400-4")}',
        f'Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019a). MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. In <i>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 9584-9592). IEEE. {link("https://doi.org/10.1109/CVPR.2019.00982")}',
        f'Bergmann, P., Lowe, S., Fauser, M., Sattlegger, D., & Steger, C. (2019b). Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders. In <i>Proceedings of the 14th International Joint Conference on Computer Vision, Imaging and Computer Graphics Theory and Applications (VISAPP)</i> (Vol. 5, pp. 372-380). SCITEPRESS. {link("https://doi.org/10.5220/0007364503720380")}',
        'Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In P. W. Jordan, B. Thomas, B. A. Weerdmeester, & I. L. McClelland (Eds.), <i>Usability Evaluation in Industry</i> (pp. 189-194). Taylor & Francis.',
        f'Defard, T., Setkov, A., Loesch, A., & Audigier, R. (2021). PaDiM: A patch distribution modeling framework for anomaly detection and localization. In <i>Pattern Recognition. ICPR International Workshops and Challenges</i> (pp. 475-489). Springer. {link("https://doi.org/10.1007/978-3-030-68799-1_35")}',
        f'He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In <i>Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 770-778). IEEE. {link("https://doi.org/10.1109/CVPR.2016.90")}',
        f'Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In <i>2008 Eighth IEEE International Conference on Data Mining (ICDM)</i> (pp. 413-422). IEEE. {link("https://doi.org/10.1109/ICDM.2008.17")}',
        f'Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In <i>International Conference on Learning Representations (ICLR)</i>. {link("https://arxiv.org/abs/1711.05101")}',
        f'Roth, K., Pemula, L., Zepeda, J., Scholkopf, B., Brox, T., & Gehler, P. (2022). Towards total recall in industrial anomaly detection. In <i>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 14298-14308). IEEE. {link("https://doi.org/10.1109/CVPR52688.2022.01392")}',
        f'Ruff, L., Kauffmann, J. R., Vandermeulen, R. A., Montavon, G., Samek, W., Kloft, M., Dietterich, T. G., & Muller, K.-R. (2021). A unifying review of deep and shallow anomaly detection. <i>Proceedings of the IEEE</i>, 109(5), 756-795. {link("https://doi.org/10.1109/JPROC.2021.3052449")}',
        f'Scholkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., & Williamson, R. C. (2001). Estimating the support of a high-dimensional distribution. <i>Neural Computation</i>, 13(7), 1443-1471. {link("https://doi.org/10.1162/089976601750264965")}',
        f'Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. <i>IEEE Transactions on Image Processing</i>, 13(4), 600-612. {link("https://doi.org/10.1109/TIP.2003.819861")}',
    ]
    for r in refs:
        story.append(Paragraph(r, ref_style))

    doc.multiBuild(story)
    print(f"Generated multi-pass PDF with TOC: {output_path}")


def main():
    out_repo = os.path.join("reports", "GSLC_Progress_Report_Initial_Experiments.pdf")
    build_progress_report_pdf(out_repo)
    dl_targets = [
        r"C:\Users\Lenovo\Downloads\GSLC_Progress_Report_Initial_Experiments_FINAL.pdf",
        r"C:\Users\Lenovo\Downloads\GSLC_Progress_Report_Initial_Experiments.pdf",
    ]
    for dl_target in dl_targets:
        try:
            shutil.copyfile(out_repo, dl_target)
            print(f"Exported PDF copy to: {dl_target}")
        except Exception as exc:
            print(f"Notice: could not overwrite {dl_target} ({exc})")


if __name__ == "__main__":
    main()
