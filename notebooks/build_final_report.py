"""Generate upgraded BaoCao_Final.docx strictly matching BCDA_SentimentAnalysis_23AI.pdf layout & style."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import docx
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = Path(__file__).resolve().parent
FIG_NB = NB_DIR / "figures"
FIG_ARCH = ROOT / "egarch_informer_2025" / "vn30_panel" / "results" / "figures"
ASSETS = NB_DIR / "assets"
VN_RES = ROOT / "egarch_informer_2025" / "vn30_panel" / "results"
US_SCR = ROOT / "egarch_informer_2025" / "us_panel" / "results" / "screen"
US_RES = ROOT / "egarch_informer_2025" / "us_panel" / "results"

NAVY_HEX = "243B53"
NAVY_BORDER_HEX = "1B365D"
ZEBRA_HEX = "F4F6F9"
GRID_HEX = "CBD5E1"
NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
DARK_RGB = RGBColor(0x11, 0x18, 0x27)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)


def vn(x, dec=4):
    if pd.isna(x):
        return "–"
    return f"{float(x):.{dec}f}".replace(".", ",")


def vni(x):
    return f"{int(x):,}".replace(",", ".")


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=85, right=85):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, header_color=NAVY_HEX, inner_color=GRID_HEX):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="12" w:space="0" w:color="{header_color}"/>'
        f'  <w:bottom w:val="single" w:sz="12" w:space="0" w:color="{header_color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{inner_color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def remove_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
        f'  <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_border(section):
    sectPr = section._sectPr
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        f'  <w:top w:val="double" w:sz="12" w:space="24" w:color="{NAVY_BORDER_HEX}"/>'
        f'  <w:left w:val="double" w:sz="12" w:space="24" w:color="{NAVY_BORDER_HEX}"/>'
        f'  <w:bottom w:val="double" w:sz="12" w:space="24" w:color="{NAVY_BORDER_HEX}"/>'
        f'  <w:right w:val="double" w:sz="12" w:space="24" w:color="{NAVY_BORDER_HEX}"/>'
        f'</w:pgBorders>'
    )
    sectPr.append(pgBorders)


def remove_page_border(section):
    sectPr = section._sectPr
    for el in list(sectPr):
        if el.tag == qn("w:pgBorders"):
            sectPr.remove(el)
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")}>'
        f'  <w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/>'
        f'</w:pgBorders>'
    )
    sectPr.append(pgBorders)


def add_static_header(section, text):
    section.different_first_page_header_footer = False
    header = section.header
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)


def add_page_number_header(section, start_at=None, fmt=None):
    section.different_first_page_header_footer = False
    header = section.header
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10.5)
    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.extend([fld1, instr, fld2, fld3])
    if start_at is not None or fmt is not None:
        sectPr = section._sectPr
        pgNumType = OxmlElement("w:pgNumType")
        if start_at is not None:
            pgNumType.set(qn("w:start"), str(start_at))
        if fmt is not None:
            pgNumType.set(qn("w:fmt"), fmt)
        sectPr.append(pgNumType)


def configure_margins(section, top=2.0, bottom=2.0, left=2.5, right=2.0):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(top)
    section.bottom_margin = Cm(bottom)
    section.left_margin = Cm(left)
    section.right_margin = Cm(right)


def add_h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13.5)
    r.font.color.rgb = DARK_RGB
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = DARK_RGB
    return p


def add_body(doc, text, bold_prefix=None, space_after=4.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(11.5)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    return p


def add_formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    return p


def add_caption(doc, text, is_table=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6 if is_table else 2)
    p.paragraph_format.space_after = Pt(3 if is_table else 7)
    p.paragraph_format.keep_with_next = is_table
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK_RGB
    return p


def add_figure(doc, img_path: Path, caption: str, width_cm=15.6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Cm(width_cm))
    add_caption(doc, caption, is_table=False)


def add_styled_table(doc, caption, headers, rows, alignments=None, bold_cells=None, col_widths_cm=None, font_size=9.5):
    add_caption(doc, caption, is_table=True)
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    bold_cells = bold_cells or set()
    if alignments is None:
        alignments = [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * (len(headers) - 1)

    # Header row
    hdr_tr = tbl.rows[0]._tr
    hdr_trPr = hdr_tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, top=65, bottom=65, left=70, right=70)
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[j])
        p = cell.paragraphs[0]
        p.alignment = alignments[j]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    for i, row in enumerate(rows):
        trPr = tbl.rows[i + 1]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        bg = ZEBRA_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg != "FFFFFF":
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=48, bottom=48, left=70, right=70)
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            p = cell.paragraphs[0]
            p.alignment = alignments[j]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.bold = (i, j) in bold_cells
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK_RGB

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)
    return tbl


def main():
    # Safely back up previous BaoCao_Final.docx
    target_docx = ROOT / "BaoCao_Final.docx"
    backup_docx = ROOT / "luu_tru" / "BaoCao_Final_old_index.docx"
    if target_docx.exists() and not backup_docx.exists():
        backup_docx.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_docx, backup_docx)
        print("Backed up original BaoCao_Final.docx ->", backup_docx)

    # Load exact verified metrics
    meta_vn = json.loads((VN_RES / "data_summary.json").read_text(encoding="utf-8"))
    vn_mean = pd.read_csv(VN_RES / "scores_mean.csv")
    vn_all = vn_mean[vn_mean["scope"] == "all"].set_index("model")
    vn_conf = vn_mean[vn_mean["scope"] == "2024_2026"].set_index("model")
    vn_tests = pd.read_csv(VN_RES / "paired_tests.csv")

    us_gm = pd.read_csv(US_SCR / "gate_mean.csv")
    us_gm_all = us_gm[us_gm["scope"] == "all"].set_index("model")
    us_comp = pd.read_csv(US_SCR / "comparison.csv").set_index("model")
    us_s7 = pd.read_csv(US_RES / "scores.csv")
    us_s7_p = us_s7[us_s7["scope"] == "paper"].set_index("model")

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)

    # ==================== SECTION 0: COVER PAGE ====================
    s0 = doc.sections[0]
    configure_margins(s0, top=2.2, bottom=2.2, left=2.5, right=2.5)
    add_page_border(s0)

    def cover_p(text, size=13, bold=False, after=4, before=0, color=DARK_RGB):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.font.color.rgb = color
        return p

    cover_p("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN &", 13, False, after=2, before=12)
    cover_p("TRUYỀN THÔNG VIỆT – HÀN", 13, False, after=8)
    cover_p("Khoa Khoa Học Máy Tính", 13.5, True, after=14)

    logo_path = ASSETS / "image1.jpeg"
    if logo_path.exists():
        lp = doc.add_paragraph()
        lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        lp.paragraph_format.space_after = Pt(28)
        lp.add_run().add_picture(str(logo_path), width=Cm(3.6))

    cover_p("BÁO CÁO KẾT THÚC HỌC PHẦN", 14, False, after=10, before=8)
    cover_p("DỰ BÁO BIẾN ĐỘNG VÀ XẾP HẠNG RỦI RO CỔ PHIẾU", 15.5, True, after=4)
    cover_p("BẰNG MÔ HÌNH PHỐI HỢP CHUYÊN GIA ĐA HỌ:", 15.5, True, after=4)
    cover_p("ĐỐI CHỨNG TỪ THỊ TRƯỜNG MỸ ĐẾN RỔ VN30", 15.0, True, after=38)

    # Author block table (borderless, aligned like BCDA_SentimentAnalysis_23AI.pdf)
    info = doc.add_table(rows=5, cols=2)
    info.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(info)
    info_data = [
        ("Sinh viên thực hiện:", "Phạm Minh Đạt"),
        ("", "Nguyễn Xuân Kiên"),
        ("", "Nguyễn Đình Vũ Trường Phát"),
        ("Lớp:", "23AI"),
        ("Giảng viên hướng dẫn:", "TS. Nguyễn Thanh"),
    ]
    for i, (k, v) in enumerate(info_data):
        c0, c1 = info.rows[i].cells[0], info.rows[i].cells[1]
        c0.width, c1.width = Cm(5.0), Cm(7.5)
        set_cell_margins(c0, top=40, bottom=40, left=60, right=60)
        set_cell_margins(c1, top=40, bottom=40, left=60, right=60)
        p0, p1 = c0.paragraphs[0], c1.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0); p1.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(k); r0.font.name = "Times New Roman"; r0.font.size = Pt(12.5)
        r1 = p1.add_run(v); r1.bold = True; r1.font.name = "Times New Roman"; r1.font.size = Pt(12.5)

    cover_p("Đà Nẵng, tháng 12 năm 2026", 12.5, False, before=96, after=0)

    # ==================== SECTION 1: TABLE OF CONTENTS ====================
    s1 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    configure_margins(s1)
    remove_page_border(s1)
    add_static_header(s1, "i")

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(6)
    tp.paragraph_format.space_after = Pt(12)
    tr = tp.add_run("MỤC LỤC")
    tr.bold = True; tr.font.name = "Times New Roman"; tr.font.size = Pt(15)

    toc_items = [
        ("1. Giới thiệu", True),
        ("2. Kiến trúc hệ thống", True),
        ("3. Dữ liệu và tiền xử lý", True),
        ("    3.1. Các tập dữ liệu và phạm vi nghiên cứu", False),
        ("    3.2. Kiểm toán chất lượng, lịch phiên và phân phối biến động", False),
        ("4. Kiến trúc mô hình", True),
        ("5. Các kỹ thuật đã sử dụng", True),
        ("    5.1. Phối hợp chuyên gia trong không gian phương sai và tối ưu QLIKE", False),
        ("    5.2. Biến động hàm ý từ VIX và biến thể thuần Việt Nam bỏ VIX", False),
        ("    5.3. Lịch cuốn chiếu 504/63 phiên và rào chắn chống rò rỉ biên", False),
        ("6. Huấn luyện mô hình", True),
        ("    6.1. Siêu tham số và cấu hình đa seed", False),
        ("    6.2. Chiến lược tối ưu hóa và phân bổ trọng số cổng", False),
        ("7. Kết quả thử nghiệm, so sánh và đánh giá", True),
        ("    7.1. Tái lập RG-ResMoE và đối chứng trên 1.027 cổ phiếu Mỹ", False),
        ("    7.2. Thực nghiệm trên 30 cổ phiếu thành phần VN30", False),
        ("    7.3. Phân tích thành phần và tác động hai mặt của VIX Mỹ", False),
        ("    7.4. Kiểm định thống kê ghép cặp và độ ổn định qua các năm", False),
        ("    7.5. So sánh chuyển giao Mỹ – VN30 và kế thừa giai đoạn chỉ số/VaR", False),
        ("    7.6. Kiểm chứng theo 6 mốc giai đoạn lịch sử VN30 (M1 → M6)", False),
        ("8. Kết luận", True),
        ("Tài liệu tham khảo", True),
    ]
    for item, is_main in toc_items:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3 if is_main else 1)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(item)
        r.bold = is_main
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5 if is_main else 11.0)

    # ==================== SECTION 2: MAIN CONTENT ====================
    s2 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    configure_margins(s2)
    remove_page_border(s2)
    add_page_number_header(s2, start_at=1, fmt="decimal")

    # 1. Giới thiệu
    add_h1(doc, "1. Giới thiệu")
    add_body(doc,
        "Trong quản trị rủi ro tài chính, dự báo chính xác mức biến động (volatility) và xếp hạng rủi ro giữa các cổ phiếu đóng vai trò nền tảng cho việc tính toán Value at Risk (VaR), Expected Shortfall (ES) và phân bổ tỷ trọng danh mục. Ở giai đoạn nghiên cứu trước trên chuỗi chỉ số đơn lẻ (S&P 500, VN30, Nasdaq, Dow Jones) với mục tiêu dự báo bình phương lợi suất riêng phiên t+1 hoặc t+5, nhóm nhận thấy các kiến trúc phức tạp như EGARCH–Informer, MoE 2/5/22 hay Adaptive Lookback chưa vượt được EGARCH một cách ổn định do nhiễu lớn và cỡ mẫu hạn chế.")
    add_body(doc,
        "Từ bài học đó, nghiên cứu chuyển sang bài toán dự báo biến động năm hóa trong 5 phiên tiếp theo trên dữ liệu bảng (panel) nhiều cổ phiếu. Nhóm chọn bài báo RG-ResMoE (Ye và Borde, 2026) làm chuẩn đối chứng quốc tế trên 1.027 cổ phiếu Mỹ, sau đó phát triển và kiểm chứng khung phối hợp chuyên gia đa họ trong không gian phương sai (Equal, Intercept, Gate4) trước khi chuyển giao có kiểm soát sang 30 cổ phiếu thành phần VN30. Đề tài tập trung đo chất lượng dự báo biến động và xếp hạng rủi ro, chưa đánh giá lợi nhuận giao dịch.")

    # 2. Kiến trúc hệ thống
    add_h1(doc, "2. Kiến trúc hệ thống")
    add_body(doc,
        "Hệ thống tiếp nhận chuỗi giá đóng cửa điều chỉnh của từng cổ phiếu cùng chỉ số biến động VIX Mỹ đã trễ nghiêm ngặt theo múi giờ, xây dựng tập đặc trưng dạng bảng và chuỗi 22 phiên, rồi đánh giá song song ba nhánh: (i) nhóm mốc kinh tế lượng và tuyến tính (Persistence, HAR, EGARCH, Ridge), (ii) các mô hình từ bài báo quốc tế (EGARCH–Informer, MLP-S, RG-ResMoE), và (iii) khung phối hợp 4 chuyên gia đa họ của nhóm (EWMA, ExtraTrees, GRU, Implied) với 3 cơ chế tính trọng số đánh giá độc lập (Equal, Intercept, Gate4).")
    add_figure(doc, FIG_ARCH / "kien_truc_tong_the_equal_intercept_gate4.png",
               "Hình 1. Khung phối hợp 4 chuyên gia đa họ và 3 cơ chế trọng số đánh giá độc lập (Equal, Intercept, Gate4)",
               width_cm=15.6)
    add_body(doc,
        "Toàn bộ quá trình kiểm toán dữ liệu, tái lập kết quả Mỹ và đánh giá trên VN30 được đóng gói tái lập trong ba notebook phân tích lưu tại thư mục notebooks/ (gồm 01 — khám phá & kiểm toán dữ liệu, 02 — đối chứng 1.027 cổ phiếu Mỹ, và 03 — đánh giá 29 mô hình VN30 & phân tích bỏ VIX). Trên VN30, hệ thống chạy song song thêm biến thể thuần Việt Nam (_noVIX) loại bỏ hoàn toàn VIX khỏi cả chuyên gia lẫn cổng nhằm tách bạch đóng góp của kiến trúc và tín hiệu ngoại sinh.")

    # 3. Dữ liệu và tiền xử lý
    add_h1(doc, "3. Dữ liệu và tiền xử lý")
    add_h2(doc, "3.1. Các tập dữ liệu và phạm vi nghiên cứu")
    add_body(doc,
        "Nghiên cứu sử dụng hai bộ dữ liệu bảng cổ phiếu theo ngày. Bộ dữ liệu Mỹ lấy trực tiếp từ kho mã nguồn chính thức của tác giả RG-ResMoE (commit 5012deb) kèm chỉ số VIX, gồm 1.027 cổ phiếu với 1.926.926 cặp mã–ngày kiểm tra qua 30 cửa sổ cuốn 504/63 phiên. Bộ dữ liệu Việt Nam thu thập qua scrape_data.py từ SSI iBoard (lịch chỉ số VN30), VNDirect (OHLCV điều chỉnh 30 mã thành phần) và Yahoo Finance (VIX), tạo thành 61.659 cặp mã–ngày kiểm tra qua 37 cửa sổ cuốn 504/63 phiên.")

    add_styled_table(
        doc,
        "Bảng 1. Quy mô hai bộ dữ liệu bảng cổ phiếu sau tiền xử lý và lịch kiểm tra cuốn chiếu",
        ["Bộ dữ liệu", "Số mã", "Dòng hợp lệ", "Giai đoạn kiểm tra", "Cửa sổ", "Ngày test", "Ngày IC", "Cặp mã–ngày"],
        [
            ["Cổ phiếu Mỹ (RG-ResMoE)", "1.027", "2.433.585", "17/04/2018 – 21/10/2025", "30", "1.890", "1.890", "1.926.926"],
            ["VN30 (rổ 15/11/2026)", "30", vni(meta_vn["valid_panel_rows"]), "12/04/2017 – 11/08/2026",
             str(meta_vn["n_windows"]), vni(meta_vn["total_test_days"]), vni(meta_vn["total_ic_eligible_days"]), vni(meta_vn["total_test_rows"])],
        ],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 7,
        col_widths_cm=[3.9, 1.2, 2.0, 3.6, 1.2, 1.5, 1.4, 1.7],
        font_size=8.8,
    )
    add_body(doc,
        "Giới hạn rổ cố định: Danh sách 30 mã VN30 lưu cục bộ được chốt tại một mốc duy nhất ngày 15/11/2026 (một số mã mới niêm yết có lịch sử ngắn như VPL từ 05/2025 và TCX từ 10/2025). Do chưa thu thập đủ toàn bộ lịch sử thay đổi thành phần theo ngày hiệu lực và giá các mã đã rời rổ từ HOSE, kết quả trên dữ liệu Việt Nam được công bố rõ là thử nghiệm trên rổ cố định ngày 15/11/2026 (có thiên lệch sống sót — survivorship bias).",
        bold_prefix="Công bố phạm vi. ")

    add_h2(doc, "3.2. Kiểm toán chất lượng, lịch phiên và phân phối biến động")
    add_body(doc,
        "Đối chiếu 73.855 dòng thô VN30 với lịch giao dịch chuẩn của chỉ số VN30 trên HOSE (2.960 phiên, 05/01/2015 – 13/11/2026), nhóm loại 10 dòng rơi vào 2 ngày không thuộc lịch HOSE và gán khuyết (NaN) cho 14 dòng khối lượng bằng 0 mà không điền giá lùi/tiến. Toàn bộ 30 mã không thiếu giá điều chỉnh và không có giá không dương. Chỉ có 3 phiên có trị tuyệt đối lợi suất log vượt 15% (GVR 03/10/2018, LPB 09/03/2020, MCH 08/04/2025), đều thuộc giai đoạn giao dịch trên sàn UPCoM (biên độ ±15%) và không có phiên nào vượt 25%.")
    add_body(doc,
        "Biến mục tiêu tại cuối ngày t là độ lệch chuẩn mẫu của 5 lợi suất log liên tiếp từ t+1 đến t+5 trên đúng lịch phiên giao dịch (không kéo giãn sang 5 phiên có giao dịch riêng của mã), quy năm bằng cách nhân căn 252. Sau khi loại 2.851 dòng khởi động đặc trưng và nhãn thiếu, bảng VN30 còn 71.038 dòng hợp lệ. Chỉ số VIX Mỹ được đồng bộ với điều kiện nghiêm ngặt vix_date < vn_date để bảo đảm chỉ sử dụng giá đóng cửa Mỹ đã công bố trước giờ giao dịch tại Việt Nam.")

    add_figure(doc, FIG_NB / "fig01_vn30_coverage_windows.png",
               "Hình 2. Số lượng mã VN30 hợp lệ theo ngày (2015–2026), ngưỡng ≥ 20 mã tính IC và mốc cửa sổ cuốn chiếu",
               width_cm=15.0)
    add_body(doc,
        "Từ cửa sổ 3 (08/01/2018) đến cửa sổ 36 (11/08/2026), toàn bộ 2.142/2.142 phiên kiểm tra đều có từ 20 đến 30 mã hợp lệ. Trong toàn kỳ 37 cửa sổ (2.331 ngày), nhóm chỉ tính tương quan hạng IC trên 2.182 ngày đạt tối thiểu 20 mã nhằm tránh nhiễu xếp hạng trên mẫu quá nhỏ.")
    add_figure(doc, FIG_NB / "fig02_vol_series_comparison.png",
               "Hình 3. Biến động 5 phiên năm hóa trung bình toàn rổ của cổ phiếu Mỹ và VN30 (2018–2026)",
               width_cm=15.0)
    add_figure(doc, FIG_NB / "fig03_target_distribution.png",
               "Hình 4. Phân phối mật độ và các phân vị độ biến động mục tiêu 5 phiên: Mỹ vs VN30",
               width_cm=15.2)
    add_body(doc,
        "Hình 3 và Hình 4 chỉ rõ hai đặc trưng cấu trúc quan trọng: biến động đến theo cụm đồng pha ở các cú sốc lớn (COVID-19 tháng 3/2020, điều chỉnh 2022, cú sốc thuế quan tháng 4/2025), đồng thời giới hạn biên độ ±7%/phiên trên HOSE làm đuôi phân phối biến động của VN30 hẹp hơn đáng kể so với cổ phiếu Mỹ (trung vị 0,24 so với 0,25; phân vị P99 là 0,89 so với 1,38). Do đó không so sánh trực tiếp độ lớn tuyệt đối RMSE giữa hai thị trường.")

    # 4. Kiến trúc mô hình
    add_h1(doc, "4. Kiến trúc mô hình")
    add_body(doc,
        "Để đánh giá công bằng giá trị gia tăng của mô hình đề xuất, báo cáo chọn 12 mô hình cốt lõi dùng chung cho cả Mỹ và VN30, chia thành 4 nhóm: mốc kinh tế lượng, đối chứng bài báo quốc tế, mô hình giai đoạn trước và chuỗi mở rộng lồng nhau Equal ⊂ Intercept ⊂ Gate4 (bổ sung thêm 3 bản thuần Việt Nam _noVIX trên VN30). Toàn bộ 33 cấu hình sàng lọc trên Mỹ và 29 cấu hình trên VN30 được lưu trong các notebook đính kèm.")

    add_styled_table(
        doc,
        "Bảng 2. Đầu vào, cấu trúc và đầu ra của các nhóm mô hình chính trong báo cáo",
        ["Nhóm / Mô hình", "Đầu vào và cấu trúc chính", "Đầu ra & vai trò"],
        [
            ["Persistence, HAR,\nEGARCH, Ridge",
             "Mốc kinh tế lượng & tuyến tính: biến động 20d (Persistence), 5/20/60d (HAR), EGARCH(1,1,1) cập nhật theo phiên, Ridge trên 16 đặc trưng của paper.",
             "Dự báo σ̂ 5 phiên. Mốc cơ sở kiểm chứng giá trị gia tăng."],
            ["EGARCH–Informer\n(2025)",
             "Chuỗi 22 phiên (r, phương sai EGARCH 1 phiên, VIX). Bộ mã hóa ProbSparse 8 truy vấn + 1 lớp giải mã (rộng 16, 2 đầu chú ý).",
             "Đối chứng bổ sung từ bài báo 2025 chuyển sang mục tiêu 5 phiên."],
            ["MLP-S &\nRG-ResMoE (2026)",
             "16 đặc trưng cổ phiếu (vol 5/20/60, ret 5/20, RSI14, 10 lag lợi suất) cho MLP nền 16 ẩn đóng băng; 4 chuyên gia hiệu chỉnh khởi tạo 0 + cổng mềm nhận thêm (market_vol_20, idio_vol_20).",
             "Bài báo đối chứng chính (SOTA 2026), chạy trực tiếp hàm huấn luyện gốc."],
            ["MoE 2/5/22 &\nGate3",
             "MoE 2/5/22 phối hợp 3 MLP nhìn 2/5/22 phiên. Gate3 bỏ chuyên gia Implied khỏi Gate4 (giữ EWMA, ExtraTrees, GRU và biến VIX ở cổng).",
             "Đối chứng giai đoạn trước của nhóm và kiểm tra vai trò Implied."],
            ["Equal, Intercept,\nGate4 (Nhóm)",
             "Tầng 1 dùng chung 4 chuyên gia (EWMA λ=0,94; ExtraTrees 20 đặc trưng; GRU 16 ẩn trên chuỗi 22×3; Implied từ VIX 252d). Tầng 2: chia đều (0 tham số), trọng số tĩnh QLIKE (4 tham số), hoặc cổng động softmax theo 4 trạng thái (20 tham số).",
             "Khung đề xuất chính của nhóm (chuỗi lồng nhau Equal ⊂ Intercept ⊂ Gate4)."],
            ["Equal3_noVIX,\nIntercept3_noVIX,\nGate3_noVIX",
             "Bản thuần Việt Nam: loại VIX khỏi GRU, ExtraTrees và cổng; chỉ giữ 3 chuyên gia nội địa (EWMA, ExtraTrees_noVIX, GRU_noVIX) và 3 biến trạng thái (fast, down, spread).",
             "Kiểm chứng đóng góp thuần kiến trúc trên VN30, không phụ thuộc dữ liệu Mỹ."],
        ],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        col_widths_cm=[3.2, 8.6, 4.7],
        font_size=9.0,
    )

    add_figure(doc, FIG_ARCH / "kien_truc_gate4.png",
               "Hình 5. Kiến trúc chi tiết mô hình Gate4 với 4 chuyên gia Tầng 1 và cổng động Softmax theo 4 trạng thái",
               width_cm=15.6)

    # 5. Các kỹ thuật đã sử dụng
    add_h1(doc, "5. Các kỹ thuật đã sử dụng")
    add_h2(doc, "5.1. Phối hợp chuyên gia trong không gian phương sai và tối ưu QLIKE")
    add_body(doc,
        "Thay vì cộng trực tiếp độ lệch chuẩn, hệ mô hình của nhóm chuyển dự báo của M chuyên gia về không gian phương sai v_m = σ̂_m², phối hợp tuyến tính với trọng số không âm có tổng bằng 1 rồi lấy căn bậc hai:")
    add_formula(doc, "σ̂(i, t) = √( Σ w_m(i, t) · v_m(i, t) ),   với  w(i, t) = softmax(β₀ + z(i, t) · W)")
    add_body(doc,
        "Ba cơ chế Tầng 2 nằm lồng nhau chặt chẽ: Equal tương ứng β₀ = 0, W = 0 (0 tham số); Intercept giữ W = 0 và chỉ học 4 hệ số chặn β₀ cố định trong từng cửa sổ 63 phiên (4 tham số); Gate4 học đồng thời β₀ và ma trận W (20 tham số) dựa trên 4 biến trạng thái chuẩn hóa và cắt ngưỡng [-3, 3]: fast = ln(r²_5 / r²_22), down = arcsinh(max(-r_t, 0) / √r²_22), stress = ln(IV_t / IV_126) và spread = std(ln v₁, …, ln v_M). Cả Intercept và Gate4 đều tối ưu hàm mất mát Quasi-Likelihood (QLIKE) kèm điều chuẩn L2 bằng thuật toán L-BFGS-B:")
    add_formula(doc, "L(Θ) = (1/N) · Σ [ ln(v̂_n) + v_n / v̂_n ] + 0,01 · ||Θ||₂²")

    add_h2(doc, "5.2. Biến động hàm ý từ VIX và biến thể thuần Việt Nam bỏ VIX")
    add_body(doc,
        "Do thị trường cổ phiếu đơn lẻ không có chuỗi quyền chọn thanh khoản cho từng mã, chuyên gia Implied quy đổi VIX thị trường Mỹ sang thang đo riêng của từng cổ phiếu bằng tỷ số phương sai lịch sử trượt 252 phiên: σ̂_Implied = √(IV_t · q̄_{i,252} / IV̄_252). Để tách bạch tác động thực sự của VIX ngoại sinh khi chuyển sang Việt Nam, nhóm xây dựng toàn bộ phiên bản đối chứng bỏ VIX (_noVIX) cho cả 6 mô hình đơn lẻ lẫn 3 cơ chế phối hợp.")

    add_h2(doc, "5.3. Lịch cuốn chiếu 504/63 phiên và rào chắn chống rò rỉ biên")
    add_body(doc,
        "Mỗi cửa sổ dùng 504 phiên phát triển (428 phiên huấn luyện + 76 phiên kiểm định) và 63 phiên kiểm tra ngoài mẫu, dịch cuốn mỗi 63 phiên. Khác với bản Mỹ gốc có nhãn 5 phiên chồng qua ranh giới (chỉ kiểm tra lại sau khi chấm ở phạm vi boundary), trên bộ VN30 nhóm áp đặt rào chắn chống rò rỉ tuyệt đối ngay trong lúc huấn luyện: mọi mẫu huấn luyện thỏa label_end < val_start, mọi mẫu validation thỏa label_end < cut, và mọi mẫu học cổng OOS (tối đa 8 cửa sổ quá khứ) thỏa label_end < cut. Chuẩn hóa đặc trưng chỉ tính trên tập huấn luyện của từng cửa sổ.")

    # 6. Huấn luyện mô hình
    add_h1(doc, "6. Huấn luyện mô hình")
    add_h2(doc, "6.1. Siêu tham số và cấu hình đa seed")
    add_body(doc,
        "Toàn bộ mô hình ngẫu nhiên chạy cố định 3 lần khởi tạo (seed 0, 1, 2) trên GPU RTX 3060 (PyTorch 2.7.1+cu118); chỉ số báo cáo là trung bình điểm qua các seed (không trung bình hóa dự báo trước khi chấm). Trên bộ Mỹ, các mạng sàng lọc dùng 131.072 mẫu/cửa sổ và cây dùng 32.768 mẫu; sang VN30 với cỡ mẫu ~6.340–11.853 dòng huấn luyện/cửa sổ, nhóm bỏ ngưỡng cắt và dùng toàn bộ dòng hợp lệ.")

    add_styled_table(
        doc,
        "Bảng 3. Cấu hình huấn luyện và siêu tham số chính theo nhánh mô hình",
        ["Tham số", "RG-ResMoE (Paper)", "GRU / MoE / Informer", "ExtraTrees / RF / HistGB", "Intercept / Gate4"],
        [
            ["Số lần chạy (seed)", "3 (0, 1, 2)", "3 (Informer: 1)", "3 (VN30) / 1 (Mỹ)", "3 (theo seed GRU)"],
            ["Hàm tối ưu & mất mát", "Adam · MSE + L2 + LB", "Adam (lr=0,004) · MSE", "MSE (cây hồi quy)", "L-BFGS-B · QLIKE + L2"],
            ["Siêu tham số chính", "4 experts, H=16, α=1,0\nlr_base=0,03, lr_res=0,01", "GRU 16 ẩn; batch 256 (VN)\n/ 1024 (Mỹ); clip grad 2,0", "64 cây (VN) / 32 cây (Mỹ)\nmax_features=0,7", "L2=0,01; tối đa 300 vòng\ncửa sổ 0 chia đều"],
            ["Cỡ mẫu / cửa sổ", "Toàn bộ tập train (428d)", "Toàn bộ (VN) / 131k (Mỹ)", "Toàn bộ (VN) / 32,7k (Mỹ)", "≤ 8 cửa sổ OOS trước"],
            ["Dừng sớm / chọn mô hình", "Kiểm tra mỗi 5 ep, patience 10", "Kiểm tra mỗi 2 ep, patience 8", "Không dừng sớm", "Hội tụ L-BFGS-B (1e-11)"],
        ],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 5,
        col_widths_cm=[3.2, 3.6, 3.5, 3.2, 3.0],
        font_size=8.6,
    )

    add_h2(doc, "6.2. Chiến lược tối ưu hóa và phân bổ trọng số cổng")
    add_body(doc,
        "Hình 6 và Hình 7 đối chiếu tỷ trọng mà cổng động Gate4 phân bổ cho từng chuyên gia qua các cửa sổ trên hai thị trường. Trên cổ phiếu Mỹ, chuyên gia Implied từ VIX chiếm tỷ trọng chi phối (31%–52%), trong khi ba chuyên gia còn lại chia tương đối đều. Sang VN30, tỷ trọng Implied giảm xuống trung bình ~20%–30% (chỉ tăng mạnh ở các giai đoạn biến động toàn cầu 2024–2025), còn EWMA và ExtraTrees đóng vai trò trụ cột. Ở bản thuần Việt Gate3_noVIX, tỷ trọng chuyển dịch dần từ EWMA (~45%–57% giai đoạn 2018–2022) sang ExtraTrees_noVIX và GRU_noVIX (~35%–42% mỗi nhánh giai đoạn 2024–2026).")
    add_figure(doc, FIG_NB / "fig07_us_gate4_weights.png",
               "Hình 6. Phân bổ trọng số trung bình 4 chuyên gia của Gate4 qua 30 cửa sổ trên cổ phiếu Mỹ",
               width_cm=14.8)
    add_figure(doc, FIG_NB / "fig11_vn30_gate_weights.png",
               "Hình 7. Phân bổ trọng số trung bình của Gate4 và Gate3_noVIX qua 37 cửa sổ trên cổ phiếu VN30",
               width_cm=15.4)

    # 7. Kết quả thử nghiệm, so sánh và đánh giá
    add_h1(doc, "7. Kết quả thử nghiệm, so sánh và đánh giá")
    add_body(doc,
        "Các mô hình được chấm đồng thời trên cùng tập cặp mã–ngày bằng 5 chỉ số: IC (tương quan hạng Spearman trung bình ngày — đo xếp hạng rủi ro cổ phiếu, chỉ số đầu tiên trong paper RG-ResMoE), ICIR (độ ổn định của IC), QLIKE (chuẩn mực dự báo phương sai cho quản trị rủi ro và VaR, phạt nặng dự báo thiếu rủi ro), cùng RMSE và R² (sai số mức tuyệt đối). Trên cùng mẫu, RMSE và R² cho cùng thứ hạng.")

    # 7.1 US
    add_h2(doc, "7.1. Tái lập RG-ResMoE và đối chứng trên 1.027 cổ phiếu Mỹ")
    add_body(doc,
        "Bản chạy lại RG-ResMoE (3 seed) khớp sát kết quả công bố 30 seed của tác giả (IC 0,5469 vs 0,5469; RMSE 0,2313 vs 0,2304; ICIR 6,138 vs 6,138; QLIKE 0,7384 vs 0,7350). Trên nền đối chứng đó, cả ba biến thể phối hợp 4 chuyên gia của nhóm (Equal, Intercept, Gate4) đều vượt RG-ResMoE ở toàn bộ 5 chỉ số.")

    us_rows_spec = [
        ("Persistence", "1", us_comp.loc["Persistence"]),
        ("EGARCH", "1", us_comp.loc["EGARCH"]),
        ("HAR", "1", us_comp.loc["HAR"]),
        ("Ridge", "1", us_comp.loc["Ridge"]),
        ("EGARCH–Informer", "1", us_gm_all.loc["EGARCH_Informer"]),
        ("MLP-S", "3", us_s7_p.loc["MLP-S"]),
        ("RG-ResMoE (tác giả)", "30", {"IC": 0.5469, "RMSE": 0.2304, "R2": 0.2921, "ICIR": 6.138, "QLIKE": 0.7350}),
        ("RG-ResMoE (chạy lại)", "3", us_gm_all.loc["RG-ResMoE"]),
        ("MoE 2/5/22", "3", us_gm_all.loc["MoE 2/5/22"]),
        ("Gate3 (bỏ Implied)", "3", us_gm_all.loc["Gate3"]),
        ("Equal", "3", us_gm_all.loc["Equal"]),
        ("Intercept", "3", us_gm_all.loc["Intercept"]),
        ("Gate4", "3", us_gm_all.loc["Gate4"]),
    ]
    us_tbl_rows = [
        [n, sd, vn(r["IC"]), vn(r["RMSE"]), vn(r["R2"]), vn(r["ICIR"], 3), vn(r["QLIKE"])]
        for n, sd, r in us_rows_spec
    ]
    # Best cells in US table: IC=Gate4(12,2), RMSE=Equal(10,3), R2=Equal(10,4), ICIR=Gate4(12,5), QLIKE=Intercept(11,6)
    add_styled_table(
        doc,
        "Bảng 4. Kết quả 12 mô hình cốt lõi và mốc tác giả trên 1.027 cổ phiếu Mỹ (1.926.926 cặp mã–ngày)",
        ["Mô hình", "Seeds", "IC ↑", "RMSE ↓", "R² ↑", "ICIR ↑", "QLIKE ↓"],
        us_tbl_rows,
        bold_cells={(12, 2), (10, 3), (10, 4), (12, 5), (11, 6)},
        col_widths_cm=[4.9, 1.4, 2.0, 2.0, 2.0, 2.0, 2.2],
        font_size=9.2,
    )
    add_figure(doc, FIG_NB / "fig04_us_dot_ranking.png",
               "Hình 8. Xếp hạng 12 mô hình cốt lõi trên 1.027 cổ phiếu Mỹ theo IC và QLIKE",
               width_cm=15.4)
    add_figure(doc, FIG_NB / "fig05_us_sensitivity.png",
               "Hình 9. Độ nhạy RMSE và QLIKE trên bộ Mỹ khi bỏ vùng chồng nhãn biên và khi bỏ năm 2020",
               width_cm=15.4)
    add_body(doc,
        "Kiểm định ghép cặp Newey–West (hiệu chỉnh Bonferroni 15 phép thử) trên bộ Mỹ khẳng định Gate4 vượt RG-ResMoE có ý nghĩa thống kê rất mạnh về IC (+0,0169, p < 10⁻³³) và QLIKE (-0,1408, p = 0,0010), thắng 8/8 năm ở hai chỉ số này. Tuy nhiên, lợi thế RMSE toàn kỳ phụ thuộc mạnh vào cú sốc năm 2020 (khi bỏ năm 2020, RMSE của Gate4 là 0,1979 so với 0,1975 của RG-ResMoE), và chưa chứng minh được cổng động Gate4 vượt cổng tĩnh Intercept trên cả IC, MSE lẫn QLIKE (p > 0,43).")

    # 7.2 VN30
    add_h2(doc, "7.2. Thực nghiệm trên 30 cổ phiếu thành phần VN30")
    add_body(doc,
        "Chuyển sang 30 cổ phiếu thành phần VN30 với rào chắn chống rò rỉ biên nghiêm ngặt ở mọi cửa sổ (37 cửa sổ, 61.659 cặp mã–ngày, 2.182 ngày đủ ≥ 20 mã tính IC), Bảng 5 tổng hợp 15 mô hình chính (12 mô hình chuẩn + 3 bản thuần Việt bỏ VIX).")

    vn_core15 = [
        ("Persistence", "1"), ("EGARCH", "1"), ("HAR", "1"), ("Ridge", "1"),
        ("EGARCH–Informer", "1", "EGARCH_Informer"), ("MLP-S", "3"), ("RG-ResMoE", "3"),
        ("MoE 2/5/22", "3", "MoE_2522"), ("Gate3", "3"), ("Equal", "3"), ("Intercept", "3"), ("Gate4", "3"),
        ("Equal3_noVIX", "3"), ("Intercept3_noVIX", "3"), ("Gate3_noVIX", "3"),
    ]
    vn_tbl_rows = []
    for item in vn_core15:
        lbl = item[0]
        sd = item[1]
        key = item[2] if len(item) == 3 else lbl
        r = vn_all.loc[key]
        rc = vn_conf.loc[key]
        vn_tbl_rows.append([
            lbl, sd, vn(r["IC"]), vn(r["RMSE"]), vn(r["R2"]), vn(r["ICIR"], 3), vn(r["QLIKE"]),
            vn(rc["IC"]), vn(rc["RMSE"]), vn(rc["QLIKE"]),
        ])
    # Best cells: all IC=Equal(9,2), RMSE=Equal3_noVIX(12,3), R2=Equal3_noVIX(12,4), ICIR=Equal(9,5), QLIKE=Intercept(10,6)
    # 2024-26: IC=Equal(9,7), RMSE=Equal3_noVIX(12,8), QLIKE=Equal(9,9)
    add_styled_table(
        doc,
        "Bảng 5. Kết quả 15 mô hình chính trên 30 cổ phiếu VN30 toàn kỳ (2017–2026) và xác nhận (2024–2026)",
        ["Mô hình", "Seed", "IC ↑", "RMSE ↓", "R² ↑", "ICIR ↑", "QLIKE ↓", "IC 24–26", "RMSE 24–26", "QL 24–26"],
        vn_tbl_rows,
        bold_cells={(9, 2), (12, 3), (12, 4), (9, 5), (10, 6), (9, 7), (12, 8), (9, 9)},
        col_widths_cm=[3.7, 0.85, 1.42, 1.42, 1.42, 1.42, 1.50, 1.52, 1.75, 1.50],
        font_size=8.0,
    )
    add_figure(doc, FIG_NB / "fig08_vn30_heatmap_scopes.png",
               "Hình 10. Heatmap IC và QLIKE của 15 mô hình chính trên VN30 qua 4 lát cắt đánh giá",
               width_cm=15.5)
    add_figure(doc, FIG_NB / "fig09_vn30_seed_errorbars.png",
               "Hình 11. Giá trị trung bình và độ lệch chuẩn qua 3 seed của các mô hình hàng đầu trên VN30",
               width_cm=15.4)
    add_body(doc,
        "Kết quả trên VN30 rất nhất quán trên cả 4 lát cắt (toàn kỳ, 2018–2026 đủ ≥ 20 mã mỗi ngày, bỏ năm 2020 và giai đoạn xác nhận 2024–2026) với độ lệch chuẩn giữa 3 seed rất nhỏ (Hình 11). Nhóm tổ hợp đa họ của nhóm vượt trội RG-ResMoE rõ rệt: nếu ưu tiên RMSE/R² thuần Việt Nam, Equal3_noVIX đứng đầu tuyệt đối mọi lát cắt (RMSE 0,1589 toàn kỳ và 0,1538 giai đoạn 2024–2026); nếu ưu tiên hai chỉ số quản trị rủi ro quan trọng nhất là IC và QLIKE, Equal (IC 0,4206; QLIKE 0,6103) và Intercept (IC 0,4205; QLIKE 0,6098) dẫn đầu toàn bảng.")

    # 7.3 Ablation & VIX
    add_h2(doc, "7.3. Phân tích thành phần và tác động hai mặt của VIX Mỹ")
    add_body(doc,
        "Bảng 6 và Hình 12 mổ xẻ từng chuyên gia đơn lẻ (cả bản có VIX và bản bỏ VIX) để làm rõ nguồn gốc cải thiện hiệu năng trên VN30.")

    ab_keys = [
        ("EWMA", "1"), ("ExtraTrees", "3"), ("ExtraTrees_noVIX", "3"),
        ("GRU", "3"), ("GRU_noVIX", "3"), ("Implied (VIX)", "1", "Implied"),
        ("Equal3_noVIX", "3"), ("Equal (4 chuyên gia)", "3", "Equal"),
        ("Intercept (4 chuyên gia)", "3", "Intercept"), ("Gate4 (4 chuyên gia)", "3", "Gate4"),
    ]
    ab_rows = []
    for item in ab_keys:
        lbl, sd = item[0], item[1]
        key = item[2] if len(item) == 3 else lbl
        r = vn_all.loc[key]
        ql_str = "4675,3*" if r["QLIKE"] > 100 else vn(r["QLIKE"])
        ab_rows.append([lbl, sd, vn(r["IC"]), vn(r["RMSE"]), vn(r["R2"]), vn(r["ICIR"], 3), ql_str])
    add_styled_table(
        doc,
        "Bảng 6. Đối chiếu từng chuyên gia đơn lẻ (có/không VIX) và các mô hình phối hợp trên VN30",
        ["Mô hình / Chuyên gia", "Seeds", "IC ↑", "RMSE ↓", "R² ↑", "ICIR ↑", "QLIKE ↓"],
        ab_rows,
        bold_cells={(7, 2), (6, 3), (6, 4), (7, 5), (8, 6)},
        col_widths_cm=[5.3, 1.3, 1.95, 1.95, 1.95, 1.95, 2.10],
        font_size=9.0,
    )
    add_figure(doc, FIG_NB / "fig10_vix_ablation_delta.png",
               "Hình 12. Chênh lệch IC (điểm %) và RMSE (×100) khi thêm VIX Mỹ vào các mô hình đơn lẻ và tổ hợp trên VN30",
               width_cm=15.4)
    add_body(doc,
        "Hai phát hiện quan trọng hiện rõ từ phân tích thành phần: (1) Mọi chuyên gia đứng riêng đều có RMSE kém hơn RG-ResMoE (0,1618–0,1905 so với 0,1601), nhưng khi kết hợp đa họ trong không gian phương sai lại vượt hẳn RG-ResMoE ở cả IC, QLIKE lẫn RMSE; (2) VIX Mỹ có tác động hai mặt rất rõ trên Việt Nam — đưa trực tiếp VIX làm đầu vào làm cả 6 mô hình đơn lẻ (GRU, MoE, EGARCH–Informer, ExtraTrees, HistGB, RF) đều kém đi, nhưng đóng gói VIX thành chuyên gia Implied riêng rồi trộn với 3 chuyên gia nội địa (Equal / Intercept) lại tăng IC thêm +1,19 điểm % và giảm QLIKE thêm -0,022 nhờ tín hiệu rủi ro toàn cầu ít tương quan sai số với các chuyên gia nội địa.")

    # 7.4 Statistical tests & yearly
    add_h2(doc, "7.4. Kiểm định thống kê ghép cặp và độ ổn định qua các năm")
    add_body(doc,
        "Bảng 7 báo cáo kiểm định ghép cặp Newey–West trễ 4 (hai phía, hiệu chỉnh Bonferroni) trên chuỗi điểm hằng ngày toàn kỳ VN30 (2.182 ngày cho IC; 2.331 ngày cho MSE và QLIKE).")

    t_sub = vn_tests[vn_tests["scope"].isin(["all", "all_novix"])].copy()
    pick_pairs = [
        ("all", "Gate4", "RG-ResMoE"),
        ("all", "Gate4", "Equal"),
        ("all", "Gate4", "Intercept"),
        ("all", "Gate4", "Gate3_noVIX"),
        ("all_novix", "Gate3_noVIX", "RG-ResMoE"),
        ("all_novix", "Gate3_noVIX", "Equal3_noVIX"),
        ("all_novix", "Gate3_noVIX", "Intercept3_noVIX"),
    ]
    test_rows = []
    for sc, lhs, rhs in pick_pairs:
        row = [f"{lhs} − {rhs}"]
        for met in ("IC", "MSE", "QLIKE"):
            sub = t_sub[(t_sub["scope"] == sc) & (t_sub["lhs"] == lhs) & (t_sub["rhs"] == rhs) & (t_sub["metric"] == met)].iloc[0]
            d = sub["delta"]
            bp = sub["bonferroni"]
            p_txt = "<0,0001" if bp < 1e-4 else vn(bp, 4)
            sign = "+" if d > 0 else ""
            row.append(f"{sign}{vn(d, 5)} ({p_txt})")
        test_rows.append(row)

    add_styled_table(
        doc,
        "Bảng 7. Kiểm định ghép cặp Newey–West trễ 4 trên VN30 (giá trị chênh lệch và p sau hiệu chỉnh Bonferroni)",
        ["Phép so sánh (Trái − Phải)", "Δ IC (Bonf. p)", "Δ MSE (Bonf. p)", "Δ QLIKE (Bonf. p)"],
        test_rows,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT],
        col_widths_cm=[4.9, 3.8, 3.9, 3.9],
        font_size=9.0,
    )
    add_figure(doc, FIG_NB / "fig12_vn30_yearly.png",
               "Hình 13. Hiệu năng IC, RMSE và QLIKE theo từng năm (2018–2026) của 5 mô hình tiêu biểu trên VN30",
               width_cm=15.5)
    add_body(doc,
        "Kiểm định bác bỏ giả thuyết lợi thế của cổng động trên mẫu nhỏ VN30: Gate4 thua Intercept có ý nghĩa thống kê trên cả 3 chỉ số (IC p = 0,0007; MSE p = 0,0245; QLIKE p = 0,0293) và thua Equal về IC (p = 0,0044); tương tự Gate3_noVIX thua Equal3_noVIX về MSE (p = 0,0051) và thua Intercept3_noVIX về QLIKE (p = 0,0162). Ngược lại, cả Gate4 lẫn bản thuần Việt Gate3_noVIX đều thắng RG-ResMoE rất mạnh về IC và QLIKE (p < 0,0001) và duy trì lợi thế ổn định xuyên suốt 9 năm 2018–2026 (Hình 13).")

    # 7.5 Transfer & Index/VaR context
    add_h2(doc, "7.5. So sánh chuyển giao Mỹ – VN30 và kế thừa giai đoạn chỉ số/VaR")
    add_body(doc,
        "Bảng 8 và Hình 14 đặt kết quả của 11 mô hình dùng chung cạnh nhau trên hai thị trường để đánh giá tính chuyển giao của kiến trúc.")

    tr_specs = [
        ("Persistence", us_comp.loc["Persistence"], vn_all.loc["Persistence"]),
        ("HAR", us_comp.loc["HAR"], vn_all.loc["HAR"]),
        ("Ridge", us_comp.loc["Ridge"], vn_all.loc["Ridge"]),
        ("EGARCH–Informer", us_gm_all.loc["EGARCH_Informer"], vn_all.loc["EGARCH_Informer"]),
        ("MLP-S", us_s7_p.loc["MLP-S"], vn_all.loc["MLP-S"]),
        ("RG-ResMoE", us_gm_all.loc["RG-ResMoE"], vn_all.loc["RG-ResMoE"]),
        ("MoE 2/5/22", us_gm_all.loc["MoE 2/5/22"], vn_all.loc["MoE_2522"]),
        ("Gate3", us_gm_all.loc["Gate3"], vn_all.loc["Gate3"]),
        ("Gate4", us_gm_all.loc["Gate4"], vn_all.loc["Gate4"]),
        ("Intercept", us_gm_all.loc["Intercept"], vn_all.loc["Intercept"]),
        ("Equal", us_gm_all.loc["Equal"], vn_all.loc["Equal"]),
    ]
    tr_rows = [
        [n, vn(u["IC"]), vn(u["QLIKE"]), vn(u["R2"]), vn(v["IC"]), vn(v["QLIKE"]), vn(v["R2"])]
        for n, u, v in tr_specs
    ]
    add_styled_table(
        doc,
        "Bảng 8. Đối chiếu khả năng chuyển giao của 11 mô hình chung từ cổ phiếu Mỹ (1.027 mã) sang VN30 (30 mã)",
        ["Mô hình", "Mỹ · IC ↑", "Mỹ · QLIKE ↓", "Mỹ · R² ↑", "VN30 · IC ↑", "VN30 · QLIKE ↓", "VN30 · R² ↑"],
        tr_rows,
        bold_cells={(8, 1), (9, 2), (10, 3), (10, 4), (9, 5), (5, 6)},
        col_widths_cm=[3.3, 2.0, 2.3, 2.0, 2.1, 2.6, 2.2],
        font_size=8.7,
    )
    add_figure(doc, FIG_NB / "fig13_us_vs_vn30_transfer.png",
               "Hình 14. So sánh chuyển giao IC và QLIKE từ thị trường Mỹ sang VN30 của 11 mô hình chung",
               width_cm=15.4)
    add_body(doc,
        "Hai kết quả bổ trợ từ giai đoạn nghiên cứu chuỗi chỉ số VN30 trước đó cũng khớp hoàn toàn với bức tranh trên: trên chuỗi chỉ số đơn lẻ (2024–2026), kiểm định Kupiec cho thấy giả định phân phối chuẩn ước lượng tốt VaR 95% (tỷ lệ vượt 4,75%–5,40%) nhưng đánh giá thấp đuôi VaR 99% (tỷ lệ vượt 1,94%–2,38%, bác bỏ 5/6 mô hình), đồng thời các mạng phức tạp dễ quá khớp sớm khi cỡ mẫu nhỏ. Việc chuyển sang mô hình hóa cấp độ cổ phiếu thành phần (panel) kết hợp đa họ chuyên gia đơn giản hóa (Equal / Intercept / Equal3_noVIX) giải quyết hiệu quả vấn đề cỡ mẫu và tạo ra cải thiện nhất quán trên cả hai thị trường.")

    # 7.6 Historical milestones M1-M6
    add_h2(doc, "7.6. Kiểm chứng theo 6 mốc giai đoạn lịch sử VN30 (M1 → M6)")
    add_body(doc,
        "Nhằm đánh giá ảnh hưởng của việc chọn điểm bắt đầu lịch sử huấn luyện trước các chuyển dịch chế độ lớn trên thị trường Việt Nam, nhóm kiểm chứng 6 mô hình đại diện (HAR, EGARCH, RG-ResMoE, Equal, Intercept, Gate4) qua 6 mốc cố định: M1 (Train 2015–2018 → Test 2020 COVID), M2 (2015–2020 → Test 2022 sập mạnh), M3 (2020–2022 → Test 2024 bình ổn), và bộ ba đối chứng cùng tập Test 2025–2026 gồm M4 (bắt đầu từ COVID 2020–2023), M5 (toàn bộ từ 2015–2023) và M6 (hậu COVID 2021–2023).")

    ms_df = pd.read_csv(VN_RES / "milestones" / "milestones_summary.csv")
    ms_models = ["HAR", "EGARCH", "RG-ResMoE", "Equal", "Intercept", "Gate4"]
    mids = ["M1", "M2", "M3", "M4", "M5", "M6"]
    piv_ic = ms_df.pivot(index="model", columns="milestone", values="IC").loc[ms_models, mids]
    piv_ql = ms_df.pivot(index="model", columns="milestone", values="QLIKE").loc[ms_models, mids]
    piv_rm = ms_df.pivot(index="model", columns="milestone", values="RMSE").loc[ms_models, mids]

    ms_rows = []
    for m in ms_models:
        ms_rows.append([
            m,
            f"{vn(piv_ic.loc[m,'M1'])} / {vn(piv_ql.loc[m,'M1'])}",
            f"{vn(piv_ic.loc[m,'M2'])} / {vn(piv_ql.loc[m,'M2'])}",
            f"{vn(piv_ic.loc[m,'M3'])} / {vn(piv_ql.loc[m,'M3'])}",
            f"{vn(piv_ic.loc[m,'M4'])} / {vn(piv_ql.loc[m,'M4'])}",
            f"{vn(piv_ic.loc[m,'M5'])} / {vn(piv_ql.loc[m,'M5'])}",
            f"{vn(piv_ic.loc[m,'M6'])} / {vn(piv_ql.loc[m,'M6'])}",
        ])
    add_styled_table(
        doc,
        "Bảng 9. Kết quả IC ↑ / QLIKE ↓ của 6 mô hình đại diện qua 6 mốc lịch sử VN30 (M1 → M6)",
        ["Mô hình", "M1 (→20)", "M2 (→22)", "M3 (→24)", "M4 (20→25–26)", "M5 (15→25–26)", "M6 (21→25–26)"],
        ms_rows,
        bold_cells={(3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6)},
        col_widths_cm=[2.3, 2.35, 2.35, 2.35, 2.40, 2.40, 2.35],
        font_size=8.1,
    )
    add_figure(doc, FIG_NB / "fig14_vn30_milestones.png",
               "Hình 15. So sánh IC và QLIKE của 6 mô hình đại diện qua 6 mốc giai đoạn lịch sử VN30 (M1 → M6)",
               width_cm=15.4)
    add_body(doc,
        "Kết quả khẳng định hai điểm quan trọng: (1) Equal dẫn đầu IC ở 6/6 mốc và QLIKE ở 5/6 mốc (còn Intercept dẫn đầu RMSE ở 4/6 mốc), đặc biệt trụ vững vượt trội RG-ResMoE và cổng động Gate4 ngay khi chỉ học thời bình rồi đụng cú sốc COVID-2020 (M1: QLIKE 0,6533 so với 0,7640 và 0,7146); (2) Khi cùng kiểm tra trên giai đoạn mới nhất 2025–2026, bắt đầu huấn luyện từ giai đoạn COVID 2020 (M4) cho QLIKE tốt nhất toàn bộ (0,6329 so với 0,6429 ở M5 và 0,6382 ở M6) cùng IC ngang đỉnh (0,4761) dù chỉ dùng nửa lượng dữ liệu của M5, trong khi bỏ cả năm 2020 (M6) làm mất thông tin cú sốc và giảm chất lượng dự báo ở mọi chỉ số.")

    # 8. Kết luận
    add_h1(doc, "8. Kết luận")
    add_body(doc,
        "Nhóm đã hoàn thiện toàn bộ quy trình thực nghiệm dự báo biến động 5 phiên và xếp hạng rủi ro cổ phiếu theo chuẩn chống rò rỉ nghiêm ngặt, tái lập bài báo quốc tế RG-ResMoE trên 1.027 cổ phiếu Mỹ và triển khai đầy đủ 29 cấu hình trên 30 cổ phiếu thành phần VN30 (2017–2026).")
    add_body(doc,
        "Khung phối hợp chuyên gia đa họ trong không gian phương sai của nhóm (EWMA + ExtraTrees + GRU + Implied) vượt mốc SOTA RG-ResMoE có ý nghĩa thống kê rất mạnh về hai chỉ số quản trị rủi ro cốt lõi là IC và QLIKE trên cả Mỹ lẫn VN30. Ngay cả khi loại bỏ hoàn toàn VIX Mỹ để giữ mô hình thuần nội địa, Equal3_noVIX và Intercept3_noVIX vẫn vượt RG-ResMoE trên cả ba chỉ số IC, QLIKE và RMSE (Equal3_noVIX đứng đầu RMSE và R² trên mọi lát cắt VN30). Kiểm chứng đối chứng giữa Equal, Intercept và Gate4 cho thấy sức mạnh cốt lõi nằm ở tính đa dạng chuyên gia và tối ưu QLIKE, giúp nhóm chọn phương án đơn giản, ổn định (Intercept / Equal hoặc Equal3_noVIX) thay vì cổng động phức tạp.",
        bold_prefix="Ưu điểm. ")
    add_body(doc,
        "Thử nghiệm VN30 hiện dùng rổ cố định 30 mã tại mốc 15/11/2026 nên còn thiên lệch sống sót (survivorship bias). Trên cỡ mẫu nhỏ 30 mã, cổng động Gate4 dễ tăng phương sai ước lượng và thua Intercept/Equal. Ngoài ra, nghiên cứu mới đánh giá chất lượng dự báo biến động và xếp hạng rủi ro, chưa kiểm định VaR/ES ở cấp độ danh mục cổ phiếu hay đánh giá chi phí giao dịch.",
        bold_prefix="Hạn chế. ")
    add_body(doc,
        "Bước kế tiếp gồm: (1) thu thập đầy đủ thông báo thay đổi thành phần rổ VN30 theo ngày hiệu lực từ HOSE và bổ sung giá các mã đã rời rổ để loại thiên lệch sống sót; (2) thử nghiệm cấu hình lai kết hợp 3 chuyên gia nội địa (_noVIX) cùng chuyên gia Implied để vừa tránh nhiễu VIX ở từng mô hình đơn vừa giữ lợi thế IC/QLIKE; và (3) nối dự báo biến động panel sang bài toán VaR/ES đuôi dày (phân phối Student-t / EVT) và phân bổ danh mục nghịch biến động.",
        bold_prefix="Hướng phát triển. ")

    # Tài liệu tham khảo
    add_h1(doc, "Tài liệu tham khảo")
    refs = [
        "[1] J. Ye and R. Borde, “RG-ResMoE: Regime-Guided Residual Mixture-of-Experts for Multi-Stock Volatility Forecasting,” ICAIF 2026 / arXiv:2608.12251, 2026.",
        "[2] M. A. et al., “A Hybrid EGARCH–Informer Model with Consistent Risk Calibration for Volatility and CVaR Forecasting,” Mathematics, vol. 13, no. 19, 3108, 2025.",
        "[3] F. Corsi, “A Simple Approximate Long-Memory Model of Realized Volatility,” Journal of Financial Econometrics, vol. 7, no. 2, pp. 174–196, 2009.",
        "[4] A. J. Patton, “Volatility Forecast Comparison Using Imperfect Volatility Proxies,” Journal of Econometrics, vol. 160, no. 1, pp. 246–256, 2011.",
        "[5] D. B. Nelson, “Conditional Heteroskedasticity in Asset Returns: A New Approach,” Econometrica, vol. 59, no. 2, pp. 347–370, 1991.",
    ]
    for rf in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        r = p.add_run(rf)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)

    doc.save(target_docx)
    print("Successfully built:", target_docx)


if __name__ == "__main__":
    main()
