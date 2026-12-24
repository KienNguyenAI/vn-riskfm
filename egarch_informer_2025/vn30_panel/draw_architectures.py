"""Generate clean academic architecture diagrams (Equal, Intercept, Gate4, and Combined)
matching the clean navy / ice-blue / mint-green minimalist style.
"""
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path(r"C:\Users\ADMIN\.gemini\antigravity\brain\a562b257-f065-434b-84ff-af7e64603b46")

# Color palette matched directly to user's reference style
NAVY = "#1B365D"
NAVY_TEXT = "#1B365D"
ICE_FILL = "#EDF3F8"
ICE_BORDER = "#48637F"
WHITE = "#FFFFFF"
MINT_FILL = "#E5F4EE"
MINT_BORDER = "#1C6B50"
MINT_TEXT = "#135740"
LINE_COLOR = "#516982"
DOT_GREEN = "#2E7D32"
SUB_TEXT = "#3D5166"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]


def setup_canvas(w_in=11.0, h_in=6.8, xlim=(0, 100), ylim=(0, 100)):
    fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def draw_box(ax, x, y, w, h, title, subtitle=None, fill=ICE_FILL, border=ICE_BORDER,
             title_color=NAVY_TEXT, sub_color=SUB_TEXT, lw=1.4, title_size=12.5,
             sub_size=9.5, title_weight="bold", zorder=3):
    rect = Rectangle((x, y), w, h, facecolor=fill, edgecolor=border, linewidth=lw, zorder=zorder)
    ax.add_patch(rect)
    cx = x + w / 2.0
    if subtitle:
        lines = subtitle.count("\n") + 1
        ty = y + h * (0.64 if lines == 1 else 0.69)
        sy = y + h * (0.31 if lines == 1 else 0.30)
        ax.text(cx, ty, title, ha="center", va="center", fontsize=title_size,
                fontweight=title_weight, color=title_color, zorder=zorder + 1)
        ax.text(cx, sy, subtitle, ha="center", va="center", fontsize=sub_size,
                color=sub_color, linespacing=1.35, zorder=zorder + 1)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center", fontsize=title_size,
                fontweight=title_weight, color=title_color, zorder=zorder + 1)


def draw_dot(ax, x, y, color=DOT_GREEN, size=55, zorder=6):
    ax.scatter([x], [y], s=size, facecolor=color, edgecolor=WHITE, linewidth=1.3, zorder=zorder)


def draw_arrow(ax, x1, y1, x2, y2, color=LINE_COLOR, lw=1.6, dot_start=False, dot_end=False, zorder=2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=zorder,
    )
    if dot_start:
        draw_dot(ax, x1, y1)
    if dot_end:
        draw_dot(ax, x2, y2)


def draw_line(ax, x1, y1, x2, y2, color=LINE_COLOR, lw=1.6, zorder=2):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)


def draw_fan_down(ax, x_top, y_top, y_mid, xs_bottom, y_bottom, dot_top=True):
    draw_line(ax, x_top, y_top, x_top, y_mid)
    if dot_top:
        draw_dot(ax, x_top, y_top)
    draw_line(ax, min(xs_bottom), y_mid, max(xs_bottom), y_mid)
    for xb in xs_bottom:
        draw_arrow(ax, xb, y_mid, xb, y_bottom)


def draw_fan_up_to_one(ax, xs_top, y_top, y_mid, x_bottom, y_bottom, dot_bottom=False):
    for xt in xs_top:
        draw_line(ax, xt, y_top, xt, y_mid)
    draw_line(ax, min(xs_top), y_mid, max(xs_top), y_mid)
    draw_arrow(ax, x_bottom, y_mid, x_bottom, y_bottom, dot_end=dot_bottom)


def save_fig(fig, filename):
    out1 = FIG_DIR / filename
    fig.savefig(out1, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor=WHITE)
    plt.close(fig)
    out2 = ARTIFACT_DIR / filename
    shutil.copy2(out1, out2)
    print(f"Saved: {out1}")


def make_combined():
    fig, ax = setup_canvas(w_in=12.0, h_in=7.8)
    ax.text(50, 96.5, "Khung phối hợp 4 chuyên gia · Equal · Intercept · Gate4",
            ha="center", va="center", fontsize=17, fontweight="bold", color=NAVY_TEXT)

    # Top input banner
    draw_box(ax, 6, 82, 88, 10,
             "Đầu vào cổ phiếu i tại ngày t",
             "Chuỗi lợi suất log 22 phiên · 20 đặc trưng bảng · VIX Mỹ trễ nghiêm ngặt (vix_date < vn_date)",
             fill=NAVY, border=NAVY, title_color=WHITE, sub_color="#D7E3F1",
             title_size=13.5, sub_size=9.5)

    # 4 experts
    experts = [
        ("EWMA", "Thống kê · λ = 0.94\n0 tham số học"),
        ("ExtraTrees", "Rừng cây phi tuyến\n20 đặc trưng bảng"),
        ("GRU", "Mạng hồi quy 16 ẩn\nChuỗi (22 × 3) → Softplus"),
        ("Implied (VIX)", "Biến động hàm ý\nHiệu chỉnh 252 phiên"),
    ]
    w_e = 20.0
    xs_e = [6 + i * 22.666 for i in range(4)]
    cxs_e = [x + w_e / 2 for x in xs_e]
    draw_fan_down(ax, 50, 82, 76.5, cxs_e, 71.5, dot_top=True)
    for (t, s), x in zip(experts, xs_e):
        draw_box(ax, x, 57.5, w_e, 14, t, s, fill=ICE_FILL, border=ICE_BORDER,
                 title_size=12, sub_size=8.8)

    # Variance layer
    draw_fan_up_to_one(ax, cxs_e, 57.5, 52.5, 50, 47.5, dot_bottom=True)
    draw_box(ax, 19, 37.5, 62, 10,
             "Tầng biến đổi sang không gian phương sai (dùng chung)",
             "4 dự báo phương sai 5 phiên tới:   v₁ = σ₁²,   v₂ = σ₂²,   v₃ = σ₃²,   v₄ = σ₄²",
             fill=ICE_FILL, border=ICE_BORDER, title_size=12, sub_size=9.3)

    # 3 INDEPENDENT gating variants (choose 1 of 3, evaluated separately)
    cxs_g = [20, 50, 80]
    draw_fan_down(ax, 50, 37.5, 31.2, cxs_g, 25.5, dot_top=True)
    ax.text(50, 33.4, "Chọn 1 trong 3 cơ chế trọng số ở Tầng 2 (3 mô hình đánh giá độc lập)",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=NAVY_TEXT,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=WHITE, edgecolor=ICE_BORDER, lw=1.0),
            zorder=7)

    draw_box(ax, 6, 4.0, 28, 21.5,
             "Mô hình 1: Equal (0 tham số)",
             "Trọng số chia đều cố định\nw = [0.25, 0.25, 0.25, 0.25]\n" + r"$\hat{\sigma}_{\mathrm{Equal}} = \sqrt{0.25 \sum v_m}$",
             fill=WHITE, border=ICE_BORDER, title_size=11.3, sub_size=8.9)

    draw_box(ax, 36, 4.0, 28, 21.5,
             "Mô hình 2: Intercept (4 tham số)",
             "Trọng số tĩnh theo cửa sổ (QLIKE)\nw = softmax(β₀)\n" + r"$\hat{\sigma}_{\mathrm{Intercept}} = \sqrt{\sum w_m v_m}$",
             fill=MINT_FILL, border=MINT_BORDER, title_color=MINT_TEXT, sub_color=MINT_TEXT,
             lw=1.7, title_size=11.3, sub_size=8.9)

    draw_box(ax, 66, 4.0, 28, 21.5,
             "Mô hình 3: Gate4 (20 tham số)",
             "Cổng động theo 4 trạng thái (QLIKE)\nw(i,t) = softmax([1, z] · Θ)\n" + r"$\hat{\sigma}_{\mathrm{Gate4}} = \sqrt{\sum w_m(i,t) v_m}$",
             fill=WHITE, border=ICE_BORDER, title_size=11.3, sub_size=8.9)

    save_fig(fig, "kien_truc_tong_the_equal_intercept_gate4.png")


def make_equal():
    fig, ax = setup_canvas(w_in=10.8, h_in=6.4)
    ax.text(50, 95.5, "Kiến trúc mô hình Equal",
            ha="center", va="center", fontsize=17.5, fontweight="bold", color=NAVY_TEXT)

    draw_box(ax, 6, 80, 88, 10.5,
             "Đầu vào cổ phiếu i tại ngày t",
             "Chuỗi lợi suất log 22 phiên · Đặc trưng bảng · VIX trễ 1 phiên",
             fill=NAVY, border=NAVY, title_color=WHITE, sub_color="#D7E3F1",
             title_size=13.5, sub_size=9.5)

    experts = [
        ("EWMA", "λ = 0.94\n0 tham số"),
        ("ExtraTrees", "Rừng cây\n20 đặc trưng"),
        ("GRU", "16 nút ẩn\n22 × 3 → Softplus"),
        ("Implied", "VIX hiệu chỉnh\n252 phiên"),
    ]
    w_e = 20.0
    xs_e = [6 + i * 22.666 for i in range(4)]
    cxs_e = [x + w_e / 2 for x in xs_e]
    draw_fan_down(ax, 50, 80, 74.0, cxs_e, 68.5, dot_top=True)
    for (t, s), x in zip(experts, xs_e):
        draw_box(ax, x, 52.5, w_e, 16, t, s, fill=ICE_FILL, border=ICE_BORDER,
                 title_size=12.5, sub_size=9.2)

    draw_fan_up_to_one(ax, cxs_e, 52.5, 46.5, 50, 41.0, dot_bottom=True)
    draw_box(ax, 20, 27.5, 60, 13.5,
             "Tổng hợp đều trong không gian phương sai (0 tham số)",
             r"Trọng số cố định $w_1 = w_2 = w_3 = w_4 = 0.25$" + "\n" + r"$\hat{v}_{i,t} = 0.25 \cdot (v_1 + v_2 + v_3 + v_4)$",
             fill=WHITE, border=ICE_BORDER, title_size=12.0, sub_size=9.8)

    draw_arrow(ax, 50, 27.5, 50, 17.5, dot_start=True, dot_end=True)
    draw_box(ax, 21, 5.0, 58, 12.5,
             "Đầu ra dự báo biến động 5 phiên",
             r"$\hat{\sigma}_{i,t} = \sqrt{\hat{v}_{i,t}}$   (Bản thuần VN Equal3_noVIX: bỏ Implied, $w = 1/3$)",
             fill=MINT_FILL, border=MINT_BORDER, title_color=MINT_TEXT, sub_color=MINT_TEXT,
             lw=1.7, title_size=12.5, sub_size=9.5)

    save_fig(fig, "kien_truc_equal.png")


def make_intercept():
    fig, ax = setup_canvas(w_in=11.0, h_in=6.8)
    ax.text(50, 96.0, "Kiến trúc mô hình Intercept (Trọng số tĩnh theo cửa sổ)",
            ha="center", va="center", fontsize=17.0, fontweight="bold", color=NAVY_TEXT)

    draw_box(ax, 6, 81, 88, 10,
             "Đầu vào cổ phiếu i tại ngày t",
             "Chuỗi lợi suất log 22 phiên · Đặc trưng bảng · VIX trễ 1 phiên",
             fill=NAVY, border=NAVY, title_color=WHITE, sub_color="#D7E3F1",
             title_size=13.5, sub_size=9.5)

    experts = [
        ("EWMA", "λ = 0.94"),
        ("ExtraTrees", "20 đặc trưng"),
        ("GRU", "16 ẩn · 22×3"),
        ("Implied", "VIX 252 phiên"),
    ]
    w_e = 14.5
    xs_e = [6 + i * 16.0 for i in range(4)]
    cxs_e = [x + w_e / 2 for x in xs_e]
    cx_left = (min(cxs_e) + max(cxs_e)) / 2
    # Top input feeds ONLY the 4 experts (OOS optimizer uses strictly past windows, not today's input)
    draw_fan_down(ax, cx_left, 81, 76, cxs_e, 71, dot_top=True)

    for (t, s), x in zip(experts, xs_e):
        draw_box(ax, x, 56, w_e, 15, t, s, fill=ICE_FILL, border=ICE_BORDER,
                 title_size=11.5, sub_size=8.8)

    # Right branch: standalone historical OOS optimizer (strictly past labels)
    draw_box(ax, 70, 56, 24, 15,
             "Tối ưu QLIKE (L-BFGS-B)",
             "Lịch sử OOS ≤ 8 cửa sổ trước\n(label_end < cut) + L2 (0.01)",
             fill=WHITE, border=ICE_BORDER, title_size=10.8, sub_size=8.4)

    # Mid boxes
    draw_fan_up_to_one(ax, cxs_e, 56, 50.5, cx_left, 45.5, dot_bottom=True)
    draw_box(ax, 12, 33, 49, 12.5,
             "4 dự báo phương sai (v₁, v₂, v₃, v₄)",
             r"Bình phương đầu ra từng chuyên gia:  $v_m = \hat{\sigma}_m^2$",
             fill=ICE_FILL, border=ICE_BORDER, title_size=11.8, sub_size=9.5)

    draw_arrow(ax, 82, 56, 82, 45.5, dot_start=True, dot_end=True)
    draw_box(ax, 67, 33, 27, 12.5,
             "Trọng số tĩnh (4 tham số)",
             "w = softmax(β₀)\nCố định trong 63 phiên",
             fill=MINT_FILL, border=MINT_BORDER, title_color=MINT_TEXT, sub_color=MINT_TEXT,
             lw=1.7, title_size=11.5, sub_size=8.8)

    # Merge to output
    draw_fan_up_to_one(ax, [36.5, 80.5], 33, 24.5, 50, 18.5, dot_bottom=True)
    draw_box(ax, 20, 5.5, 60, 13,
             "Phối hợp phương sai & dự báo biến động 5 phiên",
             r"$\hat{\sigma}_{i,t} = \sqrt{\sum w_m \, v_m}$   ·   Không phụ thuộc trạng thái ngày t",
             fill=MINT_FILL, border=MINT_BORDER, title_color=MINT_TEXT, sub_color=MINT_TEXT,
             lw=1.7, title_size=12.2, sub_size=9.5)

    save_fig(fig, "kien_truc_intercept.png")


def make_gate4():
    fig, ax = setup_canvas(w_in=11.6, h_in=7.2)
    ax.text(50, 96.5, "Kiến trúc mô hình Gate4 (Cổng động theo trạng thái thị trường)",
            ha="center", va="center", fontsize=17.0, fontweight="bold", color=NAVY_TEXT)

    draw_box(ax, 5, 82, 90, 10,
             "Đầu vào cổ phiếu i tại ngày t",
             "Chuỗi lợi suất log 22 phiên · 20 đặc trưng bảng · VIX Mỹ trễ nghiêm ngặt (vix_date < vn_date)",
             fill=NAVY, border=NAVY, title_color=WHITE, sub_color="#D7E3F1",
             title_size=13.5, sub_size=9.3)

    # Split into Left (4 experts) and Right (4 state vars)
    experts = [
        ("EWMA", "λ = 0.94"),
        ("ExtraTrees", "20 đặc trưng"),
        ("GRU", "16 ẩn · 22×3"),
        ("Implied", "VIX 252 phiên"),
    ]
    w_e = 13.0
    xs_e = [5 + i * 14.3 for i in range(4)]
    cxs_e = [x + w_e / 2 for x in xs_e]

    draw_line(ax, 50, 82, 50, 77)
    draw_dot(ax, 50, 82)
    draw_line(ax, min(cxs_e), 77, 80, 77)
    for xb in cxs_e:
        draw_arrow(ax, xb, 77, xb, 72)
    draw_arrow(ax, 80, 77, 80, 72)

    for (t, s), x in zip(experts, xs_e):
        draw_box(ax, x, 57, w_e, 15, t, s, fill=ICE_FILL, border=ICE_BORDER,
                 title_size=11.2, sub_size=8.4)

    # Right branch: 4 regime state variables
    draw_box(ax, 65, 57, 30, 15,
             "4 biến trạng thái z(i,t) (cắt [-3, 3])",
             "fast (ngắn/dài) · down (giảm giá)\nstress (VIX/126d) · spread (độ phân tán)",
             fill=WHITE, border=ICE_BORDER, title_size=10.8, sub_size=8.3)

    # Variance box on left
    cx_left = (min(cxs_e) + max(cxs_e)) / 2
    draw_fan_up_to_one(ax, cxs_e, 57, 51.5, cx_left, 46.5, dot_bottom=True)
    draw_box(ax, 8, 33, 49, 13.5,
             "4 dự báo phương sai (v₁, v₂, v₃, v₄)",
             r"$v_m = \hat{\sigma}_m^2$  ·  cũng cung cấp độ phân tán" + "\nspread = std(log v₁, …, log v₄) sang cổng",
             fill=ICE_FILL, border=ICE_BORDER, title_size=11.5, sub_size=8.8)

    # Clean link from variance spread -> gate
    draw_arrow(ax, 57, 39.75, 64, 39.75, color=LINE_COLOR, lw=1.4)

    # Gate box on right
    draw_arrow(ax, 80, 57, 80, 46.5, dot_start=True, dot_end=True)
    draw_box(ax, 64, 33, 32, 13.5,
             "Cổng động Softmax (20 tham số)",
             "w(i,t) = softmax([1, z(i,t)] · Θ)\nHọc bằng L-BFGS-B + QLIKE (≤ 8 cửa sổ OOS)",
             fill=MINT_FILL, border=MINT_BORDER, title_color=MINT_TEXT, sub_color=MINT_TEXT,
             lw=1.7, title_size=11.0, sub_size=8.3)

    # Merge to output
    draw_fan_up_to_one(ax, [32.5, 80], 33, 24.5, 50, 18.5, dot_bottom=True)
    draw_box(ax, 17, 5.0, 66, 13.5,
             "Phối hợp phương sai động & dự báo biến động 5 phiên",
             r"$\hat{\sigma}_{i,t} = \sqrt{\sum w_m(i,t) \, v_m(i,t)}$   ·   Trọng số tự điều chỉnh theo từng mã & từng ngày",
             fill=MINT_FILL, border=MINT_BORDER, title_color=MINT_TEXT, sub_color=MINT_TEXT,
             lw=1.7, title_size=12.0, sub_size=9.3)

    save_fig(fig, "kien_truc_gate4.png")


if __name__ == "__main__":
    make_combined()
    make_equal()
    make_intercept()
    make_gate4()
