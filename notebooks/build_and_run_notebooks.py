"""Build and execute the 3 project analysis notebooks (01, 02, 03) with embedded outputs and 300-DPI report figures."""
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

NB_DIR = Path(__file__).resolve().parent


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_nb01():
    cells = [
        md("""# 01. Khám phá dữ liệu, kiểm toán 30 mã VN30 và bộ 1.027 cổ phiếu Mỹ

Notebook này tổng hợp toàn bộ quy trình kiểm toán chất lượng dữ liệu, kiểm chứng lịch phiên HOSE, xác minh đồng bộ VIX Mỹ không rò rỉ (`vix_date < vn_date`), kiểm tra lịch cuốn chiếu 504/63 phiên không chồng nhãn biên và trực quan hóa phân phối biến động mục tiêu 5 phiên giữa thị trường Mỹ và Việt Nam."""),

        code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import report_plots as rp

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
VN_RES = ROOT / "egarch_informer_2025" / "vn30_panel" / "results"
US_RUN = ROOT / "data" / "panel_runs"
VN_RUN = ROOT / "data" / "vn30_panel_runs"
rp.apply_style()
print("ROOT:", ROOT)"""),

        md("""## 1. Tổng hợp thống kê dữ liệu thô và sau tiền xử lý

So sánh quy mô hai bộ dữ liệu chính của đề tài:
- **Bộ cổ phiếu Mỹ (paper RG-ResMoE):** 1.027 cổ phiếu Mỹ, 30 cửa sổ cuốn 504/63 phiên (17/04/2018 – 21/10/2025).
- **Bộ cổ phiếu thành phần VN30 (rổ cố định mốc 15/11/2026):** 30 cổ phiếu, 37 cửa sổ cuốn 504/63 phiên (12/04/2017 – 11/08/2026)."""),

        code("""meta_vn = json.loads((VN_RES / "data_summary.json").read_text(encoding="utf-8"))
us_keys = pd.read_parquet(US_RUN / "keys.parquet", columns=["Date", "ticker", "target_fwd_vol_5", "log_ret"])
vn_panel = pd.read_parquet(VN_RUN / "panel.parquet", columns=["Date", "ticker", "target_fwd_vol_5", "log_ret", "vix", "vix_date", "label_end"])
wins_vn = pd.read_csv(VN_RES / "windows_schedule.csv", parse_dates=["start", "val_start", "cut", "end", "next_cut"])

# Verify zero lookahead invariants
assert (vn_panel["vix_date"] < vn_panel["Date"]).all(), "VIX lookahead!"
assert (vn_panel["label_end"] > vn_panel["Date"]).all(), "Label end invalid!"

overview = pd.DataFrame([
    {
        "Bộ dữ liệu": "Cổ phiếu Mỹ (RG-ResMoE)",
        "Số mã": int(us_keys["ticker"].nunique()),
        "Tổng dòng hợp lệ": int(len(us_keys)),
        "Giai đoạn kiểm tra": "2018-04-17 → 2025-10-21",
        "Cửa sổ (504/63)": 30,
        "Ngày kiểm tra": 1890,
        "Ngày tính IC (≥20 mã)": 1890,
        "Cặp mã–ngày kiểm tra": 1926926,
    },
    {
        "Bộ dữ liệu": "VN30 thành phần (rổ 15/11/2026)",
        "Số mã": meta_vn["valid_tickers"],
        "Tổng dòng hợp lệ": meta_vn["valid_panel_rows"],
        "Giai đoạn kiểm tra": f"{meta_vn['test_start']} → {meta_vn['test_end']}",
        "Cửa sổ (504/63)": meta_vn["n_windows"],
        "Ngày kiểm tra": meta_vn["total_test_days"],
        "Ngày tính IC (≥20 mã)": meta_vn["total_ic_eligible_days"],
        "Cặp mã–ngày kiểm tra": meta_vn["total_test_rows"],
    },
])
display(overview)"""),

        md("""## 2. Kiểm toán chất lượng từng mã VN30

Kiểm tra ngày giao dịch đầu/cuối, số phiên thiếu so với lịch HOSE, số ngày khối lượng bằng 0 và các phiên có `|log_ret| > 15%` (đều thuộc giai đoạn giao dịch trên sàn UPCoM với biên độ ±15%, không có bất thường giá điều chỉnh > 25%)."""),

        code("""audit = pd.read_csv(VN_RES / "ticker_audit.csv")
print(f"Tổng số mã: {len(audit)} | Số dòng volume=0: {audit['zero_vol'].sum()} | Số phiên |r|>15%: {audit['abs_ret_gt_15pct'].sum()} | |r|>25%: {audit['abs_ret_gt_25pct'].sum()}")
display(audit[["code", "first_date", "last_date", "n_rows", "missing_days", "zero_vol", "abs_ret_gt_15pct", "max_abs_log_ret", "max_ret_date"]])"""),

        md("""## 3. Độ phủ số mã VN30 hợp lệ theo thời gian và lịch 37 cửa sổ cuốn chiếu

Biểu đồ dưới đây cho thấy thời điểm rổ hợp lệ vượt ngưỡng 20 mã (điều kiện tính tương quan hạng Spearman IC theo ngày) và ranh giới 37 cửa sổ kiểm tra 504/63 phiên."""),

        code("""daily_cnt = vn_panel.groupby("Date")["ticker"].nunique()
fig, ax = rp.figure(height=3.2, width=7.2)
ax.fill_between(daily_cnt.index, 0, daily_cnt.values, color=rp.BLUE, alpha=0.18)
ax.plot(daily_cnt.index, daily_cnt.values, color=rp.BLUE, lw=1.6, label="Số mã VN30 hợp lệ mỗi phiên")
ax.axhline(20, color=rp.RED, ls="--", lw=1.2, label="Ngưỡng tính IC (≥ 20 mã)")

test_start = wins_vn["cut"].iloc[0]
ic20_start = wins_vn["cut"].iloc[3]
test_end = wins_vn["end"].iloc[-1]
ax.axvline(test_start, color=rp.GRAY, ls=":", lw=1.2)
ax.axvline(ic20_start, color=rp.GREEN, ls="--", lw=1.2)
ax.text(test_start - pd.Timedelta(days=45), 30.8, "Cửa sổ 0\\n(04/2017)", fontsize=8.0, color=rp.GRAY, ha="right", va="bottom")
ax.text(ic20_start + pd.Timedelta(days=45), 30.8, "Cửa sổ 3: 100% ≥20 mã\\n(01/2018–08/2026)", fontsize=8.0, color=rp.TEAL, ha="left", va="bottom")

ax.set_ylim(0, 35)
ax.set_ylabel("Số mã hợp lệ")
ax.set_xlabel("Năm giao dịch")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
rp.clean_axes(ax, "y")
ax.legend(loc="lower right", ncol=2)
plt.tight_layout()
rp.save(fig, "fig01_vn30_coverage_windows.png")
plt.show()"""),

        md("""## 4. Diễn biến biến động 5 phiên theo thời gian: Mỹ vs VN30

So sánh biến động thực tế 5 phiên trung bình toàn rổ (năm hóa, đơn vị thập phân) giữa 1.027 cổ phiếu Mỹ và 30 mã VN30 trong giai đoạn 2018–2026."""),

        code("""us_daily_vol = us_keys.groupby("Date")["target_fwd_vol_5"].mean().rolling(5).mean()
vn_daily_vol = vn_panel.groupby("Date")["target_fwd_vol_5"].mean().rolling(5).mean()

fig, ax = rp.figure(height=3.4, width=7.2)
ax.plot(us_daily_vol.loc["2018":].index, us_daily_vol.loc["2018":].values, color=rp.BLUE, lw=1.3, alpha=0.9, label="Cổ phiếu Mỹ (1.027 mã)")
ax.plot(vn_daily_vol.loc["2018":].index, vn_daily_vol.loc["2018":].values, color=rp.ORANGE, lw=1.4, label="VN30 thành phần (30 mã)")

# Annotate key stress regimes
ax.annotate("COVID-19\\n(03/2020)", xy=(pd.Timestamp("2020-03-18"), 1.32), xytext=(pd.Timestamp("2020-09-01"), 1.25),
            fontsize=8.2, color=rp.NAVY, arrowprops=dict(arrowstyle="->", color=rp.SLATE, lw=0.9))
ax.annotate("Điều chỉnh 2022", xy=(pd.Timestamp("2022-05-15"), 0.56), xytext=(pd.Timestamp("2022-09-01"), 0.78),
            fontsize=8.2, color=rp.NAVY, arrowprops=dict(arrowstyle="->", color=rp.SLATE, lw=0.9))
ax.annotate("Cú sốc thuế quan\\n(04/2025)", xy=(pd.Timestamp("2025-04-04"), 0.78), xytext=(pd.Timestamp("2023-11-01"), 0.92),
            fontsize=8.2, color=rp.NAVY, arrowprops=dict(arrowstyle="->", color=rp.SLATE, lw=0.9))

ax.set_ylabel("Biến động 5 phiên năm hóa (TB trượt 5d)")
ax.set_xlabel("Thời gian")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
rp.clean_axes(ax, "y")
ax.legend(loc="upper right")
plt.tight_layout()
rp.save(fig, "fig02_vol_series_comparison.png")
plt.show()"""),

        md("""## 5. Phân phối biến động mục tiêu 5 phiên: Ảnh hưởng biên độ ±7% trên HOSE

Cổ phiếu HOSE chịu giới hạn biên độ dao động ±7%/phiên, nên đuôi phân phối độ biến động 5 phiên trên VN30 hẹp hơn đáng kể so với cổ phiếu Mỹ. Điều này giải thích trực tiếp vì sao thang đo RMSE tuyệt đối trên VN30 (~0,16) thấp hơn trên Mỹ (~0,22)."""),

        code("""us_y = us_keys.loc[us_keys["Date"] >= "2018-04-17", "target_fwd_vol_5"].values
vn_y = vn_panel.loc[vn_panel["Date"] >= "2017-04-12", "target_fwd_vol_5"].values

q_tbl = pd.DataFrame({
    "Thị trường": ["Cổ phiếu Mỹ (1.027 mã)", "VN30 thành phần (30 mã)"],
    "Trung bình": [us_y.mean(), vn_y.mean()],
    "Độ lệch chuẩn": [us_y.std(), vn_y.std()],
    "P25": [np.percentile(us_y, 25), np.percentile(vn_y, 25)],
    "Trung vị (P50)": [np.percentile(us_y, 50), np.percentile(vn_y, 50)],
    "P75": [np.percentile(us_y, 75), np.percentile(vn_y, 75)],
    "P95": [np.percentile(us_y, 95), np.percentile(vn_y, 95)],
    "P99": [np.percentile(us_y, 99), np.percentile(vn_y, 99)],
})
display(q_tbl.round(4))

fig, axes = rp.figure(height=3.1, width=7.2, nrows=1, ncols=2)
bins = np.linspace(0, 1.2, 48)
axes[0].hist(np.clip(us_y, 0, 1.2), bins=bins, density=True, alpha=0.55, color=rp.BLUE, label="Mỹ (1.027 mã)")
axes[0].hist(np.clip(vn_y, 0, 1.2), bins=bins, density=True, alpha=0.55, color=rp.ORANGE, label="VN30 (30 mã)")
axes[0].set_title("Phân phối mật độ (cắt ngưỡng 1,2)")
axes[0].set_xlabel("Biến động 5 phiên năm hóa")
axes[0].set_ylabel("Mật độ")
axes[0].legend(loc="upper right")
rp.clean_axes(axes[0], "y")

qs = ["P25", "P50", "P75", "P95", "P99"]
x_pos = np.arange(len(qs))
w = 0.35
u_vals = [np.percentile(us_y, p) for p in (25, 50, 75, 95, 99)]
v_vals = [np.percentile(vn_y, p) for p in (25, 50, 75, 95, 99)]
b1 = axes[1].bar(x_pos - w/2, u_vals, width=w, color=rp.BLUE, label="Mỹ")
b2 = axes[1].bar(x_pos + w/2, v_vals, width=w, color=rp.ORANGE, label="VN30")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(qs)
axes[1].set_ylim(0, max(u_vals) * 1.18)
axes[1].set_title("So sánh các phân vị rủi ro")
axes[1].set_ylabel("Biến động năm hóa")
axes[1].legend(loc="upper left")
rp.clean_axes(axes[1], "y")

plt.tight_layout()
rp.save(fig, "fig03_target_distribution.png")
plt.show()"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build_nb02():
    cells = [
        md("""# 02. Tái lập RG-ResMoE và sàng lọc 33 cấu hình trên 1.027 cổ phiếu Mỹ

Notebook này trình bày kết quả tái lập bài báo chính **RG-ResMoE** (Ye & Borde, 2026), đối chứng 12 mô hình cốt lõi (và toàn bộ 33 cấu hình sàng lọc) trên **1.926.926 cặp cổ phiếu–ngày** (30 cửa sổ 504/63 phiên, 17/04/2018 – 21/10/2025), kiểm tra độ nhạy bỏ năm 2020 / vùng chồng nhãn biên, phân tích trọng số cổng `Gate4` và kiểm định thống kê Newey–West."""),

        code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import report_plots as rp

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
US_SCR = ROOT / "egarch_informer_2025" / "us_panel" / "results" / "screen"
US_RES = ROOT / "egarch_informer_2025" / "us_panel" / "results"
rp.apply_style()

comp = pd.read_csv(US_SCR / "comparison.csv")
gate_mean = pd.read_csv(US_SCR / "gate_mean.csv")
gate_yearly = pd.read_csv(US_SCR / "gate_yearly.csv")
gate_tests = pd.read_csv(US_SCR / "gate_tests.csv")
scores_7 = pd.read_csv(US_RES / "scores.csv")
w0 = pd.read_csv(US_SCR / "weights_0.csv")
print("Loaded US screening table:", len(comp), "models")"""),

        md("""## 1. Bảng 12 mô hình cốt lõi trên dữ liệu 1.027 cổ phiếu Mỹ

Tổng hợp nhóm baseline kinh tế lượng, đối chứng từ bài báo (`EGARCH–Informer`, `MLP-S`, `RG-ResMoE`) và hệ 4 chuyên gia của nhóm (`MoE 2/5/22`, `Gate3`, `Equal`, `Intercept`, `Gate4`)."""),

        code("""gm_all = gate_mean[gate_mean["scope"] == "all"].set_index("model")
s7_paper = scores_7[scores_7["scope"] == "paper"].set_index("model")
c1 = comp.set_index("model")

core_rows = [
    ("Persistence", 1, c1.loc["Persistence"]),
    ("EGARCH", 1, c1.loc["EGARCH"]),
    ("HAR", 1, c1.loc["HAR"]),
    ("Ridge", 1, c1.loc["Ridge"]),
    ("EGARCH_Informer", 1, gm_all.loc["EGARCH_Informer"]),
    ("MLP-S", 3, s7_paper.loc["MLP-S"]),
    ("RG-ResMoE (chạy lại)", 3, gm_all.loc["RG-ResMoE"]),
    ("MoE 2/5/22", 3, gm_all.loc["MoE 2/5/22"]),
    ("Gate3", 3, gm_all.loc["Gate3"]),
    ("Equal", 3, gm_all.loc["Equal"]),
    ("Intercept", 3, gm_all.loc["Intercept"]),
    ("Gate4", 3, gm_all.loc["Gate4"]),
]
core_us = pd.DataFrame([
    dict(Mô_hình=name, Seeds=sd, IC=r["IC"], RMSE=r["RMSE"], R2=r["R2"], ICIR=r["ICIR"], QLIKE=r["QLIKE"])
    for name, sd, r in core_rows
])
display(core_us.round(4))"""),

        md("""## 2. Xếp hạng trực quan 12 mô hình cốt lõi trên cổ phiếu Mỹ (IC & QLIKE)

Tương tự biểu đồ chấm trong báo cáo mẫu, hai biểu đồ cạnh nhau thể hiện khoảng cách rõ rệt giữa nhóm phối hợp 4 chuyên gia (`Gate4`, `Intercept`, `Equal`) so với `RG-ResMoE` và các mốc kinh tế lượng."""),

        code("""fig, axes = rp.figure(height=3.9, width=7.4, nrows=1, ncols=2)

# Left: IC (higher is better)
df_ic = core_us.sort_values("IC", ascending=True)
y_pos = np.arange(len(df_ic))
colors_ic = [rp.TEAL if m in ("Gate4", "Intercept", "Equal") else (rp.ORANGE if "RG-ResMoE" in m else rp.BLUE) for m in df_ic["Mô_hình"]]
axes[0].hlines(y_pos, 0.42, df_ic["IC"], color="#CBD5E1", lw=1.1, zorder=1)
axes[0].scatter(df_ic["IC"], y_pos, color=colors_ic, s=42, zorder=3)
for y, v in zip(y_pos, df_ic["IC"]):
    axes[0].text(v + 0.003, y, f"{v:.4f}", va="center", ha="left", fontsize=7.8, color="#1E293B")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(df_ic["Mô_hình"], fontsize=8.5)
axes[0].set_xlim(0.42, 0.595)
axes[0].set_xlabel("IC (Spearman theo ngày, ↑ tốt hơn)")
axes[0].set_title("Xếp hạng rủi ro (IC)")
rp.clean_axes(axes[0], "x")

# Right: QLIKE (lower is better; exclude EGARCH outlier 4.49 from axis scale with annotation)
df_ql = core_us[core_us["Mô_hình"] != "EGARCH"].sort_values("QLIKE", ascending=False)
y_pos2 = np.arange(len(df_ql))
colors_ql = [rp.TEAL if m in ("Gate4", "Intercept", "Equal") else (rp.ORANGE if "RG-ResMoE" in m else rp.BLUE) for m in df_ql["Mô_hình"]]
axes[1].hlines(y_pos2, 0.55, df_ql["QLIKE"], color="#CBD5E1", lw=1.1, zorder=1)
axes[1].scatter(df_ql["QLIKE"], y_pos2, color=colors_ql, s=42, zorder=3)
for y, v in zip(y_pos2, df_ql["QLIKE"]):
    axes[1].text(v + 0.008, y, f"{v:.4f}", va="center", ha="left", fontsize=7.8, color="#1E293B")
axes[1].set_yticks(y_pos2)
axes[1].set_yticklabels(df_ql["Mô_hình"], fontsize=8.5)
axes[1].set_xlim(0.55, 0.99)
axes[1].set_xlabel("QLIKE (↓ tốt hơn; bỏ EGARCH = 4,49)")
axes[1].set_title("Hiệu chỉnh phương sai (QLIKE)")
rp.clean_axes(axes[1], "x")

plt.tight_layout()
rp.save(fig, "fig04_us_dot_ranking.png")
plt.show()"""),

        md("""## 3. Phân tích độ nhạy: Toàn kỳ, Bỏ ranh giới chồng nhãn và Bỏ năm 2020

Kiểm tra xem lợi thế của `Gate4` / `Intercept` / `Equal` trước `RG-ResMoE` có phụ thuộc vào cú sốc COVID-19 năm 2020 hay nhãn chồng biên hay không."""),

        code("""models_sens = ["RG-ResMoE", "Gate3", "Equal", "Intercept", "Gate4"]
piv_rmse = gate_mean[gate_mean["model"].isin(models_sens)].pivot(index="scope", columns="model", values="RMSE").loc[["all", "boundary", "without2020"], models_sens]
piv_ql = gate_mean[gate_mean["model"].isin(models_sens)].pivot(index="scope", columns="model", values="QLIKE").loc[["all", "boundary", "without2020"], models_sens]
display(piv_rmse.round(4))
display(piv_ql.round(4))

fig, axes = rp.figure(height=3.2, width=7.4, nrows=1, ncols=2)
labels_scope = ["Toàn kỳ", "Bỏ nhãn biên", "Bỏ năm 2020"]
x = np.arange(len(labels_scope))
w = 0.16
col_map = {"RG-ResMoE": rp.GRAY, "Gate3": "#94A3B8", "Equal": rp.BLUE, "Intercept": rp.GREEN, "Gate4": rp.ORANGE}

for idx_m, m in enumerate(models_sens):
    off = (idx_m - 2) * w
    axes[0].bar(x + off, piv_rmse[m].values, width=w, color=col_map[m], label=m)
    axes[1].bar(x + off, piv_ql[m].values, width=w, color=col_map[m], label=m)

axes[0].set_xticks(x); axes[0].set_xticklabels(labels_scope)
axes[0].set_ylim(0.18, 0.245)
axes[0].set_ylabel("RMSE (↓)")
axes[0].set_title("Độ nhạy RMSE theo phạm vi")
rp.clean_axes(axes[0], "y")

axes[1].set_xticks(x); axes[1].set_xticklabels(labels_scope)
axes[1].set_ylim(0.50, 0.80)
axes[1].set_ylabel("QLIKE (↓)")
axes[1].set_title("Độ nhạy QLIKE theo phạm vi")
rp.clean_axes(axes[1], "y")

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03))
plt.tight_layout(rect=[0, 0, 1, 0.94])
rp.save(fig, "fig05_us_sensitivity.png")
plt.show()"""),

        md("""## 4. Diễn biến theo năm (2018–2025) và trọng số 4 chuyên gia của `Gate4` trên Mỹ

Biểu đồ trên so sánh `IC` và `QLIKE` theo từng năm; biểu đồ dưới cho thấy tỷ trọng mà `Gate4` phân bổ cho từng chuyên gia qua 30 cửa sổ (trong đó `Implied` chiếm 31%–52%)."""),

        code("""fig, axes = rp.figure(height=3.2, width=7.4, nrows=1, ncols=2)
yrs = sorted(gate_yearly["year"].unique())
for m, c, ls in [("Gate4", rp.ORANGE, "-"), ("Intercept", rp.GREEN, "--"), ("Equal", rp.BLUE, "-."), ("RG-ResMoE", rp.GRAY, ":")]:
    sub = gate_yearly[gate_yearly["model"] == m].set_index("year").loc[yrs]
    axes[0].plot(yrs, sub["IC"], marker="o", ms=4, lw=1.6, ls=ls, color=c, label=m)
    axes[1].plot(yrs, sub["QLIKE"], marker="o", ms=4, lw=1.6, ls=ls, color=c, label=m)

axes[0].set_title("IC theo từng năm (Mỹ)")
axes[0].set_ylabel("IC (↑)")
rp.clean_axes(axes[0], "y")
axes[1].set_title("QLIKE theo từng năm (Mỹ)")
axes[1].set_ylabel("QLIKE (↓)")
rp.clean_axes(axes[1], "y")
handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
plt.tight_layout(rect=[0, 0, 1, 0.94])
rp.save(fig, "fig06_us_yearly.png")
plt.show()

fig, ax = rp.figure(height=3.3, width=7.2)
exps = ["EWMA", "ExtraTrees", "GRU", "Implied"]
cols_exp = [rp.GRAY, rp.BLUE, rp.ORANGE, rp.GREEN]
ax.stackplot(w0["block"], [w0[e] for e in exps], labels=exps, colors=cols_exp, alpha=0.82)
ax.set_xlim(0, 29); ax.set_ylim(0, 1.0)
ax.set_xlabel("Cửa sổ kiểm tra cuốn chiếu (0 → 29 · 2018–2025)")
ax.set_ylabel("Trọng số trung bình")
ax.set_title("Phân bổ trọng số 4 chuyên gia của Gate4 trên cổ phiếu Mỹ", pad=26)
ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.13))
rp.clean_axes(ax, "none")
plt.tight_layout()
rp.save(fig, "fig07_us_gate4_weights.png")
plt.show()

display(gate_tests.round(5))"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build_nb03():
    cells = [
        md("""# 03. Đánh giá 29 mô hình trên 30 cổ phiếu VN30, phân tích bỏ VIX và đối chứng Mỹ–VN30

Notebook này phân tích toàn bộ kết quả ngoài mẫu trên **30 cổ phiếu thành phần VN30** (rổ cố định mốc 15/11/2026, 37 cửa sổ cuốn 504/63 phiên, 61.659 cặp mã–ngày, 2.182/2.331 ngày có ≥ 20 mã hợp lệ tính IC), bao gồm:
1. Bảng tổng hợp 15 mô hình chính (12 mô hình chuẩn + 3 bản thuần Việt Nam bỏ hoàn toàn VIX).
2. Heatmap qua 4 lát cắt (`Toàn kỳ`, `2018–2026`, `Bỏ 2020`, `Xác nhận 2024–2026`).
3. Độ dao động qua 3 seed (`mean ± std`).
4. Phân tích tác động hai mặt của VIX Mỹ (`Có VIX` vs `Bỏ VIX`).
5. Diễn biến trọng số `Gate4` vs `Gate3_noVIX` và hiệu năng theo từng năm 2018–2026.
6. Kiểm định thống kê Newey–West + Bonferroni và đối chiếu khả năng chuyển giao **Mỹ → VN30**."""),

        code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import report_plots as rp

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
VN_RES = ROOT / "egarch_informer_2025" / "vn30_panel" / "results"
US_SCR = ROOT / "egarch_informer_2025" / "us_panel" / "results" / "screen"
US_RES = ROOT / "egarch_informer_2025" / "us_panel" / "results"
rp.apply_style()

vn_mean = pd.read_csv(VN_RES / "scores_mean.csv")
vn_seed = pd.read_csv(VN_RES / "per_seed.csv")
vn_year = pd.read_csv(VN_RES / "yearly.csv")
vn_tests = pd.read_csv(VN_RES / "paired_tests.csv")
w4_vn = pd.read_csv(VN_RES / "weights_gate4_0.csv")
w3_vn = pd.read_csv(VN_RES / "weights_gate3_novix_0.csv")

print("VN30 models evaluated:", vn_mean[vn_mean["scope"] == "all"]["model"].nunique())"""),

        md("""## 1. Bảng kết quả 15 mô hình chính trên VN30 (Toàn kỳ 37 cửa sổ · 2017–2026)"""),

        code("""CORE15 = [
    "Persistence", "EGARCH", "HAR", "Ridge",
    "EGARCH_Informer", "MLP-S", "RG-ResMoE",
    "MoE_2522", "Gate3", "Equal", "Intercept", "Gate4",
    "Equal3_noVIX", "Intercept3_noVIX", "Gate3_noVIX",
]
vn_all = vn_mean[vn_mean["scope"] == "all"].set_index("model")
display(vn_all.loc[CORE15, ["seeds", "IC", "RMSE", "R2", "ICIR", "QLIKE", "MAE"]].round(4))"""),

        md("""## 2. Heatmap so sánh 15 mô hình chính qua 4 lát cắt đánh giá

Tương tự Hình 6 của báo cáo mẫu, heatmap biểu diễn đồng thời `IC` (trái, đậm = cao hơn) và `QLIKE` (phải, nhạt = thấp hơn) trên 4 lát cắt: Toàn kỳ, 2018–2026 (100% ngày ≥ 20 mã), Bỏ năm 2020, và Xác nhận 2024–2026."""),

        code("""scopes_ord = ["all", "ic20_blocks", "without2020", "2024_2026"]
scope_lbls = ["Toàn kỳ\\n(2017–26)", "≥20 mã/ngày\\n(2018–26)", "Bỏ năm\\n2020", "Xác nhận\\n(2024–26)"]

mat_ic = vn_mean[vn_mean["model"].isin(CORE15)].pivot(index="model", columns="scope", values="IC").loc[CORE15, scopes_ord]
mat_ql = vn_mean[vn_mean["model"].isin(CORE15)].pivot(index="model", columns="scope", values="QLIKE").loc[CORE15, scopes_ord]

fig, axes = rp.figure(height=5.2, width=7.8, nrows=1, ncols=2)

im1 = axes[0].imshow(mat_ic.values, cmap="Blues", aspect="auto", vmin=0.33, vmax=0.46)
axes[0].set_xticks(range(4)); axes[0].set_xticklabels(scope_lbls, fontsize=8.2)
axes[0].set_yticks(range(len(CORE15))); axes[0].set_yticklabels(CORE15, fontsize=8.3)
axes[0].set_title("IC theo 4 lát cắt (↑ tốt hơn)")
for i in range(len(CORE15)):
    for j in range(4):
        v = mat_ic.values[i, j]
        axes[0].text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7.6,
                     color="white" if v > 0.415 else "#1E293B", fontweight="bold" if v >= mat_ic.values[:, j].max() - 1e-4 else "normal")
axes[0].grid(False)

im2 = axes[1].imshow(mat_ql.values, cmap="Blues_r", aspect="auto", vmin=0.59, vmax=0.92)
axes[1].set_xticks(range(4)); axes[1].set_xticklabels(scope_lbls, fontsize=8.2)
axes[1].set_yticks(range(len(CORE15))); axes[1].set_yticklabels([""] * len(CORE15))
axes[1].set_title("QLIKE theo 4 lát cắt (↓ tốt hơn)")
for i in range(len(CORE15)):
    for j in range(4):
        v = mat_ql.values[i, j]
        axes[1].text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7.6,
                     color="white" if v < 0.65 else "#1E293B", fontweight="bold" if v <= mat_ql.values[:, j].min() + 1e-4 else "normal")
axes[1].grid(False)

plt.tight_layout()
rp.save(fig, "fig08_vn30_heatmap_scopes.png")
plt.show()"""),

        md("""## 3. Độ ổn định qua 3 lần khởi tạo (mean ± std)

Đánh giá độ dao động giữa 3 seed `[0, 1, 2]` cho các mô hình tổ hợp chính và `RG-ResMoE` / `MLP-S`."""),

        code("""err_models = ["Equal3_noVIX", "Intercept3_noVIX", "Gate3_noVIX", "Equal", "Intercept", "Gate4", "RG-ResMoE", "MLP-S"]
ps_all = vn_seed[(vn_seed["scope"] == "all") & (vn_seed["model"].isin(err_models))]
stats_s = ps_all.groupby("model")[["IC", "RMSE", "QLIKE"]].agg(["mean", "std"]).loc[err_models]
display(stats_s.round(5))

fig, axes = rp.figure(height=3.4, width=7.6, nrows=1, ncols=3)
y_p = np.arange(len(err_models))
cols_e = [rp.TEAL, rp.TEAL, rp.TEAL, rp.BLUE, rp.BLUE, rp.ORANGE, rp.RED, rp.GRAY]

for ax, met, title in zip(axes, ["IC", "RMSE", "QLIKE"], ["IC (↑)", "RMSE (↓)", "QLIKE (↓)"]):
    means = stats_s[(met, "mean")].values
    stds = stats_s[(met, "std")].values
    for idx in range(len(err_models)):
        ax.errorbar(means[idx], y_p[idx], xerr=stds[idx], fmt="o", color=cols_e[idx], ecolor=cols_e[idx],
                    capsize=3, ms=5, lw=1.3)
    ax.set_yticks(y_p)
    ax.set_yticklabels(err_models if met == "IC" else [""] * len(err_models), fontsize=8.3)
    ax.invert_yaxis()
    ax.set_title(title)
    rp.clean_axes(ax, "x")

plt.tight_layout()
rp.save(fig, "fig09_vn30_seed_errorbars.png")
plt.show()"""),

        md("""## 4. Tác động hai mặt của VIX Mỹ trên cổ phiếu VN30 (`Có VIX − Bỏ VIX`)

Biểu đồ chênh lệch (tương tự Hình 11 của báo cáo mẫu) cho thấy kết quả rất đáng chú ý:
- Với **tất cả 6 mô hình đơn lẻ** (mạng nơ-ron & cây), thêm VIX Mỹ làm **tăng RMSE và giảm IC** (gây nhiễu).
- Ngược lại, khi tách VIX thành chuyên gia `Implied` riêng và phối hợp trong tổ hợp 4 chuyên gia (`Equal` / `Intercept` / `Gate4`), nó kéo **IC tăng thêm +0,82 đến +1,19 điểm phần trăm** và **giảm QLIKE rõ rệt**, dù RMSE tăng nhẹ."""),

        code("""pairs_vix = [
    ("EGARCH_Informer", "EGARCH_Informer_noVIX", "EGARCH-Informer"),
    ("MoE_2522", "MoE_noVIX", "MoE 2/5/22"),
    ("GRU", "GRU_noVIX", "GRU"),
    ("HistGB", "HistGB_noVIX", "HistGB"),
    ("RF", "RF_noVIX", "Random Forest"),
    ("ExtraTrees", "ExtraTrees_noVIX", "ExtraTrees"),
    ("Gate4", "Gate3_noVIX", "Gate4 vs Gate3_noVIX"),
    ("Intercept", "Intercept3_noVIX", "Intercept vs Intercept3_noVIX"),
    ("Equal", "Equal3_noVIX", "Equal vs Equal3_noVIX"),
]
vix_rows = []
for m_v, m_nv, lbl in pairs_vix:
    vix_rows.append(dict(
        Nhóm=lbl,
        d_IC=(vn_all.loc[m_v, "IC"] - vn_all.loc[m_nv, "IC"]) * 100.0,
        d_RMSE=(vn_all.loc[m_v, "RMSE"] - vn_all.loc[m_nv, "RMSE"]) * 100.0,
        d_QLIKE=vn_all.loc[m_v, "QLIKE"] - vn_all.loc[m_nv, "QLIKE"],
    ))
df_vix = pd.DataFrame(vix_rows)
display(df_vix.round(4))

fig, axes = rp.figure(height=3.8, width=7.6, nrows=1, ncols=2)
y = np.arange(len(df_vix))

c_ic = [rp.BLUE if v > 0 else rp.ORANGE for v in df_vix["d_IC"]]
axes[0].barh(y, df_vix["d_IC"], color=c_ic, height=0.62)
axes[0].axvline(0, color="#334155", lw=0.9)
for i, v in enumerate(df_vix["d_IC"]):
    axes[0].text(v + (0.08 if v >= 0 else -0.08), i, f"{v:+.2f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.0)
axes[0].set_yticks(y); axes[0].set_yticklabels(df_vix["Nhóm"], fontsize=8.4)
axes[0].set_xlim(-2.9, 2.0)
axes[0].set_xlabel("Δ IC (điểm phần trăm; > 0: VIX có lợi)")
axes[0].set_title("Ảnh hưởng VIX lên IC")
rp.clean_axes(axes[0], "x")

c_rm = [rp.BLUE if v < 0 else rp.ORANGE for v in df_vix["d_RMSE"]]
axes[1].barh(y, df_vix["d_RMSE"], color=c_rm, height=0.62)
axes[1].axvline(0, color="#334155", lw=0.9)
for i, v in enumerate(df_vix["d_RMSE"]):
    axes[1].text(v + (0.04 if v >= 0 else -0.04), i, f"{v:+.2f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.0)
axes[1].set_yticks(y); axes[1].set_yticklabels([""] * len(df_vix))
axes[1].set_xlim(-0.2, 1.35)
axes[1].set_xlabel("Δ RMSE × 100 (< 0: VIX có lợi)")
axes[1].set_title("Ảnh hưởng VIX lên RMSE")
rp.clean_axes(axes[1], "x")

plt.tight_layout()
rp.save(fig, "fig10_vix_ablation_delta.png")
plt.show()"""),

        md("""## 5. Trọng số cổng qua 37 cửa sổ VN30 và hiệu năng theo năm (2018–2026)"""),

        code("""fig, axes = rp.figure(height=3.4, width=7.6, nrows=1, ncols=2)
axes[0].stackplot(w4_vn["block"], [w4_vn[c] for c in ["EWMA", "ExtraTrees", "GRU", "Implied"]],
                  labels=["EWMA", "ExtraTrees", "GRU", "Implied"],
                  colors=[rp.GRAY, rp.BLUE, rp.ORANGE, rp.GREEN], alpha=0.84)
axes[0].set_xlim(0, 36); axes[0].set_ylim(0, 1)
axes[0].set_title("Trọng số trung bình Gate4 (VN30)", pad=34)
axes[0].set_xlabel("Cửa sổ (0 → 36)")
axes[0].set_ylabel("Trọng số")
axes[0].legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.21), fontsize=8.0)
rp.clean_axes(axes[0], "none")

axes[1].stackplot(w3_vn["block"], [w3_vn[c] for c in ["EWMA", "ExtraTrees_noVIX", "GRU_noVIX"]],
                  labels=["EWMA", "ExtraTrees_noVIX", "GRU_noVIX"],
                  colors=[rp.GRAY, rp.BLUE, rp.ORANGE], alpha=0.84)
axes[1].set_xlim(0, 36); axes[1].set_ylim(0, 1)
axes[1].set_title("Trọng số trung bình Gate3_noVIX (VN30)", pad=34)
axes[1].set_xlabel("Cửa sổ (0 → 36)")
axes[1].legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.21), fontsize=8.0)
rp.clean_axes(axes[1], "none")

plt.tight_layout()
rp.save(fig, "fig11_vn30_gate_weights.png")
plt.show()

yrs_vn = list(range(2018, 2027))
fig, axes = rp.figure(height=3.3, width=7.6, nrows=1, ncols=3)
specs_y = [
    ("Equal3_noVIX", rp.TEAL, "-"),
    ("Equal", rp.BLUE, "-"),
    ("Intercept", rp.GREEN, "--"),
    ("Gate4", rp.ORANGE, "-."),
    ("RG-ResMoE", rp.RED, ":"),
]
for m, c, ls in specs_y:
    sub = vn_year[vn_year["model"] == m].set_index("year").loc[yrs_vn]
    axes[0].plot(yrs_vn, sub["IC"], marker="o", ms=3.5, lw=1.5, ls=ls, color=c, label=m)
    axes[1].plot(yrs_vn, sub["RMSE"], marker="o", ms=3.5, lw=1.5, ls=ls, color=c, label=m)
    axes[2].plot(yrs_vn, sub["QLIKE"], marker="o", ms=3.5, lw=1.5, ls=ls, color=c, label=m)

for ax, t in zip(axes, ["IC theo năm (↑)", "RMSE theo năm (↓)", "QLIKE theo năm (↓)"]):
    ax.set_title(t)
    ax.set_xticks([2018, 2020, 2022, 2024, 2026])
    rp.clean_axes(ax, "y")

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
plt.tight_layout(rect=[0, 0, 1, 0.94])
rp.save(fig, "fig12_vn30_yearly.png")
plt.show()"""),

        md("""## 6. Kiểm định thống kê ghép cặp và đối chiếu chuyển giao Mỹ → VN30"""),

        code("""display(vn_tests[vn_tests["scope"].isin(["all", "all_novix"])][["scope", "metric", "lhs", "rhs", "delta", "p", "bonferroni", "n_days"]].round(5))

# US vs VN30 transfer comparison for shared core models
gm_us = pd.read_csv(US_SCR / "gate_mean.csv")
gm_us = gm_us[gm_us["scope"] == "all"].set_index("model")
c_us = pd.read_csv(US_SCR / "comparison.csv").set_index("model")
s7_us = pd.read_csv(US_RES / "scores.csv")
s7_us = s7_us[s7_us["scope"] == "paper"].set_index("model")

transfer_specs = [
    ("Persistence", c_us.loc["Persistence"], vn_all.loc["Persistence"]),
    ("HAR", c_us.loc["HAR"], vn_all.loc["HAR"]),
    ("Ridge", c_us.loc["Ridge"], vn_all.loc["Ridge"]),
    ("EGARCH_Informer", gm_us.loc["EGARCH_Informer"], vn_all.loc["EGARCH_Informer"]),
    ("MLP-S", s7_us.loc["MLP-S"], vn_all.loc["MLP-S"]),
    ("RG-ResMoE", gm_us.loc["RG-ResMoE"], vn_all.loc["RG-ResMoE"]),
    ("MoE 2/5/22", gm_us.loc["MoE 2/5/22"], vn_all.loc["MoE_2522"]),
    ("Gate3", gm_us.loc["Gate3"], vn_all.loc["Gate3"]),
    ("Gate4", gm_us.loc["Gate4"], vn_all.loc["Gate4"]),
    ("Intercept", gm_us.loc["Intercept"], vn_all.loc["Intercept"]),
    ("Equal", gm_us.loc["Equal"], vn_all.loc["Equal"]),
]
tr_df = pd.DataFrame([
    dict(Mô_hình=n, US_IC=u["IC"], VN_IC=v["IC"], US_R2=u["R2"], VN_R2=v["R2"], US_QLIKE=u["QLIKE"], VN_QLIKE=v["QLIKE"])
    for n, u, v in transfer_specs
])
display(tr_df.round(4))

fig, axes = rp.figure(height=4.0, width=7.6, nrows=1, ncols=2)
y = np.arange(len(tr_df))
h = 0.36
axes[0].barh(y - h/2, tr_df["US_IC"], height=h, color=rp.BLUE, label="Cổ phiếu Mỹ (1.027 mã)")
axes[0].barh(y + h/2, tr_df["VN_IC"], height=h, color=rp.ORANGE, label="VN30 (30 mã)")
axes[0].set_yticks(y); axes[0].set_yticklabels(tr_df["Mô_hình"], fontsize=8.4)
axes[0].set_xlabel("IC (↑ tốt hơn)")
axes[0].set_title("Chuyển giao xếp hạng rủi ro (IC)")
axes[0].set_xlim(0.30, 0.62)
rp.clean_axes(axes[0], "x")

axes[1].barh(y - h/2, tr_df["US_QLIKE"], height=h, color=rp.BLUE, label="Cổ phiếu Mỹ (1.027 mã)")
axes[1].barh(y + h/2, tr_df["VN_QLIKE"], height=h, color=rp.ORANGE, label="VN30 (30 mã)")
axes[1].set_yticks(y); axes[1].set_yticklabels([""] * len(tr_df))
axes[1].set_xlabel("QLIKE (↓ tốt hơn)")
axes[1].set_title("Chuyển giao hiệu chỉnh phương sai (QLIKE)")
axes[1].set_xlim(0.50, 0.95)
rp.clean_axes(axes[1], "x")

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
plt.tight_layout(rect=[0, 0, 1, 0.94])
rp.save(fig, "fig13_us_vs_vn30_transfer.png")
plt.show()"""),

        md("""## 7. Kiểm chứng qua 6 mốc giai đoạn lịch sử VN30 (M1 → M6)

Đánh giá riêng 6 mô hình đại diện (`HAR`, `EGARCH`, `RG-ResMoE`, `Equal`, `Intercept`, `Gate4`) trên 6 kịch bản chia mốc theo các sự kiện lớn của VN30:
- **M1:** Train `2015–2018` | Val `2019` | Test `2020` (Tiền COVID → COVID-19)
- **M2:** Train `2015–2020` | Val `2021` | Test `2022` (Bình ổn + COVID → Sập 2022)
- **M3:** Train `2020–2022` | Val `2023` | Test `2024` (Từ COVID → Năm êm 2024)
- **M4:** Train `2020–2023` | Val `2024` | Test `2025–2026` (Từ COVID → Mới nhất)
- **M5:** Train `2015–2023` | Val `2024` | Test `2025–2026` (Toàn bộ từ 2015 → Mới nhất)
- **M6:** Train `2021–2023` | Val `2024` | Test `2025–2026` (Hậu COVID bỏ 2020 → Mới nhất)"""),

        code("""ms = pd.read_csv(VN_RES / "milestones" / "milestones_summary.csv")
ms_models = ["HAR", "EGARCH", "RG-ResMoE", "Equal", "Intercept", "Gate4"]
mids = ["M1", "M2", "M3", "M4", "M5", "M6"]
piv_ic_m = ms.pivot(index="model", columns="milestone", values="IC").loc[ms_models, mids]
piv_ql_m = ms.pivot(index="model", columns="milestone", values="QLIKE").loc[ms_models, mids]
piv_rm_m = ms.pivot(index="model", columns="milestone", values="RMSE").loc[ms_models, mids]
display(piv_ic_m.round(4))
display(piv_ql_m.round(4))
display(piv_rm_m.round(4))

fig, axes = rp.figure(height=3.4, width=7.6, nrows=1, ncols=2)
x = np.arange(len(mids))
w = 0.13
cm = {"HAR": "#94A3B8", "EGARCH": rp.GRAY, "RG-ResMoE": rp.RED, "Equal": rp.BLUE, "Intercept": rp.GREEN, "Gate4": rp.ORANGE}
for i, m in enumerate(ms_models):
    off = (i - 2.5) * w
    axes[0].bar(x + off, piv_ic_m.loc[m].values, width=w, color=cm[m], label=m)
    axes[1].bar(x + off, piv_ql_m.loc[m].values, width=w, color=cm[m], label=m)

axes[0].set_xticks(x); axes[0].set_xticklabels(mids)
axes[0].set_ylim(0.30, 0.55)
axes[0].set_ylabel("IC (↑ tốt hơn)")
axes[0].set_title("IC qua 6 mốc giai đoạn (M1 → M6)")
rp.clean_axes(axes[0], "y")

axes[1].set_xticks(x); axes[1].set_xticklabels(mids)
axes[1].set_ylim(0.50, 0.85)
axes[1].set_ylabel("QLIKE (↓ tốt hơn)")
axes[1].set_title("QLIKE qua 6 mốc giai đoạn (M1 → M6)")
rp.clean_axes(axes[1], "y")

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04), fontsize=8.3)
plt.tight_layout(rect=[0, 0, 1, 0.94])
rp.save(fig, "fig14_vn30_milestones.png")
plt.show()"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def main():
    builders = [
        ("01_data_exploration_and_audit.ipynb", build_nb01),
        ("02_us_panel_benchmark_and_screening.ipynb", build_nb02),
        ("03_vn30_panel_evaluation_and_ablation.ipynb", build_nb03),
    ]
    ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
    for fname, fn in builders:
        nb = fn()
        path = NB_DIR / fname
        print(f"Building and executing {fname}...", flush=True)
        ep.preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
        nbf.write(nb, path)
        print(f"  OK -> {path}", flush=True)


if __name__ == "__main__":
    main()
