"""Render the matched comparison without external dependencies other than pandas."""
from pathlib import Path
import pandas as pd
dest=Path(__file__).parent/'results'
s=pd.read_csv(dest/'scores.csv')
runs=pd.read_csv(dest/'per_seed.csv')
metrics=['IC','RMSE','R2','ICIR','QLIKE']
rg='RG-ResMoE'
moe='MoE 2/5/22'
order=[rg,moe,'MLP-S','HAR','Ridge','Ridge_state','Persistence']
main=s[s.scope=='paper'].set_index('model').loc[order]
check=s[s.scope=='boundary_check'].set_index('model').loc[order]
a,b=main.loc[moe],main.loc[rg]
def table(d,ref=False):
    body=''
    if ref:
        body='<tr class="ref"><td>RG-ResMoE · tác giả (30)</td><td>0.5469</td><td>0.2304</td><td>0.2921</td><td>6.138</td><td>0.735</td></tr>'
    for name,row in d.iterrows():
        cls='own' if name.startswith(moe) else ''
        body+=f'<tr class="{cls}"><td>{name.replace("Ridge_state","Ridge (+z)")}</td>'
        for k in metrics:
            top=d[k].min() if k in ['RMSE','QLIKE'] else d[k].max()
            cl='best' if row[k]==top and ref else ''
            body+=f'<td class="{cl}">{row[k]:.5f}</td>'
        body+='</tr>'
    return '<div><table><thead><tr><th>Mô hình</th><th>IC ↑</th><th>RMSE ↓</th><th>R² ↑</th><th>ICIR ↑</th><th>QLIKE ↓</th></tr></thead><tbody>'+body+'</tbody></table></div>'
sub=runs[(runs.scope=='paper')&runs.model.isin([rg,moe,'MLP-S'])].copy()
sub.index=sub.model+' · seed '+sub.seed.astype(str)
daily=pd.concat([pd.read_csv(dest/f'daily_{int(i)}.csv',parse_dates=['Date'])
                 for i in sub.seed.unique()],ignore_index=True)
yearly=[]
for (year,seed,name),g in daily.groupby([daily.Date.dt.year,'seed','model']):
    n=g.n.sum()
    yearly.append(dict(year=year,model=name,days=len(g),n=n,IC=g.IC.mean(),
        RMSE=(g.sse.sum()/n)**.5,R2=1-g.sse.sum()/(g.sy2.sum()-g.sy.sum()**2/n),
        ICIR=g.IC.mean()/g.IC.std(ddof=0),QLIKE=g.sq.sum()/n))
years=pd.DataFrame(yearly).groupby(['year','model']).mean()
years.to_csv(dest/'yearly.csv')
windows=[]
for (block,seed,name),g in daily.groupby(['block','seed','model']):
    windows.append(dict(block=block,seed=seed,model=name,start=g.Date.min(),end=g.Date.max(),
        IC=g.IC.mean(),RMSE=(g.sse.sum()/g.n.sum())**.5,QLIKE=g.sq.sum()/g.n.sum()))
windows=pd.DataFrame(windows)
windows.to_csv(dest/'windows.csv',index=False)
problem=windows[(windows.block==28)&windows.model.isin([rg,moe])]
def block_scores(name):
    return ', '.join(f'{v:.4f}' for v in problem[problem.model==name].sort_values('seed').RMSE)
def omit28(name):
    g=daily[(daily.block!=28)&(daily.model==name)].groupby('seed')[['sse','n']].sum()
    return (g.sse/g.n).pow(.5).mean()
diff=years.xs(moe,level='model')[metrics]-years.xs(rg,level='model')[metrics]
diff.index=diff.index.astype(str)
wins=lambda x,y: sum(x[k]<y[k] if k in ['RMSE','QLIKE'] else x[k]>y[k] for k in metrics)
html="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MoE 2/5/22 và RG-ResMoE</title>
<style>body{margin:4% auto;padding:0 18px;max-width:980px;color:#162b41;font:16px/1.55 system-ui}
h1,h2{line-height:1.22}h2{margin-top:2em}div{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:9px;border-bottom:1px solid #dde6ef;white-space:nowrap}
th{background:#123557;color:white}td:first-child,th:first-child{text-align:left}
.ref{background:#edf0f3}.own{background:#fff0cc;font-weight:bold}.best{color:#00624e;background:#d7f7e7;font-weight:bold}
a{color:#005699}small{color:#41647e} @media print{body{font-size:10pt}tr,table{break-inside:avoid}}</style>"""
html+=f"""<small>CỔ PHIẾU MỸ &nbsp; / &nbsp; BIẾN ĐỘNG 5 PHIÊN TIẾP THEO</small>
<h1>MoE 2/5/22 so với RG-ResMoE</h1>
<p>MoE 2/5/22 thắng {wins(a,b)}/5 chỉ số trước RG-ResMoE chạy lại và {wins(a,main.loc['Persistence'])}/5 trước Persistence.
So với RG-ResMoE, chênh lệch IC là {a.IC-b.IC:+.4f} và chênh lệch RMSE tương đối là {a.RMSE/b.RMSE-1:+.2%}.</p>
<h2>Kết quả trên cùng mẫu kiểm tra</h2>
<p>17/04/2018 – 21/10/2025 · {int(a.days):,} ngày · {int(a.n):,} cặp cổ phiếu–ngày mỗi lần chạy. Dòng xám là số tác giả công bố.
Màu xanh đánh dấu kết quả tốt nhất trong các lần chạy tại máy. Màu vàng là mô hình của nhóm.</p>
{table(main,True)}
<p>RG-ResMoE, MLP-S và MoE dùng trung bình {int(a.seeds)} lần khởi tạo. Các mô hình tuyến tính và Persistence chạy một lần.
MLP-S là mạng nền lấy từ bước đầu của RG-ResMoE. Ridge (+z) có {int(main.loc['Ridge_state','clipped'])} dự báo dưới ngưỡng 0,0001 khiến QLIKE tăng mạnh.</p>
<p>IC đo khả năng xếp hạng cổ phiếu theo biến động mỗi ngày. ICIR bằng trung bình IC chia cho độ lệch chuẩn IC.
RMSE đo sai số theo đơn vị biến động năm hóa. R² so sánh tổng bình phương sai số với dự báo bằng trung bình mẫu kiểm tra.
QLIKE phạt mạnh khi dự báo phương sai quá thấp. Các chỉ số này không đo lợi nhuận giao dịch.</p>
<h2>Kiểm tra ảnh hưởng của ngày sát ranh giới</h2>
<p>Nhãn dùng 5 phiên tương lai. Bỏ 5 ngày đầu mỗi cửa sổ kiểm tra và mọi ngày chưa vượt ngày cuối của nhãn tập phát triển.
Còn {int(check.loc[moe,'days']):,} ngày. MoE thắng {wins(check.loc[moe],check.loc[rg])}/5 so với RG-ResMoE.
Đây là chấm lại dự báo cũ, vẫn còn khả năng chồng nhãn giữa huấn luyện và xác thực.</p>
{table(check)}
<h2>Chênh lệch theo năm</h2>
<p>MoE 2/5/22 trừ RG-ResMoE trên lịch gốc. Số dương có lợi cho MoE ở IC, R² và ICIR.
Số âm có lợi ở RMSE và QLIKE. Năm 2018 và 2025 chỉ bao gồm một phần năm.
<a href="yearly.csv">Điểm từng mô hình theo năm</a></p>
{table(diff).replace('<th>Mô hình</th>','<th>Năm</th>')}
<h2>Cửa sổ từ 23/04 đến 23/07/2025</h2>
<p>RMSE theo thứ tự seed của MoE là {block_scores(moe)}. Với RG-ResMoE là {block_scores(rg)}.
Nếu tạm bỏ cửa sổ này khỏi cả hai mô hình, RMSE gộp trung bình còn {omit28(moe):.5f} với MoE và {omit28(rg):.5f} với RG-ResMoE.
Đây là phân tích sau khi xem kết quả. Bảng chính vẫn giữ đủ 30 cửa sổ.
<a href="windows.csv">Từng cửa sổ và seed</a> · <a href="block28_daily.csv">Mức dự báo so với thực tế từng ngày</a></p>
<h2>Chi tiết từng lần khởi tạo</h2>{table(sub.sort_index())}
<h2>Phạm vi so sánh và nguồn</h2>
<p>1.027 mã trong bộ dữ liệu Mỹ của tác giả. MoE dùng lợi suất log, trị tuyệt đối của lợi suất và VIX trong 2, 5, 22 phiên.
RG-ResMoE dùng đặc trưng theo mã tác giả. Khác biệt đầu vào và cách tối ưu khiến ta chưa thể quy toàn bộ chênh lệch cho kiến trúc.</p>
<p><a href="https://arxiv.org/pdf/2608.12251#page=5">Bài báo, Bảng 3</a> (QLIKE) ·
<a href="https://github.com/JunyiYe/rg-resmoe/blob/5012deb5c6c376a85c31f55234df2ede4ac9ff3f/results/reference/final_metrics.txt">Bảng gốc của tác giả</a> (IC, RMSE, R², ICIR) ·
<a href="scores.csv">Tổng hợp CSV</a> · <a href="per_seed.csv">Từng lần chạy</a> · <a href="../README.md">Quy trình</a></p></html>"""
(dest/'comparison.html').write_text(html,encoding='utf8')
