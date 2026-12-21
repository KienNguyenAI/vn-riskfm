"""Build an offline, expandable results page directly from scores.csv."""
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
s=pd.read_csv(OUT/'scores.csv')
dm=pd.read_csv(OUT/'dm.csv')
style=(HERE.parent/'benchmark'/'template.html').read_text('utf8').split('<style>')[1].split('</style>')[0]
names={'Adaptive':'Adaptive Lookback','Static':'Trọng số cố định','MLP22':'MLP 22 phiên','MLP2':'MLP 2 phiên',
       'MLP5':'MLP 5 phiên','EGARCH_Informer':'EGARCH–Informer chạy lại','Gate4':'MoE 4 chuyên gia','MoE':'MoE 2/5/22',
       'mean22':'Trung bình 22 phiên','EWMA':'EWMA','EGARCH':'EGARCH'}
markets={'sp500':'S&P 500','vn30':'VN30','sp500_history':'S&P 500 · Kiểm tra hồi cứu','nasdaq':'Nasdaq Composite','dow':'Dow Jones'}
roles={'Adaptive':'Đề xuất','Static':'Bỏ thích nghi','EGARCH':'Baseline','EGARCH_Informer':'Theo paper',
       'MLP22':'Bỏ mặt nạ','MLP2':'Mạng đơn','MLP5':'Mạng đơn','Gate4':'Đề xuất cũ','MoE':'Đề xuất cũ',
       'mean22':'Baseline','EWMA':'Baseline'}
def fmt(v,k=5):return f'{v:.{k}f}'.replace('.',',')
def cls(name):return {'Adaptive':'ours','EGARCH_Informer':'paper','EGARCH':'base'}.get(name,'')
page=['''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Adaptive Lookback · Kết quả thử nghiệm</title><style>'''+style+'''
tr.base{background:#ffefd7;color:#744819;font-weight:650}summary{cursor:pointer}h2{font-size:21px;margin-top:28px}
td:nth-child(3){font-size:14px}details{padding:12px}h3{font-size:15px}</style>
<main><small>DỰ BÁO BIẾN ĐỘNG &nbsp; / &nbsp; ADAPTIVE LOOKBACK</small>
<h1>Thay đổi trọng số theo ngày có giúp ích?</h1>
<p><b>Chưa đủ bằng chứng để chọn mô hình.</b> Trong 16 so sánh giai đoạn 2024–2026, mô hình mới giảm RMSE so với bản chạy lại của paper 9 lần, so với EGARCH 5 lần và so với bản trọng số cố định 8 lần.</p>
<h2>Kết quả S&amp;P 500 và VN30 năm 2024</h2>
<p>MSE nhân 100 triệu. Số thấp hơn tốt hơn. Nền xanh lá là mô hình mới.</p>
<div class="box"><table><thead><tr><th>Vai trò</th><th>Mô hình</th><th>S&amp;P 500 +1</th><th>S&amp;P 500 +5</th><th>VN30 +1</th><th>VN30 +5</th></tr></thead><tbody>''']
for name in ['EGARCH','EGARCH_Informer','MLP22','Static','Adaptive']:
    vals=[s[(s.market==m)&(s.period=='2024')&(s.h==h)&(s.model==name)].MSE.item() for m in ('sp500','vn30') for h in (1,5)]
    page.append(f'<tr class="{cls(name)}"><td>{roles[name]}</td><td>{names[name]}</td>'+''.join('<td>'+fmt(v)+'</td>' for v in vals)+'</tr>')
page.append('''</tbody></table></div><h2>Kiểm tra riêng trên 2006–2008</h2>
<p>Ngưỡng đặt trước là giảm ít nhất 2% RMSE so với EGARCH ở cả hai kỳ. Số âm biểu thị sai số tăng. Cột p đã hiệu chỉnh Holm cho 8 kiểm định.</p>
<div class="box"><table><thead><tr><th>Kỳ</th><th>Đối chứng</th><th>RMSE đối chứng</th><th>RMSE đề xuất</th><th>Mức giảm</th><th>p Holm</th></tr></thead><tbody>''')
for row in dm[dm.main].sort_values(['h','ref']).itertuples():
    g=s[(s.market=='sp500_history')&(s.h==row.h)].set_index('model')
    page.append(f'<tr><td>t+{row.h}</td><td>{names[row.ref]}</td><td>{fmt(g.loc[row.ref,"RMSE"])}</td><td>{fmt(g.loc["Adaptive","RMSE"])}</td><td>{fmt(row.gain_pct,3)}%</td><td>{fmt(row.holm_p,3)}</td></tr>')
page.append('''</tbody></table></div><h2>Chi tiết từng thị trường</h2>
<p>Chọn giai đoạn để xem xếp hạng theo RMSE. RMSE và MAE nhân 10.000. Biến đích là bình phương lợi suất log của riêng phiên t+1 hoặc t+5.</p>''')
for market,title in markets.items():
    for period,d in s[s.market==market].groupby('period'):
        label={'2024':'2024','2025-26':'2025 đến 18/12/2026','2006-08':'2006–2008'}[period]
        page.append(f'<details><summary>{title} · {label} · {d.n.iloc[0]} phiên mỗi kỳ</summary>')
        for h,t in d.groupby('h'):
            page.append(f'<h3>Phiên t+{h}</h3><div class="box"><table><thead><tr><th>Hạng</th><th>Mô hình</th><th>Vai trò</th><th>MSE</th><th>RMSE</th><th>MAE</th></tr></thead><tbody>')
            for r in t.sort_values('RMSE').itertuples():
                page.append(f'<tr class="{cls(r.model)}"><td>{r.rank}</td><td>{names[r.model]}</td><td>{roles[r.model]}</td><td>{fmt(r.MSE)}</td><td>{fmt(r.RMSE)}</td><td>{fmt(r.MAE)}</td></tr>')
            page.append('</tbody></table></div>')
        page.append('</details>')
page.append('''<p class="note">Các điểm do nhóm chạy lại. Chưa tái lập chính xác điểm công bố của <a href="https://www.mdpi.com/2227-7390/13/19/3108">EGARCH–Informer 2025</a>. Các năm gần đây từng được xem khi hình thành giả thuyết. Lịch sử 2006–2008 được kiểm tra riêng, với hai lần ước lượng lại EGARCH do bất ổn số học.</p>
<a href="results/scores.csv">Điểm gốc</a> · <a href="results/dm.csv">Kiểm định</a> · <a href="../experts/So_sanh_MoE.html">Đợt MoE</a></main></html>''')
html=''.join(page)
assert html.count('<details>')==9 and html.count('<tr class=')==len(s)+5
(HERE/'Ket_qua.html').write_text(html,'utf8')
