"""Combine the 24-model benchmark and nine tree/gate comparisons."""
from pathlib import Path
from scipy.stats import norm
import pandas as pd,numpy as np
from screen_score import folder,summary,cache,nets
def compile_scores():
    frames=[]
    for j in range(30):
        t=pd.read_csv(cache/f'daily_{j:02}.csv')
        g=pd.read_csv(cache/f'gate_{j:02}.csv')
        assert t.groupby('Date').n.first().equals(g.groupby('Date').n.first())
        assert t.groupby('Date').safe.first().equals(g.groupby('Date').safe.first())
        frames.extend([t,g])
    z=pd.concat(frames,ignore_index=True)
    assert len(z)==33*1890 and not z.duplicated(['Date','model']).any()
    assert z.groupby('Date').n.nunique().max()==1
    assert z.groupby('Date').sy.std().max()<1e-7
    s=summary(z)
    assert s.n.eq(1926926).all() and s.days.eq(1890).all()
    base=pd.read_csv(folder/'all.csv',index_col=0)
    np.testing.assert_allclose(s.loc[base.index],base,rtol=1e-7)
    boundary=summary(z[z.safe])
    s.to_csv(folder/'comparison.csv')
    boundary.to_csv(folder/'comparison_boundary.csv')
    years=pd.concat({k:summary(g) for k,g in z.groupby(z.Date.str[:4])},names=['year'])
    years.to_csv(folder/'comparison_yearly.csv')
    blocks=pd.concat({k:summary(g) for k,g in z.groupby('block')},names=['block'])
    blocks.to_csv(folder/'comparison_blocks.csv')
    tests=[]
    for field,v in [('MSE',z.sse/z.n),('IC',z.IC),('QLIKE',z.sq/z.n)]:
        table=z.assign(value=v).pivot(index='Date',columns='model',values='value')
        for ref in ['RG-ResMoE','EGARCH_Informer']:
            for k in s.index:
                if k==ref:continue
                d=(table[k]-table[ref]).to_numpy()
                u=d-d.mean()
                se=np.sqrt(u@u+2*sum((1-i/5)*u[i:]@u[:-i] for i in range(1,5)))/len(u)
                p=2*norm.sf(abs(d.mean()/se))
                tests.append(dict(model=k,reference=ref,metric=field,delta=d.mean(),p=p,bonferroni=min(1.,p*192)))
    pd.DataFrame(tests).to_csv(folder/'paired.csv',index=False)
    return s,boundary,years,blocks
metrics=['IC','RMSE','R2','ICIR','QLIKE']
pretty={'MoE':'MoE 2/5/22 · sàng lọc','MoE_original':'MoE 2/5/22 · lịch cũ','EGARCH_Informer':'EGARCH–Informer',
        'Ridge_state':'Ridge (+z)','EGARCH':'EGARCH · xấp xỉ','Equal':'Trung bình 4 chuyên gia'}
def table(s):
    rows=[]
    for i,(k,r) in enumerate(s.iterrows(),1):
        cls='ref' if k in ('RG-ResMoE','EGARCH_Informer') else 'own' if k in ('MoE','MoE_original','Gate4','Adaptive') else ''
        row=f'<tr class="{cls}"><td>{i}</td><td>{pretty.get(k,k)}</td>'
        for col in metrics:
            best=s[col].min() if col in ('RMSE','QLIKE') else s[col].max()
            mark='best' if r[col]==best else ''
            row+=f'<td class="{mark}">{r[col]:.5f}</td>'
        rows.append(row+'</tr>')
    return '<div><table><thead><tr><th>#</th><th>Mô hình</th><th>IC ↑</th><th>RMSE ↓</th><th>R² ↑</th><th>ICIR ↑</th><th>QLIKE ↓</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
def report():
    s,b,y,w=compile_scores()
    best=s.index[0]
    other=s.loc[nets].sort_values('RMSE').index[0]
    content="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>So sánh mô hình trên cổ phiếu Mỹ</title>
<style>body{max-width:1050px;margin:3% auto;padding:0 15px;font:16px/1.55 system-ui;color:#19324a}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}div{overflow:auto}td,th{text-align:right;white-space:nowrap;padding:7px 10px;border-bottom:1px solid #d2dde5}
th{background:#143754;color:white}td:nth-child(2),th:nth-child(2){text-align:left}
.ref{background:#e6effb}.own{background:#fff2c9}.best{background:#b3ebd2;color:#104e38;font-weight:700}
small,a{color:#16567a}summary{cursor:pointer;font-weight:600;padding:12px 0}h1,h2{line-height:1.2}
@media print{body{font-size:10pt}tr{break-inside:avoid}}</style>"""
    multi=pd.read_csv(folder/'gate_mean.csv',index_col=[0,1])
    multi=multi[multi.seeds==3]
    content+=f"""<small>THỰC NGHIỆM THĂM DÒ · 1.027 CỔ PHIẾU MỸ · 17/04/2018 – 21/10/2025</small>
<h1>Dự báo biến động 5 phiên</h1>
<h2>Kiểm tra lại với 3 lần khởi tạo</h2>
<p>Gate4 kết hợp EWMA, ExtraTrees, GRU và ước lượng từ VIX theo trạng thái thị trường.
Gate3 bỏ thành phần VIX trực tiếp. Intercept học bộ trọng số cố định cho từng cửa sổ.
Trung bình 4 chuyên gia chia đều trọng số phương sai. Thay đổi seed của GRU, giữ nguyên cây và học lại cổng.
MoE 2/5/22 trong phần này dùng lịch huấn luyện cũ.</p>
{table(multi.loc['all'].sort_values('RMSE'))}
<details><summary>Chấm lại khi bỏ năm 2020</summary>{table(multi.loc['without2020'].sort_values('RMSE'))}</details>
<details><summary>Chấm lại khi bỏ các ngày sát ranh giới</summary>{table(multi.loc['boundary'].sort_values('RMSE'))}</details>
<p><a href="gate_per_seed.csv">Điểm từng lần</a> · <a href="gate_yearly.csv">Điểm theo năm</a> · <a href="gate_tests.csv">Kiểm định Gate4</a></p>
<h2>Sàng lọc 33 cấu hình với một lần chạy</h2>
<p>30 cửa sổ · 1.890 ngày · 1.926.926 cặp cổ phiếu–ngày mỗi cấu hình. Xếp theo RMSE thấp đến cao.
<b>{pretty.get(best,best)}</b> có RMSE thấp nhất toàn bảng. Trong 15 mạng chạy cùng ngân sách, mô hình có RMSE thấp nhất là <b>{pretty.get(other,other)}</b>.</p>
<p>Ô xanh lá đánh dấu điểm tốt nhất từng cột. Dòng xanh dương là hai mô hình tham chiếu chạy tại máy. Màu vàng đánh dấu các phương án của dự án cần chú ý.</p>
<p>IC đo thứ hạng biến động giữa các mã trong ngày. ICIR đo độ ổn định của IC. RMSE và R² đo sai số dự báo mức biến động. QLIKE phạt mạnh dự báo quá thấp.
Trên cùng mẫu, RMSE và R² cho cùng thứ tự. Các điểm số không đo lợi nhuận.</p>
{table(s)}
<h2>Cách đọc kết quả</h2>
<p>Một lần khởi tạo (seed 0) cho mỗi mạng. Hai dòng MoE có cùng kiến trúc và khác cách huấn luyện. Kết quả của RG-ResMoE và MoE lịch cũ lấy từ seed 0 đã chạy trước đó. EGARCH–Informer là bản dự án chuyển sang nhãn 5 phiên trên nhiều cổ phiếu. Đây là điểm thực nghiệm tại máy, chưa phải kết quả trung bình nhiều lần chạy.</p>
<p>EGARCH giữ tham số cố định, 623 mã dùng tham số riêng, 404 mã dùng trung vị. Gate3 và Gate4 dùng trọng số đều khi chưa có lịch sử. Các mô hình khác nhau về đầu vào và ngân sách. Ridge (+z) có 3 dự báo dưới ngưỡng 0,0001, khiến QLIKE rất lớn.</p>
<details><summary>15 mạng dùng cùng 128 bước cập nhật mỗi cửa sổ</summary>{table(s.loc[nets].sort_values('RMSE'))}</details>
<details><summary>Kiểm tra độ nhạy khi bỏ các ngày sát ranh giới</summary>
<p>Giữ {int(b.days.iloc[0])} ngày, bỏ ít nhất 5 phiên đầu mỗi cửa sổ. Chấm lại dự báo, chưa loại chồng lấn nhãn giữa huấn luyện và xác thực.</p>{table(b)}</details>
<h2>Chi tiết theo năm</h2><p>2018 và 2025 là hai năm không trọn vẹn.</p>"""
    for year,g in y.groupby(level=0):
        content+=f'<details><summary>{year}</summary>{table(g.droplevel(0))}</details>'
    content+='''<p><a href="comparison.csv">CSV toàn kỳ</a> · <a href="comparison_yearly.csv">Theo năm</a> · <a href="comparison_blocks.csv">Theo cửa sổ</a> · <a href="paired.csv">Kiểm định ghép cặp</a> · <a href="../../SCREEN.md">Phương pháp và nguồn</a></p></html>'''
    (folder/'comparison.html').write_text(content,encoding='utf-8')
    print(s.round(5).to_string())
if __name__=='__main__':report()
