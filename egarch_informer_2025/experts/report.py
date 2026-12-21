"""Build an offline comparison table with no runtime dependencies."""
from pathlib import Path
import csv,json
here=Path(__file__).resolve().parent
style=(here.parent/'benchmark'/'template.html').read_text('utf8').split('<style>')[1].split('</style>')[0]
with (here/'results'/'all_scores.csv').open(encoding='utf8') as fh:
    data=[{k:float(r[k]) if k in ('MSE','RMSE','MAE') else r[k] for k in
        ('model','market','period','h','n','first','last','MSE','RMSE','MAE')} for r in csv.DictReader(fh)]
assert len(data)==320
html="""<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thử nghiệm MoE trên bốn thị trường</title>
<style>STYLE_HERE
tr.baseline{background:#fff4df;color:#744819}article.baseline{border-color:#bc8228}
td:nth-child(3){font-size:13px}td:last-child{font-weight:650}.pos{color:#0a6956}.neg{color:#a34421}
</style>
<main>
<small>NGHIÊN CỨU BIẾN ĐỘNG &nbsp; / &nbsp; 04 THỊ TRƯỜNG</small>
<h1>Học trọng số có giúp dự báo tốt hơn?</h1>
<p>Trong 16 phép so sánh, mô hình bốn chuyên gia có RMSE thấp hơn bản EGARCH–Informer chạy lại 13 lần, thấp hơn chia đều 5 lần và thấp hơn EGARCH 4 lần.</p>
<nav>
<label>Thị trường<select id="market"><option value="sp500">S&amp;P 500</option><option value="vn30">VN30</option><option value="nasdaq">Nasdaq Composite</option><option value="dow">Dow Jones</option></select></label>
<label>Phiên cần dự báo<select id="h"><option value="1">t + 1</option><option value="5">t + 5</option></select></label>
<label>Giai đoạn<select id="period"><option>2024</option><option value="2025-26">2025 đến 18/12/2026</option></select></label>
<label>Xếp theo<select id="metric"><option>MSE</option><option>RMSE</option><option>MAE</option></select></label>
</nav>
<div id="caption"></div>
<section class="cards" id="cards"></section>
<p id="summary" aria-live="polite"></p>
<div class="box"><table><thead><tr><th>Hạng</th><th>Mô hình</th><th>Vai trò</th><th>MSE</th><th>RMSE</th><th>MAE</th><th id="compare"></th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="note">Số càng nhỏ càng tốt. Cột cuối ghi mức giảm sai số so với bản chạy lại. Số âm nghĩa là sai số tăng. MSE nhân 100 triệu, RMSE và MAE nhân 10.000. Mỗi dòng dùng cùng tập phiên đích.</p>
<details><summary>Cách đọc kết quả và giới hạn</summary>
<p>Đích là bình phương lợi suất log của đúng một phiên. Dự báo t + 5 nhắm tới riêng phiên thứ năm. Các chỉ số đo sai số dự báo, không đánh giá lợi nhuận.</p>
<p>Mô hình bốn chuyên gia kết hợp EWMA, Extra Trees, GRU và phương sai hàm ý đã hiệu chỉnh. Bản chính học bằng QLIKE. Bản MSE và các thử nghiệm tách nhánh MoE đều mang tính thăm dò. Mạng đơn MLP dùng 2, 5 hoặc 22 phiên.</p>
<p>Nhóm cài đặt lại <a href="https://www.mdpi.com/2227-7390/13/19/3108">EGARCH–Informer 2025</a> bằng cùng dữ liệu chấm với các mô hình khác. Điểm trong bảng do nhóm tính. Trong 8 kiểm định chính trên Nasdaq và Dow Jones năm 2024, p nhỏ nhất sau hiệu chỉnh Holm là 0,321. Thứ hạng từng bảng chỉ có giá trị mô tả.</p>
<a href="results/all_scores.csv">Tải dữ liệu điểm đầy đủ</a> · <a href="../benchmark/Bang_so_sanh.html">Xem các mô hình của đợt trước</a>
</details></main>
<script>
const data=DATA_HERE, el=id=>document.getElementById(id)
const names={
 EGARCH:['EGARCH','Baseline thống kê','baseline'],mean22:['Trung bình 22 phiên','Baseline đơn giản'],
 EGARCH_Informer:['EGARCH–Informer','Paper chạy lại','paper'],EWMA:['EWMA','Chuyên gia 1'],ExtraTrees:['Extra Trees','Chuyên gia 2'],GRU:['GRU','Chuyên gia 3'],Implied:['Phương sai hàm ý hiệu chỉnh','Chuyên gia 4'],
 Equal:['Chia đều 4 chuyên gia','Đối chứng trực tiếp'],Intercept:['Trọng số theo khối · QLIKE','Bỏ thông tin trạng thái'],Gate3:['3 chuyên gia · QLIKE','Bỏ chuyên gia 4'],
 Gate4:['4 chuyên gia · QLIKE','Đề xuất chính','ours'],Gate4_MSE:['4 chuyên gia · MSE','Đổi hàm mất mát'],
 Gate3_MSE:['3 chuyên gia · MSE','Bỏ chuyên gia 4'],Intercept_MSE:['Trọng số theo khối · MSE','Bỏ thông tin trạng thái'],
 MoE:['MoE 2/5/22 phiên','Đề xuất cũ'],NeuralEqual:['Chia đều khi huấn luyện','MoE bỏ học trọng số'],
 SeparateEqual:['Chia đều sau huấn luyện','3 mạng huấn luyện riêng'],
 MLP2:['MLP 2 phiên','Mạng đơn'],MLP5:['MLP 5 phiên','Mạng đơn'],MLP22:['MLP 22 phiên','Mạng đơn']}
const fmt=(x,n=5)=>x.toFixed(n).replace('.',',')
function render(){
 const k=el('metric').value
 const a=data.filter(x=>['market','h','period'].every(id=>x[id]===el(id).value)).sort((x,y)=>x[k]-y[k])
 const item=id=>a.find(x=>x.model===id), ref=item('EGARCH_Informer')[k], gate=item('Gate4')[k]
 const gain=(v,b)=>100*(1-v/b)
 el('caption').textContent=a[0].n+' phiên từ '+a[0].first+' đến '+a[0].last+' · Xếp theo '+k+' tăng dần'
 el('cards').innerHTML=['EGARCH','EGARCH_Informer','Gate4','Equal'].map(id=>{
 const [name,role,c]=names[id];return '<article class="'+(c||'')+'"><span>'+role+'</span><b>'+fmt(item(id)[k])+'</b><strong>'+name+'</strong></article>'}).join('')
 const g=gain(gate,item('Equal')[k])
 el('summary').textContent=names[a[0].model][0]+' có '+k+' thấp nhất trong 20 cấu hình. Bản bốn chuyên gia học bằng QLIKE có sai số '+(g>0?'thấp':'cao')+' hơn chia đều '+fmt(Math.abs(g),3)+'%.'
 el('compare').textContent='Giảm '+k+' so với paper chạy lại'
 el('rows').innerHTML=a.map((x,i)=>{
 const [name,role,c]=names[x.model],v=gain(x[k],ref)
 return '<tr class="'+(c||'')+'"><td>'+(i+1)+'</td><td>'+name+'</td><td>'+role+'</td>'+['MSE','RMSE','MAE'].map(j=>'<td>'+(j===k?'<b>'+fmt(x[j])+'</b>':fmt(x[j]))+'</td>').join('')+'<td class="'+(v>=0?'pos':'neg')+'">'+(x.model==='EGARCH_Informer'?'—':fmt(v,2)+'%')+'</td></tr>'
 }).join('')
}
for(const id of ['market','h','period','metric'])el(id).onchange=render
render()
</script></html>"""
(here/'So_sanh_MoE.html').write_text(html.replace('STYLE_HERE',style).replace('DATA_HERE',json.dumps(data,separators=(',',':'))),'utf8')
