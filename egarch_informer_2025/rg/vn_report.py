from pathlib import Path
import json,pandas as pd
root=Path(__file__).resolve().parent
out=root/'vn30'
s=pd.read_csv(out/'scores.csv')
assert len(s)==55*(14+15+15)+45*5
style=(root.parent/'benchmark/template.html').read_text('utf8').split('<style>')[1].split('</style>')[0]
html="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VN30 · So sánh theo thời gian</title><style>STYLE
td:nth-child(3),th:nth-child(3){text-align:right;font-size:14px}td:first-child,th:first-child{text-align:left}
tr.focus{background:#fef2da}.pos{color:#086846}.neg{color:#ab392f}h2{font-size:20px}
svg{display:block;width:100%;min-width:540px;background:white}article b{font-size:21px}</style>
<main><small>VN30 &nbsp; / &nbsp; 2015 – 18.12.2026</small>
<h1>MoE 2/5/22 so với RG-ResMoE qua từng năm</h1>
<p>Chọn hai năm để gộp toàn bộ phiên trong khoảng đó. Chọn cùng một năm ở hai ô để xem riêng năm đó. Sai số càng thấp càng tốt.</p>
<nav><label>Bài toán và lịch học<select id="task"><option value="rv5">5 phiên · học hằng năm</option><option value="rolling">5 phiên · cập nhật 63 phiên</option><option value="h1">Riêng t+1 · học hằng năm</option><option value="h5">Riêng t+5 · học hằng năm</option></select></label>
<label>Từ năm<select id="lo"></select></label><label>Đến năm<select id="hi"></select></label>
<label>Xếp theo<select id="metric"><option>RMSE</option><option>MSE</option><option>MAE</option></select></label></nav>
<p id="caption"></p><section class="cards" id="cards"></section><p id="insight" aria-live="polite"></p>
<div class="box" id="chart"></div>
<h2>So sánh từng năm</h2><div class="box"><table><thead><tr><th>Năm</th><th>Phiên</th><th id="base"></th><th>RG-ResMoE</th><th>MoE 2/5/22</th><th>Giảm so với RG</th><th>Thấp nhất</th></tr></thead><tbody id="years"></tbody></table></div>
<h2 id="heading"></h2><div class="box"><table><thead><tr><th>Hạng</th><th>Mô hình</th><th>RMSE</th><th>MSE</th><th>MAE</th></tr></thead><tbody id="rank"></tbody></table></div>
<p class="note">Mức giảm dương nghĩa là MoE có sai số thấp hơn RG. Hạng tính trên cùng ngày đích. Lịch học hằng năm mở rộng từ 2015, dùng năm sát trước để chọn vòng học. Lịch cập nhật 63 phiên dùng 504 phiên gần nhất. Chọn năm chỉ thay đổi tập chấm. Năm 2026 kết thúc 18/12.</p>
<p class="note">RG-ResMoE được điều chỉnh cho một chỉ số với VIX Mỹ đã công bố trước ngày lập dự báo. Điểm do dự án tính. Không đối chiếu trực tiếp giữa các biến đích. Đường dự báo 5 phiên được xếp năm theo phiên cuối.</p>
<a href="annual.csv">Điểm theo năm</a> · <a href="scores.csv">Mọi khoảng</a> · <a href="splits.csv">Lịch huấn luyện</a> · <a href="paired.csv">Kiểm định MoE và RG</a>
</main><script>
const data=DATA, el=id=>document.getElementById(id),fmt=v=>v.toFixed(6).replace('.',',')
const names={RG:'RG-ResMoE',Base:'MLP nền',MoE:'MoE 2/5/22',Hard:'RG chọn một chuyên gia',NoState:'RG bỏ biến phụ',Adaptive:'Adaptive Lookback',EGARCH_Informer:'EGARCH–Informer điều chỉnh',vol20:'Biến động 20 phiên',vol5:'Biến động 5 phiên',mean22:'Trung bình 22 phiên',HAR:'Hồi quy đa kỳ',ExtraTrees:'Extra Trees'}
const name=m=>names[m]||m
function opts(min,max,sel){let s='';for(let i=min;i<=max;i++)s+='<option '+(i==sel?'selected':'')+'>'+i+'</option>';return s}
function show(){
 const task=el('task').value,k=el('metric').value,first=task==='rolling'?2018:2017
 let l=Math.max(+el('lo').value||2021,first),h=Math.max(+el('hi').value||2026,l)
 el('lo').innerHTML=opts(first,2026,l);el('hi').innerHTML=opts(l,2026,h)
 const a=data.filter(d=>d.task===task),rv=task==='rv5'||task==='rolling',b=rv?'vol20':'EGARCH'
 const pick=(u,v)=>a.filter(d=>d.start===u&&d.end===v).sort((x,y)=>x[k]-y[k]),get=(g,m)=>g.find(d=>d.model===m)[k],gain=g=>100*(1-get(g,'MoE')/get(g,'RG'))
 const g=pick(l,h),range=l===h?l:l+'–'+h
 el('caption').textContent=g[0].n+' phiên từ '+g[0].first+' đến '+g[0].last+' · '+(rv?'Độ lệch chuẩn của 5 lợi suất log kế tiếp, năm hóa dạng thập phân':'Bình phương lợi suất log của một phiên. RMSE và MAE × 10.000, MSE × 100 triệu')
 el('cards').innerHTML=[b,'RG','MoE'].map((m,i)=>'<article class="'+['','paper','ours'][i]+'"><strong>'+name(m)+'</strong><b>'+fmt(get(g,m))+'</b><span>'+k+' · '+range+'</span></article>').join('')
 const rows=[];for(let i=l;i<=h;i++)rows.push(pick(i,i))
 el('insight').textContent='MoE có '+k+' thấp hơn RG trong '+rows.filter(t=>gain(t)>0).length+'/'+rows.length+' năm. Khi gộp tất cả phiên, sai số của MoE '+(gain(g)>0?'thấp':'cao')+' hơn RG '+Math.abs(gain(g)).toFixed(2).replace('.',',')+'%.'
 el('base').textContent=name(b)
 el('years').innerHTML=rows.map(r=>'<tr><td>'+r[0].start+'</td><td>'+r[0].n+'</td>'+[b,'RG','MoE'].map(m=>'<td>'+fmt(get(r,m))+'</td>').join('')+'<td class="'+(gain(r)>0?'pos':'neg')+'">'+gain(r).toFixed(2).replace('.',',')+'%</td><td>'+name(r[0].model)+'</td></tr>').join('')
 const max=Math.max(1,...rows.map(r=>Math.abs(gain(r))))
 el('chart').innerHTML='<svg viewBox="0 0 850 '+(62+rows.length*27)+'" role="img" aria-label="Mức giảm sai số của MoE so với RG theo năm"><text x="18" y="23" font-size="14" fill="#173d51">Mức giảm '+k+' so với RG (%)</text><text x="360" y="23" fill="#ab392f" text-anchor="end">RG tốt hơn</text><text x="480" y="23" fill="#086846">MoE tốt hơn</text>'+rows.map((r,i)=>{let v=gain(r),y=48+i*27,w=290*Math.abs(v)/max;return '<text x="18" y="'+y+'">'+r[0].start+'</text><rect y="'+(y-12)+'" x="'+(v>0?420:420-w)+'" width="'+w+'" height="14" fill="'+(v>0?'#138677':'#c9583e')+'"/><text y="'+y+'" x="'+(v>0?428+w:412-w)+'" text-anchor="'+(v>0?'start':'end')+'">'+v.toFixed(2).replace('.',',')+'%</text>'}).join('')+'</svg>'
 el('heading').textContent='Xếp hạng theo '+k+' · '+range
 el('rank').innerHTML=g.map((r,i)=>'<tr class="'+(r.model==='MoE'?'ours':r.model==='RG'?'paper':r.model===b?'focus':'')+'"><td>'+(i+1)+'</td><td>'+name(r.model)+'</td>'+['RMSE','MSE','MAE'].map(j=>'<td>'+(j===k?'<b>'+fmt(r[j])+'</b>':fmt(r[j]))+'</td>').join('')+'</tr>').join('')
}
for(const id of ['task','lo','hi','metric'])el(id).onchange=show
show()</script></html>"""
(out/'VN30.html').write_text(html.replace('STYLE',style).replace('DATA',s.to_json(orient='records',double_precision=14)),'utf8')
