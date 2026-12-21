"""Reconcile scores on matching dates, keeping earlier short runs separate."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
def read(path):return pd.read_csv(root/path)
rows=[]
def score(m,h,p,d):
    assert d.date.is_unique and d.date.is_monotonic_increasing
    for k in d:
        if k in ('date','origin','actual','state','last_label') or k.startswith('w_'):continue
        e=d[k]-d.actual
        assert np.isfinite(e).all()
        rows.append(dict(market=m,h=h,period=p,model=k,n=len(e),first=d.date.iloc[0],last=d.date.iloc[-1],
                        MSE=(e**2).mean(),RMSE=np.sqrt((e**2).mean()),MAE=e.abs().mean()))
def match(d,a):
    for k in ['date','origin']:assert d[k].tolist()==a[k].tolist()
    np.testing.assert_allclose(d.actual,a.actual)
ref=read('adaptive/results/diagnosis/refit_days.csv')
for m in ('sp500','vn30','nasdaq','dow'):
    for h in [1,5]:
        main=m in ['sp500','vn30']
        path=f'benchmark/results/{m}/h{h}_daily.csv' if main else f'experts/results/{m}/h{h}_base.csv'
        d=read(path).query("date >= '2024-01-01'").reset_index(drop=True)
        a=ref[(ref.market==m)&(ref.h==h)].reset_index(drop=True)
        match(d,a)
        for k in ['EGARCH','EGARCH_Informer','MoE']:np.testing.assert_allclose(a[k],d[k])
        d['Annual']=a.New
        for label,part in [('2024',d[d.date<'2025']),('2025-26',d[d.date>='2025'])]:
            score(m,h,label,part)
        if main:
            old=read(f'results/{m}/h{h}.csv')
            match(d[d.date<'2025'],old[old.date<'2025'])
            score(m,h,'2024',old[old.date<'2025'][['date','actual','AR1','HAR_X','half','adaptive','EGARCH_Informer','GRU','LSTM']].rename(columns={'adaptive':'EG_HAR','EGARCH_Informer':'PaperOld','GRU':'GRUOld','LSTM':'LSTMOld'}))
key=['market','period','h','model']
s=pd.concat([pd.DataFrame(rows),read('experts/results/all_scores.csv'),read('adaptive/results/scores.csv')],ignore_index=True)
cols=['n','first','last','MSE','RMSE','MAE']
g=s.groupby(key)
assert g[['n','first','last']].nunique().max().max()==1
for k in ['MSE','RMSE','MAE']:np.testing.assert_allclose(g[k].min(),g[k].max())
s=g[cols].first().reset_index().sort_values(['market','period','h','RMSE'])
for k in ['MSE','RMSE','MAE']:s[k+'_decimal']=s[k]/(1e8 if k=='MSE' else 1e4)
s.to_csv(root/'Tong_hop.csv',index=False)
print(len(s),s.model.nunique())
print(s.groupby(key[:3]).first()[['model','RMSE']].round(5))
p=s[~s.market.eq('sp500_history')].pivot(index=key[:3],columns='model',values='RMSE')
for name in ['EGARCH_Informer','MoE','Gate4','Adaptive','Annual','MLP2','MLP5','MLP22']:
    print(name,(p[name]<p.EGARCH_Informer).sum(),(p[name]<p.EGARCH).sum(),(p[name]<=.98*p.EGARCH).sum())
print(p.loc[['sp500','vn30'],['EGARCH','EGARCH_Informer','MoE','Gate4','Adaptive','Annual']].round(5).to_string())

import json
style=(root/'benchmark/template.html').read_text('utf8').split('<style>')[1].split('</style>')[0]
labels={'RF':'Random Forest','HistGB':'Histogram Gradient Boosting','Annual':'Adaptive · cập nhật hằng năm',
'EGARCH_Informer':'EGARCH–Informer chạy lại','PaperOld':'EGARCH–Informer · đợt đầu','GRUOld':'GRU · đợt đầu',
'LSTMOld':'LSTM · đợt đầu','EG_HAR':'EGARCH + HAR thích nghi','half':'EGARCH + HAR chia đều',
'Adaptive':'Adaptive Lookback','Static':'Mặt nạ cố định','Gate4':'MoE 4 chuyên gia','MoE':'MoE 2/5/22',
'mean22':'Trung bình 22 phiên','previous':'Giữ mức gần nhất','Equal':'Chia đều 4 chuyên gia',
'State4':'Tổ hợp theo trạng thái','Recent4':'Tổ hợp theo sai số gần đây','Equal4':'Chia đều 4 mô hình chọn năm 2023',
'Patch':'Transformer theo đoạn','Inverted':'Transformer theo biến','GRU_EG':'GRU có EGARCH','LSTM_EG':'LSTM có EGARCH'}
page="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tổng hợp nghiên cứu dự báo biến động</title><style>STYLE
tr.base{background:#fff0d2}td:nth-child(3){font-size:14px}h2{font-size:20px;margin-top:28px}</style>
<main><small>VN-RISKFM · TỔNG HỢP NGHIÊN CỨU</small>
<h1>Dự báo biến động trên bốn thị trường</h1>
<p><b>Chưa có đủ bằng chứng để chọn kiến trúc mới.</b> Adaptive Lookback cập nhật hằng năm có RMSE thấp hơn bản EGARCH–Informer chạy lại ở 13/16 trường hợp, thấp hơn EGARCH ở 8/16 và giảm được ít nhất 2% so với EGARCH ở 1/16.</p>
<h2>Kết quả của các đề xuất</h2>
<p>Đếm số lần RMSE thấp hơn đối chứng trên 4 thị trường × 2 kỳ × 2 giai đoạn. Các trường hợp có liên hệ với nhau. Bảng này không bao gồm phần hồi cứu 2006–2008.</p>
<div class="box"><table><thead><tr><th>Đề xuất</th><th>Thấp hơn paper chạy lại</th><th>Thấp hơn EGARCH</th><th>Giảm ≥ 2% so với EGARCH</th></tr></thead>
<tbody><tr><td>MoE 2/5/22</td><td>11/16</td><td>6/16</td><td>1/16</td></tr>
<tr><td>MoE 4 chuyên gia</td><td>13/16</td><td>4/16</td><td>0/16</td></tr>
<tr><td>Adaptive Lookback</td><td>9/16</td><td>5/16</td><td>1/16</td></tr>
<tr class="ours"><td>Adaptive cập nhật hằng năm</td><td>13/16</td><td>8/16</td><td>1/16</td></tr></tbody></table></div>
<h2>Tra cứu từng kết quả</h2>
<nav><label>Thị trường và giai đoạn<select id="group"></select></label>
<label>Phiên dự báo<select id="h"><option value="1">t+1</option><option value="5">t+5</option></select></label>
<label>Xếp theo<select id="metric"><option>RMSE</option><option>MSE</option><option>MAE</option></select></label></nav>
<p id="caption"></p><div class="box"><table><thead><tr><th>Hạng</th><th>Mô hình</th><th>Vai trò</th><th>RMSE</th><th>MSE</th><th>MAE</th><th>Giảm so với EGARCH</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="note">Càng thấp càng tốt. Cột cuối dùng chỉ số đã chọn, số âm là kém hơn EGARCH. Mục tiêu là bình phương lợi suất log của riêng phiên đích. RMSE và MAE nhân 10.000, MSE nhân 100 triệu. Bảng CSV có cả điểm chưa nhân.</p>
<h2>Đọc kết quả thế nào?</h2>
<p>Đợt đầu phối hợp EGARCH và HAR chưa vượt được chia đều trên VN30 năm 2024. Sau đó, nhóm thử 20 cấu hình và 3 tổ hợp, rồi kiểm tra MoE và Adaptive Lookback. Bảng gộp có 46 nhãn cấu hình, bao gồm các lần chạy theo lịch học khác nhau. Mỗi nhóm chỉ hiển thị mô hình có đủ ngày tương ứng. Đợt đầu kết thúc sớm hơn nên chỉ đưa năm 2024 vào bảng gộp.</p>
<p>Điểm EGARCH–Informer do nhóm tính. Đợt đầu dùng 2022–2023 để chọn vòng học. Đợt mở rộng chọn bằng 2022, dành 2023 để chọn mô hình cho tổ hợp. Bản cập nhật hằng năm thay đổi cả lịch học và mẫu chọn vòng. Không thể quy toàn bộ chênh lệch cho kiến trúc hay kết luận vượt số công bố của <a href="https://www.mdpi.com/2227-7390/13/19/3108">bài báo năm 2025</a>.</p>
<p>Khi cố định trọng số của chính mạng đã học, cơ chế thích nghi chỉ giúp giảm RMSE ở 6/8 trường hợp t+1 và 0/8 ở t+5 gần đây. Trên S&amp;P 500 giai đoạn 2006–2008, Adaptive gốc giảm RMSE 1,63% ở t+1 và tăng 0,015% ở t+5 so với EGARCH. Cả tám kiểm định chính đều có p sau hiệu chỉnh Holm trên 0,05. Thứ hạng trên các tập đã xem chỉ mang tính mô tả.</p>
<a href="Tong_hop.csv">590 dòng kết quả</a> · <a href="adaptive/CHAN_DOAN.md">Phân tích nguyên nhân</a> · <a href="KET_QUA.md">Đợt đầu</a> · <a href="experts/So_sanh_MoE.html">MoE</a>
</main><script>
const data=DATASET,labels=LABELS,el=id=>document.getElementById(id),fmt=v=>v.toFixed(5).replace('.',',')
const ms={sp500:'S&P 500',vn30:'VN30',nasdaq:'Nasdaq Composite',dow:'Dow Jones',sp500_history:'S&P 500 · Hồi cứu'}
for(const m of Object.keys(ms))for(const p of m==='sp500_history'?['2006-08']:['2024','2025-26'])el('group').add(new Option(ms[m]+' · '+p,m+'/'+p))
function show(){
 const k=el('metric').value,a=data.filter(d=>d.market+'/'+d.period===el('group').value&&d.h==el('h').value).sort((x,y)=>x[k]-y[k])
 const b=a.find(x=>x.model==='EGARCH')[k]
 el('caption').textContent=a.length+' cấu hình · '+a[0].n+' phiên từ '+a[0].first+' đến '+a[0].last
 el('rows').innerHTML=a.map((r,i)=>{
 const m=r.model,c=m==='EGARCH'?'base':m==='EGARCH_Informer'?'paper':['MoE','Gate4','Adaptive','Annual','EG_HAR','State4'].includes(m)?'ours':''
 const role={base:'Baseline',paper:'Paper chạy lại',ours:'Đề xuất'}[c]||'So sánh'
 return '<tr class="'+c+'"><td>'+(i+1)+'</td><td>'+(labels[m]||m)+'</td><td>'+role+'</td>'+['RMSE','MSE','MAE'].map(j=>'<td>'+(j===k?'<b>'+fmt(r[j])+'</b>':fmt(r[j]))+'</td>').join('')+'<td>'+(m==='EGARCH'?'—':(100*(1-r[k]/b)).toFixed(3).replace('.',',')+'%')+'</td></tr>'
 }).join('')
}
for(const id of ['group','metric','h'])el(id).onchange=show
show()</script></html>"""
(root/'Tong_hop.html').write_text(page.replace('STYLE',style).replace('LABELS',json.dumps(labels)).replace('DATASET',s[key+cols].to_json(orient='records',double_precision=14)),'utf8')
