"""Generate the Vietnamese scorecard from the two local runs."""
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
models={'previous':'Giữ mức gần nhất','mean22':'Trung bình 22 phiên','AR1':'AR(1)','GARCH':'GARCH',
 'EGARCH':'EGARCH','HAR':'HAR','GRU':'GRU','LSTM':'LSTM','EGARCH_Informer':'EGARCH–Informer',
 'HAR_X':'HAR mở rộng','half':'EGARCH + HAR cố định 50/50','adaptive':'EGARCH + HAR thích nghi'}
roles={'EGARCH_Informer':'Bài báo chạy lại','adaptive':'Nhóm đề xuất','HAR_X':'Thử từng phần','half':'Thử từng phần'}
def fmt(v,k=5):return f'{v:.{k}f}'.replace('.',',')
def write():
    lines=['# Điểm dự báo biến động trên S&P 500 và VN30','',
    'Đọc theo từng cột. Mỗi cột tô đậm điểm thấp nhất. RMSE và MAE nhân 10.000 để dễ đọc, MSE nhân 100 triệu. Tệp scores.csv lưu cả số gốc. Mỗi phiên được dự báo trước 1 hoặc 5 phiên giao dịch, tính theo lịch của từng thị trường.','',
    'Các số dưới đây do nhóm tính. Xem [thiết kế và điểm công bố](README.md) để phân biệt bản chạy lại và số của tác giả.','']
    for market,title in [('sp500','S&P 500'),('vn30','VN30')]:
        path=OUT/market
        scores=pd.read_csv(path/'scores.csv')
        paired=pd.read_csv(path/'paired.csv')
        lines.extend(['## '+title,''])
        for period in ['2024','2025-26']:
            q=scores[scores.period==period]
            row=q.iloc[0]
            lines.extend([f"### {row.start} đến {row.end} · {row.n} phiên",'',
              '| Vai trò | Mô hình | RMSE +1 | MAE +1 | MSE +1 | RMSE +5 | MAE +5 | MSE +5 |',
              '|---|---|---:|---:|---:|---:|---:|---:|'])
            for name,label in models.items():
                cells=[]
                for h in [1,5]:
                    v=q[q.h==h].set_index('model')
                    for measure,factor in [('rmse',1e4),('mae',1e4),('mse',1e8)]:
                        number=v.at[name,measure]
                        s=fmt(number*factor)
                        cells.append('**'+s+'**' if number==v[measure].min() else s)
                lines.append('| '+' | '.join([roles.get(name,'Đối chứng'),label,*cells])+' |')
            lines.extend(['','**Bản thích nghi so với từng mốc.** Số dương là mức giảm RMSE. Giá trị p kiểm định chênh lệch sai số bình phương, hai phía.','',
              '| Mốc | Giảm RMSE +1 | p | Giảm RMSE +5 | p |','|---|---:|---:|---:|---:|'])
            for ref in ['EGARCH_Informer','EGARCH','half']:
                cells=[]
                for h in [1,5]:
                    test=paired[(paired.period==period)&(paired.h==h)&(paired.model=='adaptive')&
                                (paired.ref==ref)&(paired.metric=='mse')].iloc[0]
                    cells.extend([fmt(100*(1-(1-test.gain_pct/100)**.5),2)+'%',fmt(test.p,4)])
                lines.append('| '+' | '.join([models[ref],*cells])+' |')
            lines.append('')
        lines.append(' · '.join('['+link+'](results/'+market+'/'+file+'.csv)' for file,link in
        [('scores','Bảng điểm'),('paired','Kiểm định'),('h1','Dự báo t+1'),('h5','Dự báo t+5'),('risk','VaR và ES'),('training','Nhật ký huấn luyện')]))
        lines.append('')
    (HERE/'KET_QUA.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__': write()
