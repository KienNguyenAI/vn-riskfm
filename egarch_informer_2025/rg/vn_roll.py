from sp500 import inputs,fit,RES,ROOT
if __name__=='__main__':
    f,x=inputs(RES/'vn30')
    assert (f.vix_date<f.index).all()
    out=ROOT/'vn30'/'rolling'
    out.mkdir(parents=True,exist_ok=True)
    fit('rv5',f,x,2018,out)
