"""Render a self-contained, offline report from the locked ranking and scores."""
import csv,json
from pathlib import Path
DIR=Path(__file__).resolve().parent
ROOT=DIR/'results'
def render():
    groups={}
    for market in ['sp500','vn30']:
        rows=[]
        for filename in ['validation','scores']:
            with (ROOT/market/(filename+'.csv')).open(encoding='utf-8') as inp:
                rows.extend(list(csv.DictReader(inp)))
        groups[market]=rows
    obj=json.dumps({'rows':groups,'chosen':json.loads((ROOT/'shortlist.json').read_text())})
    dest=DIR/'Bang_so_sanh.html'
    dest.write_text((DIR/'template.html').read_text(encoding='utf-8').replace('/*DATA*/',obj),encoding='utf-8')
    print(dest)
if __name__=='__main__':render()
