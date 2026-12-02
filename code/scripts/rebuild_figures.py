"""Generate report vector figures from saved evidence, without model inference."""
from pathlib import Path
import json, shutil
from reportlab.graphics.shapes import Drawing,String
from reportlab.graphics.charts.barcharts import HorizontalBarChart,VerticalBarChart
from reportlab.graphics import renderPDF
from reportlab.lib import colors

ROOT=Path(__file__).resolve().parents[2]
records=json.loads((ROOT/'evidence'/'final_results.json').read_text(encoding='utf-8'))
OUT=ROOT/'report'/'figures';OUT.mkdir(parents=True,exist_ok=True)
def save(d,name):
    p=OUT/(name+'.pdf');renderPDF.drawToFile(d,str(p))
    shutil.copy2(p,ROOT/'evidence'/'figures'/p.name)
d=Drawing(455,170);c=HorizontalBarChart();c.x=88;c.y=35;c.width=325;c.height=115
c.data=[[r['w1_reduction_pct'] for r in records]]
c.categoryAxis.categoryNames=[r['dataset'] for r in records]
c.categoryAxis.labels.fontName='Helvetica';c.categoryAxis.labels.fontSize=9
c.valueAxis.valueMin=0;c.valueAxis.valueMax=25;c.valueAxis.valueStep=5;c.valueAxis.labels.fontSize=8
c.bars[0].fillColor=colors.HexColor('#a94174');c.bars.strokeColor=None
d.add(c);d.add(String(130,8,'Relative decrease in recorded W1 (%)',fontName='Helvetica',fontSize=9))
save(d,'w1_comparison')
d=Drawing(455,180)
for i,r in enumerate(records[:2]):
    c=VerticalBarChart();c.x=35+i*228;c.y=35;c.width=175;c.height=112
    c.data=[[v/sum(r['true_class_counts']) for v in r['true_class_counts']],[v/sum(r['pred_class_counts']) for v in r['pred_class_counts']]]
    c.categoryAxis.categoryNames=[str(j) if j%2==0 else '' for j in range(len(r['pred_class_counts']))]
    c.categoryAxis.labels.fontSize=6;c.valueAxis.valueMin=0;c.valueAxis.valueMax=1;c.valueAxis.valueStep=.25;c.valueAxis.labels.fontSize=7
    c.bars[0].fillColor=colors.HexColor('#8a9eae');c.bars[1].fillColor=colors.HexColor('#b24a7a');c.bars.strokeColor=None;c.barSpacing=0;c.groupSpacing=1
    d.add(c);d.add(String(65+i*228,160,r['dataset'],fontName='Helvetica-Bold',fontSize=10));d.add(String(105+i*228,14,'Type ID',fontName='Helvetica',fontSize=8))
d.add(String(43,1,'Gray: matched targets    Rose: predicted types    Vertical scale: fraction of matched events',fontName='Helvetica',fontSize=7))
save(d,'type_concentration')
print('Rebuilt vector figures:',OUT)
