"""이미지를 예측하고 오프라인 검토 화면을 만든다. 학습은 실행하지 않는다."""
import argparse
import base64
import io
import json
from pathlib import Path
from review_policy import Policy, classify_predictions

def make_html(records, image_dir, output, policy=None):
    from PIL import Image
    policy=policy or Policy();items=[]
    for r in records:
        image_path=Path(image_dir)/Path(r['img']).name
        with Image.open(image_path) as im:
            im=im.convert('RGB');im.thumbnail((1000,800))
            b=io.BytesIO();im.save(b,format='JPEG',quality=78)
        items.append(dict(image=Path(r['img']).name,width=r['width'],height=r['height'],
            src='data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode(),
            candidates=classify_predictions(r['pred'],policy)))
    data=json.dumps(items,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>안전모 미착용 예측 검토</title><style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#203647}button,select{font:inherit;padding:7px;margin:4px}canvas{max-width:100%;height:auto;border:1px solid #ddd}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}.note{background:#f1f4f6;padding:14px;line-height:1.6}#state{font-weight:bold}small{color:#526474}</style>
<h1>안전모 미착용 예측 검토</h1><p class="note">빨강: 미착용 의심 / 주황: 확인 필요<br>표시는 모델의 예측입니다. 예측 없음은 안전 판정이 아닙니다. 신뢰도는 정답 확률로 보정한 값이 아닙니다.<br>선택 내용은 이 화면 메모리에만 남습니다. 종료 전에 CSV를 저장하세요.</p>
<label>이미지 <select id="images"></select></label><button id="prev">이전</button><button id="next">다음</button><button id="save">검토 기록 CSV 저장</button>
<p id="state"></p><canvas id="canvas"></canvas><table><thead><tr><th>번호</th><th>구분</th><th>신뢰도</th><th>분류 이유</th><th>사용자 검토</th></tr></thead><tbody id="rows"></tbody></table>
<p><small>‘실제 미착용’은 사용자 판단 기록이며, 정답 라벨과 비교한 TP 판정과 다릅니다. 검토 결과로 원본 라벨이나 모델을 자동 변경하지 않습니다.</small></p>
<script>const data=__DATA__;const answers=new Map();const sel=document.getElementById('images');const canvas=document.getElementById('canvas');let generation=0;
data.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=r.image;sel.append(o)});
const labels={alert:'미착용 의심',review:'확인 필요'};const reasons={low_confidence:'낮은 신뢰도',helmet_prediction_overlap:'안전모 예측과 겹침',alert_rule_met:'경고 기준 충족'};
function show(){const token=++generation;const r=data[Number(sel.value)];if(!r)return;const body=document.getElementById('rows');body.replaceChildren();
document.getElementById('state').textContent=r.candidates.length?`미착용 의심 ${r.candidates.filter(p=>p.decision==='alert').length}개 / 확인 필요 ${r.candidates.filter(p=>p.decision==='review').length}개`:'미착용 예측 없음 (안전 판정 아님)';
for(const p of r.candidates){let tr=document.createElement('tr');for(const value of [p.pred_id,labels[p.decision],p.conf.toFixed(3),p.reason.split('+').map(x=>reasons[x]).join(', ')]){let td=document.createElement('td');td.textContent=value;tr.append(td)}let td=document.createElement('td'),s=document.createElement('select');for(const [v,t] of [['','미검토'],['actual_no_helmet','실제 미착용'],['false_alarm','오탐'],['uncertain','판단 어려움']]){let o=document.createElement('option');o.value=v;o.textContent=t;s.append(o)}const key=r.image+'#'+p.pred_id;s.value=answers.get(key)?.decision||'';s.onchange=()=>answers.set(key,{decision:s.value,time:new Date().toISOString()});td.append(s);tr.append(td);body.append(tr)}
const image=new Image();image.onload=()=>{if(token!==generation)return;canvas.width=image.width;canvas.height=image.height;const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0);const sx=image.width/r.width,sy=image.height/r.height;for(const p of r.candidates){ctx.strokeStyle=p.decision==='alert'?'#d32828':'#ce7900';ctx.lineWidth=3;let [x1,y1,x2,y2]=p.box;ctx.strokeRect(x1*sx,y1*sy,(x2-x1)*sx,(y2-y1)*sy);ctx.fillStyle=ctx.strokeStyle;ctx.font='bold 15px sans-serif';ctx.fillText('#'+p.pred_id+' '+labels[p.decision]+' '+p.conf.toFixed(2),Math.max(2,x1*sx),Math.max(17,y1*sy-4));}};image.src=r.src;}
sel.onchange=show;document.getElementById('prev').onclick=()=>{sel.selectedIndex=Math.max(0,sel.selectedIndex-1);show()};document.getElementById('next').onclick=()=>{sel.selectedIndex=Math.min(data.length-1,sel.selectedIndex+1);show()};
function csvCell(v){let s=String(v??'');if(/^[=+@-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
document.getElementById('save').onclick=()=>{const rows=[['image','pred_id','policy_decision','confidence','reason','human_decision','reviewed_at']];for(const r of data)for(const p of r.candidates){const a=answers.get(r.image+'#'+p.pred_id);rows.push([r.image,p.pred_id,p.decision,p.conf,p.reason,a?.decision||'',a?.time||''])}const blob=new Blob(['\\ufeff'+rows.map(r=>r.map(csvCell).join(',')).join('\\r\\n')],{type:'text/csv;charset=utf-8'});const url=URL.createObjectURL(blob);let a=document.createElement('a');a.href=url;a.download='ppe_review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};show();</script></html>'''
    Path(output).write_text(html.replace('__DATA__',data),encoding='utf-8')

def infer(image_paths, weights, policy):
    from ultralytics import YOLO
    model=YOLO(str(weights))
    names=model.names
    if names[policy.helmet_class]!='helmet' or names[policy.no_helmet_class]!='no_helmet':
        raise ValueError('모델 클래스와 설정 불일치. config를 확인하세요.')
    rows=[]
    for r in model.predict(source=[str(p) for p in image_paths],imgsz=640,
                           conf=policy.candidate_conf,rect=False,device='cpu',verbose=False,stream=True):
        rows.append(dict(img=Path(r.path).name,width=r.orig_shape[1],height=r.orig_shape[0],
            pred=[dict(cls=int(b.cls.item()),conf=float(b.conf.item()),box=b.xyxy[0].tolist()) for b in r.boxes]))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--images',required=True)
    s=p.add_mutually_exclusive_group(required=True);s.add_argument('--weights');s.add_argument('--predictions')
    p.add_argument('--config',default='config/review_policy.json');p.add_argument('--out',default='review_output')
    a=p.parse_args();policy=Policy(**json.loads(Path(a.config).read_text()))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);root=Path(a.images)
    if a.predictions: records=json.loads(Path(a.predictions).read_text(encoding='utf-8'))
    else:
        paths=[root] if root.is_file() else sorted(p for p in root.iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png','.webp'])
        if not paths: raise ValueError('입력 이미지 없음')
        records=infer(paths,a.weights,policy)
        (out/'predictions.json').write_text(json.dumps(records,ensure_ascii=False),encoding='utf-8')
    # Do not send GT labels to the review screen.
    safe_records=[{k:r[k] for k in ['img','width','height','pred']} for r in records]
    make_html(safe_records,root.parent if root.is_file() else root,out/'review.html',policy)
    print(str((out/'review.html').resolve()))

if __name__=='__main__': main()
