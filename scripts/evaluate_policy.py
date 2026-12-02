"""저장한 예측으로 내부 비교한다. 후보 매칭을 유지해 경고/검토로 나눈다."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from ppe_eval import evaluate_image
from review_policy import Policy, classify_predictions

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evaluate(records, policy):
    c=Counter(); details=[]
    for image in records:
        selected=classify_predictions(image['pred'],policy)
        decisions={p['pred_id']:p for p in selected}
        _, scored=evaluate_image(image['gt'],image['pred'],policy.candidate_conf,.5)
        c['images']+=1
        c['gt']+=sum(g['cls']==policy.no_helmet_class for g in image['gt'])
        for p in scored:
            if p['cls']!=policy.no_helmet_class: continue
            d=decisions[p['pred_id']]
            c[d['decision']+'_'+p['status'].lower()]+=1
            details.append(dict(image=image['img'],pred_id=p['pred_id'],confidence=p['conf'],
                                decision=d['decision'],reason=d['reason'],helmet_iou=d['helmet_iou'],
                                baseline_status=p['status'],matched_gt_id=p['gt_id']))
    tp=c['alert_tp']+c['review_tp']; fp=c['alert_fp']+c['review_fp']; gt=c['gt']
    rows=[]
    for method,atp,afp,rtp,rfp in [('baseline',tp,fp,0,0),
            ('confidence_only',sum(p['baseline_status']=='TP' and p['confidence']>=policy.alert_conf for p in details),
             sum(p['baseline_status']=='FP' and p['confidence']>=policy.alert_conf for p in details),
             sum(p['baseline_status']=='TP' and p['confidence']<policy.alert_conf for p in details),
             sum(p['baseline_status']=='FP' and p['confidence']<policy.alert_conf for p in details)),
            ('confidence_and_overlap',c['alert_tp'],c['alert_fp'],c['review_tp'],c['review_fp'])]:
        rows.append(dict(method=method,images=c['images'],gt=gt,alert_tp=atp,alert_fp=afp,
            alert_precision=atp/(atp+afp) if atp+afp else None,alert_recall=atp/gt if gt else None,
            review_tp=rtp,review_fp=rfp,review_candidates=rtp+rfp,
            combined_tp=atp+rtp,combined_fp=afp+rfp,combined_recall=(atp+rtp)/gt if gt else None,
            missed_by_both=gt-atp-rtp))
    return rows,details

def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True)
    p.add_argument('--config',default='config/review_policy.json')
    p.add_argument('--out',default='results/review_policy_2026-12-01');a=p.parse_args()
    src=Path(a.predictions); records=json.loads(src.read_text(encoding='utf-8'))
    policy=Policy(**json.loads(Path(a.config).read_text(encoding='utf-8')))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    # Split before inspecting new policy results. Both subsets were used in earlier model analysis.
    ranked=sorted(records,key=lambda r:hashlib.sha256(r['img'].encode()).hexdigest())
    cut=max(1,len(ranked)//5)
    split={'development':ranked[:cut],'comparison':ranked[cut:]}
    manifest=[dict(image=r['img'],subset=name) for name,rows in split.items() for r in rows]
    write_csv(out/'split_manifest.csv',manifest)
    for name,rows in [('all',records),*split.items()]:
        summary,details=evaluate(rows,policy)
        write_csv(out/f'{name}_metrics.csv',summary)
        if details: write_csv(out/f'{name}_candidates.csv',details)
    meta=dict(policy=asdict(policy),prediction_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        matching='baseline candidate confidence order; same-class IoU >= 0.5; assignment retained across queues',
        split='SHA256 filename order, first 20% development, remainder comparison',
        limitations=['previous validation set used for best.pt selection and prior error analysis',
                    'internal comparison, not independent test performance',
                    'no human-review accuracy or workload-time measurement',
                    'review candidates are not automatic true positives',
                    'confidence is a model score, not calibrated correctness probability'])
    (out/'settings.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(evaluate(records,policy)[0],indent=2))

if __name__=='__main__': main()
