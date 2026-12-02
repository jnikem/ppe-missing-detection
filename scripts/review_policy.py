"""예측 정보만 사용해 미착용 후보를 나눈다. 정답 라벨은 받지 않는다."""
from dataclasses import dataclass
import math
from ppe_eval import box_iou

@dataclass(frozen=True)
class Policy:
    candidate_conf: float = 0.25
    alert_conf: float = 0.50
    conflict_iou: float = 0.50
    helmet_class: int = 0
    no_helmet_class: int = 6

    def __post_init__(self):
        if not 0 <= self.candidate_conf <= self.alert_conf <= 1:
            raise ValueError('0 <= candidate_conf <= alert_conf <= 1 필요')
        if not 0 < self.conflict_iou <= 1:
            raise ValueError('0 < conflict_iou <= 1 필요')
        if self.helmet_class == self.no_helmet_class:
            raise ValueError('두 클래스는 달라야 함')

def classify_predictions(predictions, policy=None):
    policy = policy or Policy()
    valid = []
    for i, p in enumerate(predictions):
        box = p['box']
        if len(box) != 4 or not all(math.isfinite(v) for v in box):
            raise ValueError('유효한 xyxy 박스 필요')
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('박스 넓이는 양수여야 함')
        if not math.isfinite(p['conf']) or not 0 <= p['conf'] <= 1:
            raise ValueError('신뢰도는 0~1이어야 함')
        valid.append(dict(p, pred_id=i))
    helmets = [p for p in valid if p['cls'] == policy.helmet_class
               and p['conf'] >= policy.candidate_conf]
    rows = []
    for p in valid:
        if p['cls'] != policy.no_helmet_class or p['conf'] < policy.candidate_conf:
            continue
        overlap = max((box_iou(p['box'], h['box']) for h in helmets), default=0.0)
        reasons = []
        if p['conf'] < policy.alert_conf:
            reasons.append('low_confidence')
        if overlap >= policy.conflict_iou:
            reasons.append('helmet_prediction_overlap')
        rows.append(dict(p, decision='review' if reasons else 'alert',
                         reason='+'.join(reasons) if reasons else 'alert_rule_met',
                         helmet_iou=overlap))
    return rows
