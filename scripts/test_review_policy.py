import unittest
from review_policy import Policy, classify_predictions

def pred(conf=.8, cls=6, box=None):
    return dict(cls=cls, conf=conf, box=box or [0,0,10,10])

class PolicyTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(classify_predictions([]), [])
    def test_candidate_boundary(self):
        r=classify_predictions([pred(.24999),pred(.25),pred(.49999),pred(.5)])
        self.assertEqual([x['decision'] for x in r],['review','review','alert'])
    def test_conflict_overrides_high_confidence(self):
        r=classify_predictions([pred(),pred(.8,0)])
        self.assertEqual(r[0]['decision'],'review')
    def test_weak_helmet_not_conflict(self):
        self.assertEqual(classify_predictions([pred(),pred(.24,0)])[0]['decision'],'alert')
    def test_other_classes_not_conflict(self):
        self.assertEqual(classify_predictions([pred(),pred(.8,5)])[0]['decision'],'alert')
    def test_both_reasons_retained(self):
        r=classify_predictions([pred(.3),pred(.8,0)])[0]
        self.assertEqual(r['reason'],'low_confidence+helmet_prediction_overlap')
    def test_duplicates_not_deleted(self):
        self.assertEqual(len(classify_predictions([pred(),pred()])),2)
    def test_helmet_only_not_safe(self):
        self.assertEqual(classify_predictions([pred(.9,0)]),[])
    def test_invalid_values(self):
        for p in [pred(float('nan')),pred(box=[0,0,0,10]),pred(box=[0,0,1,float('inf')])]:
            with self.assertRaises(ValueError): classify_predictions([p])
    def test_config_validation(self):
        with self.assertRaises(ValueError): Policy(alert_conf=.2)
    def test_class_ids_can_change(self):
        self.assertEqual(classify_predictions([pred(cls=3)],Policy(no_helmet_class=3))[0]['decision'],'alert')
    def test_no_mutation(self):
        p=pred(); classify_predictions([p]); self.assertNotIn('decision',p)

if __name__=='__main__': unittest.main()
