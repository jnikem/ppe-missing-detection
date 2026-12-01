import unittest
from evaluate_policy import evaluate
from review_policy import Policy

class EvaluationTests(unittest.TestCase):
    def test_queues_preserve_original_matching(self):
        gt=[dict(cls=6,box=[0,0,10,10])]
        pred=[dict(cls=6,conf=.9,box=[0,0,10,10]),dict(cls=6,conf=.3,box=[0,0,10,10])]
        rows,detail=evaluate([dict(img='a.jpg',gt=gt,pred=pred)],Policy())
        self.assertEqual(rows[2]['alert_tp'],1)
        self.assertEqual(rows[2]['review_fp'],1)
        self.assertEqual(rows[2]['combined_tp'],rows[0]['combined_tp'])
    def test_no_predictions_are_missed(self):
        rows,_=evaluate([dict(img='a',gt=[dict(cls=6,box=[0,0,1,1])],pred=[])],Policy())
        self.assertEqual(rows[2]['missed_by_both'],1)
        self.assertIsNone(rows[2]['alert_precision'])
    def test_review_is_not_automatic_alert(self):
        rows,_=evaluate([dict(img='a',gt=[dict(cls=6,box=[0,0,1,1])],
            pred=[dict(cls=6,conf=.3,box=[0,0,1,1])])],Policy())
        self.assertEqual(rows[2]['alert_recall'],0)
        self.assertEqual(rows[2]['review_tp'],1)
    def test_conflict_only_changes_queue(self):
        rows,_=evaluate([dict(img='a',gt=[],pred=[dict(cls=6,conf=.9,box=[0,0,1,1]),
                        dict(cls=0,conf=.9,box=[0,0,1,1])])],Policy())
        self.assertEqual(rows[1]['alert_fp'],1)
        self.assertEqual(rows[2]['review_fp'],1)
        self.assertEqual(rows[0]['combined_fp'],rows[2]['combined_fp'])

if __name__=='__main__': unittest.main()
