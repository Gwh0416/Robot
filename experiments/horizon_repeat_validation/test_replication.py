import unittest
from .run import select_rows,check_pair
from .report import analyze


class ReplicationTest(unittest.TestCase):
    def test_selection_and_frozen_choice(self):
        def row(i,s):
            return dict(start_id=str(i),split="train",recording=i,task="test",
                by_horizon={str(h):dict(successes=v,predictions=10) for h,v in zip((9,12,15),s)})
        source=[row(0,[3,2,1]),row(1,[3,3,3]),row(2,[3,3,3])]
        plan=select_rows(source,1,0)
        self.assertEqual(len(plan),2)
        self.assertEqual(plan[0]["old_choice"],9)
        self.assertEqual(plan[1]["old_choice"],12)
        self.assertEqual(select_rows(list(reversed(source)),1,0)[1],plan[1])
        values={}
        for r in plan:
            for repeat in range(3,9):
                for h in (9,12,15):
                    values[r["start_id"],repeat,h]=dict(success=h!=9,predictions=10)
        report=analyze(dict(plan=plan,repeat_indices=list(range(3,9)),smoke=False,identity="test"),values)
        selected=report["groups"]["train/different"]
        self.assertEqual(selected["old_choice"]["successes"],0)
        self.assertEqual(selected["fixed"]["12"]["successes"],6)
        self.assertEqual(selected["now_negative"],1)
        self.assertEqual(selected["success_rate_delta"],-1)

    def test_pairing_rejects_seed_or_plan_mismatch(self):
        row=dict(start_id="s")
        value=dict(initial_obs_sha256="obs",feature_sha256="feature",first_plan_sha256="plan",
            prefix_steps=9,prefix_sha256="prefix")
        values={("s",3,h):dict(value) for h in (9,12,15)}
        check_pair(values,row,3)
        values["s",3,15]["first_plan_sha256"]="changed"
        with self.assertRaises(ValueError):check_pair(values,row,3)


if __name__=="__main__":unittest.main()
