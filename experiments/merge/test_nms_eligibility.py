from unittest import TestCase

from .nms_eligibility import state, summarize


class DetectorReference(TestCase):
    def test_classification(self):
        self.assertEqual(state(1,1,1,1),"pass")
        self.assertEqual(state(0,0,1,1),"stock")
        self.assertEqual(state(1,0,1,1),"copy_disagreement")
        self.assertEqual(state(1,0,0,1),"parent_only")
        self.assertEqual(state(1,1,1,0),"merged_only")
        self.assertEqual(state(1,0,0,0),"both")

    def test_reused_images(self):
        data=[]
        for model, matches in (("a",[True,True]), ("b",[True,False])):
            for image, visible in enumerate(matches):
                v=dict(pr=3426,model=model,config="low",image_id=image,
                       valid_failure="merged_only",final_failure="pass" if visible else "merged_only",
                       hidden=int(visible),same_set_failure="merged_only",exact_failure="merged_only",
                       inputs_failure="pass",replay_failure="merged_only")
                data.append(v)
        all_=list(summarize(data))[-1]
        self.assertEqual((all_["settings"],all_["images"],all_["observations"]),(2,2,4))
        self.assertEqual((all_["hidden"],all_["hidden_images"],all_["only_hidden_settings"]),(3,2,1))
