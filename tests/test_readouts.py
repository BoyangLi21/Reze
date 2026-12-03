import json
import unittest
from pathlib import Path
from reze import decode


class ReadoutTest(unittest.TestCase):
    def setUp(self):
        x=json.loads((Path(__file__).resolve().parents[1]/"examples/clip_scores.json").read_text())
        self.args=x["segments"],x["scores"],x["duration"]

    def test_single(self):
        self.assertEqual(decode(*self.args,"single"),[6.,16.])

    def test_highlight_is_raw(self):
        sal=decode(*self.args,"highlight")
        self.assertEqual(len(sal),12)
        self.assertAlmostEqual(sal[0],.02)
        self.assertAlmostEqual(sal[1],(.02+(.02+.03)/2)/2)

    def test_multiple_peaks(self):
        seg=[[3*i,3*i+3] for i in range(16)]
        windows=decode(seg,[0,1,1,1,0,0,0,0,0,0,1,1,1,0,0,0],48,"multiple")
        self.assertEqual(len(windows),2)
        a,b=sorted(windows)
        self.assertLess(a[1],b[0])
        self.assertGreaterEqual(windows[0][2],windows[1][2])

    def test_flat_multi(self):
        self.assertEqual(decode([[0,3],[3,6]],[0,0],6,"multiple"),[[0.,6.,0.]])

    def test_invalid(self):
        with self.assertRaises(ValueError): decode([],[],3,"single")


if __name__=="__main__":
    unittest.main()
