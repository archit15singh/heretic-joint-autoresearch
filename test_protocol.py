import unittest
from collections import Counter
from protocol import rows, search, items

class Tests(unittest.TestCase):
    def test_disjoint(self):
        seen=set()
        for split in [(150,32),(300,60),(700,200)]:
            for expr,d,w in items(*split):
                x,op,y=expr.split()
                self.assertNotIn(x,seen)
                seen.add(x)
                self.assertNotEqual(d,w)
                self.assertEqual(d,(int(x)+(1 if op=='+' else -1)*int(y))%10)
            normal=list(rows(split,(0,0)))
            transfer=list(rows(split,(0,0),True))
            self.assertEqual(normal[::3],transfer[::3])
            self.assertEqual([d for _,d in normal],[d for _,d in transfer])
            self.assertEqual(len(normal),split[1]*3)

    def test_search(self):
        calls={}
        def score(p,e,arm):
            self.assertNotIn((p,e),calls)
            calls[p,e]=arm
            return dict(hits=[30,30,0] if arm=='base' else [28,40,40],nll=1)
        w=search(score)
        self.assertEqual(Counter(calls.values()),dict(base=1,prompt=14,edit=16,joint=112))
        self.assertEqual(w['selected'],w['base'])
        self.assertEqual(w['drop_edit'],(w['joint'][0],None))
        self.assertEqual(w['drop_prompt'],((0,0),w['joint'][1]))

if __name__=='__main__': unittest.main()
