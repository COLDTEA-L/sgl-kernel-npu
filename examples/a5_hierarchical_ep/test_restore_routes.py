import json
from pathlib import Path
import tempfile
import unittest
from restore_route_matrices import restore

HEADER=dict(schema='ep64-token-routes/v1',source_ep=8,expert_count=384,top_k=6,expert_ids='logical')


class RestoreTest(unittest.TestCase):
    def fixture(self, root, change=None):
        rows=[dict(step='ep8tokraw-call-000042',layer=0,source_rank=r,
                   topk_ids=[[0,1,6,48,49,383]]*9 if r==1 else []) for r in range(8)]
        if change: change(rows)
        path=Path(root)/'routes.jsonl'
        path.write_text('\n'.join(json.dumps(x) for x in [HEADER,*rows])+'\n')
        return path

    def test_counts_round_robin_and_zeros(self):
        with tempfile.TemporaryDirectory() as d:
            matrices,meta=restore(self.fixture(d),(8,32,64))
        self.assertEqual(meta['groups'][0]['source_tokens'],[0,9,0,0,0,0,0,0])
        self.assertEqual(matrices[8][0][8:16],[27,18,0,0,0,0,0,9])
        self.assertEqual(sum(matrices[64][0][8*64:9*64]),12)
        self.assertEqual(sum(matrices[64][0][9*64:10*64]),6)
        self.assertEqual(sum(matrices[64][0]),54)

    def test_errors(self):
        for change in (lambda rows:rows.pop(), lambda rows:rows.append(rows[0]),
                       lambda rows:rows[1].update(topk_ids=[[0,0,1,2,3,4]])):
            with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
                restore(self.fixture(d,change))

    def test_call_filter(self):
        with tempfile.TemporaryDirectory() as d:
            path=self.fixture(d)
            original=path.read_text().splitlines()
            extra=[json.loads(x) for x in original[1:]]
            for row in extra: row['step']='ep8tokraw-call-000043'
            path.write_text('\n'.join(original+[json.dumps(x) for x in extra])+'\n')
            matrices,meta=restore(path,dropped_calls=[42])
        self.assertEqual(len(matrices[8]),1)
        self.assertEqual(meta['groups'][0]['call'],43)
        self.assertEqual(len(meta['excluded_records']),8)

    def test_custom_placement(self):
        with tempfile.TemporaryDirectory() as d:
            matrices,_=restore(self.fixture(d),(8,64),[63-e//6 for e in range(384)])
        self.assertEqual(matrices[8][0][8:16],[9,0,0,0,0,0,18,27])


if __name__=='__main__': unittest.main()
