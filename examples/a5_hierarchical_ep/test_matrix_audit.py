import unittest
from audit_matrix import audit


class MatrixAuditTest(unittest.TestCase):
    def test_arbitrary_count_and_selection(self):
        result = audit([[0,0,0,0], [0,5,0,0], [0,10,10,0]])
        self.assertEqual(result['matrix_count'], 3)
        self.assertEqual(result['total_records'], 25)
        self.assertEqual(result['selected_indices'], [1,2])
        self.assertEqual(result['candidates']['max_source_share'], 1)

    def test_empty_and_self_only(self):
        result = audit([[1,0,0,0], [0,0,0,0]])
        self.assertEqual(result['empty_matrices'], 1)
        self.assertEqual(result['selected_indices'], [])


if __name__=='__main__': unittest.main()
