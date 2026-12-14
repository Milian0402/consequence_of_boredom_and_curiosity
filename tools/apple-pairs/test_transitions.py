"""Reference coverage and reproducibility of the transition tests."""
import ctypes
import math
import unittest

import numpy as np

from transitions import check_target, evaluate, independent, linked, tails


def multiply(m, n, k, a, lda, b, ldb, c, ldc):
    def matrix(address, rows, columns):
        data = (ctypes.c_float * (rows * columns)).from_address(address)
        return np.ctypeslib.as_array(data).reshape(rows, columns)

    left = matrix(a, m, lda)[:, :k]
    right = matrix(b, k, ldb)[:, :n]
    output = matrix(c, m, ldc)
    output[:, :n] = np.einsum("ik,kj->ij", left, right, dtype=np.float64)


class TransitionTest(unittest.TestCase):
    def test_repeated_background(self):
        def perturb(*args):
            multiply(*args)
            # Entry (0, 1) is outside the planted dot in both examples.
            ctypes.c_float.from_address(args[-2] + ctypes.sizeof(ctypes.c_float)).value += .25

        for case in (next(tails()), next(linked())):
            self.assertNotEqual(case[5:7], (0, 1))
            correct, wrong = evaluate({"reference": multiply, "off": perturb}, *case)
            self.assertEqual(correct[-1], 1)
            self.assertEqual(correct[8], wrong[8])
            self.assertGreater(wrong[-2], .24)
            self.assertEqual(wrong[-1], 0)

    def test_random_background(self):
        case = next(independent(count=1))
        self.assertEqual(case[0], "mult_0_1_4_0.63_0.53125_15_0.5")
        self.assertEqual(case[3:], (78, 58))
        self.assertEqual(case[1].shape, (192, 1152))
        self.assertEqual(case[2].shape, (1152, 142))
        self.assertTrue(all(v.dtype == np.float32 and v.flags.c_contiguous for v in case[1:3]))
        self.assertTrue(all(np.max(np.abs(v)) <= 1 for v in case[1:3]))
        ref, = check_target({"reference": multiply}, *case)
        self.assertAlmostEqual(ref[7], 75.2386011623131)
        self.assertEqual(ref[-1], 1)

    def test_independent_coverage(self):
        def missing(*args):
            # Leave one non-target output unwritten after a correct call.
            ctypes.c_float.from_address(args[-2] + ctypes.sizeof(ctypes.c_float)).value = 11.

        def wrong(*args):
            multiply(*args)
            ctypes.c_float.from_address(args[-2] + ctypes.sizeof(ctypes.c_float)).value = 10.99

        a = np.array([[1., 2.]], dtype=np.float32)
        b = np.array([[0., 3.], [1., 4.]], dtype=np.float32)
        methods = {"reference": multiply, "missing": missing, "wrong": wrong}
        ok, incomplete, off = check_target(methods, "probe", a, b, 0, 1)
        self.assertEqual(ok[-1], 1)
        self.assertEqual(incomplete[8], 11.)
        self.assertTrue(math.isinf(incomplete[-2]))
        self.assertEqual(incomplete[-1], 0)
        self.assertEqual(off[-1], 0)


if __name__ == "__main__":
    unittest.main()
