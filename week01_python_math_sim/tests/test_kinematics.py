import unittest
import numpy as np
from week01_python_math_sim.kinematics import FK_2d, IK_2d


class TestPlanarKinematics(unittest.TestCase):
    def test_ik_fk_round_trip_reachable_targets(self) -> None:
        l1, l2 = 1.2, 1.0
        targets = [
            (1.4, 0.6),
            (0.5, 1.5),
            (-1.1, 0.9),
            (0.0, 1.8),
            (2.2, 0.0),  # outer reach boundary
        ]

        for elbow_down in (False, True):
            for x, y in targets:
                with self.subTest(elbow_down=elbow_down, target=(x, y)):
                    theta1, theta2 = IK_2d(x, y, l1, l2, elbow_down=elbow_down)
                    _, p2 = FK_2d(theta1, theta2, l1, l2)
                    np.testing.assert_allclose(p2, np.array([x, y]), atol=1e-6)

    def test_ik_unreachable_raises(self) -> None:
        with self.assertRaises(ValueError):
            IK_2d(5.0, 5.0, l1=1.2, l2=1.0)


if __name__ == "__main__":
    unittest.main()