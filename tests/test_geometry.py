import unittest
import numpy as np
from spatialsense.geometry.transforms import rigid_transform, inverse_transform, transform_points
from spatialsense.geometry.projection import project_camera_points

class GeometryTests(unittest.TestCase):
    def test_translation(self):
        T = rigid_transform(np.eye(3), [1, 2, 3])
        np.testing.assert_allclose(transform_points([[1, 1, 1]], T), [[2, 3, 4]])

    def test_rotation_and_inverse(self):
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        T = rigid_transform(R, [1, 2, 3])
        p = np.array([[2, 1, 4], [0, 0, 0]])
        q = transform_points(p, T)
        np.testing.assert_allclose(q, [[0, 4, 7], [1, 2, 3]])
        np.testing.assert_allclose(transform_points(q, inverse_transform(T)), p, atol=1e-10)
        np.testing.assert_allclose(inverse_transform(T) @ T, np.eye(4), atol=1e-10)

    def test_reject_reflection(self):
        with self.assertRaises(ValueError):
            rigid_transform(np.diag([1, 1, -1]), [0, 0, 0])

    def test_projection_known_pixel(self):
        K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]])
        uv, z, valid = project_camera_points([[1, 0.5, 10]], K, (640, 480))
        np.testing.assert_allclose(uv, [[400, 280]])
        np.testing.assert_allclose(z, [10])
        self.assertTrue(valid[0])

    def test_projection_filter(self):
        K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]])
        uv, _, valid = project_camera_points([[0,0,1], [0,0,-1], [0,0,0], [10,0,1], [np.nan,0,1]], K, (640,480))
        np.testing.assert_array_equal(valid, [True, False, False, False, False])
        self.assertTrue(np.isnan(uv[1:]).all())

    def test_empty_points(self):
        uv, z, valid = project_camera_points(np.empty((0, 3)), np.eye(3))
        self.assertEqual(uv.shape, (0, 2))
        self.assertEqual(z.shape, (0,))
        self.assertEqual(valid.shape, (0,))

if __name__ == "__main__":
    unittest.main()
