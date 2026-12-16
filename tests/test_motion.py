"""Offline checks for calibration, geometry, planning and the trace metric."""

import json
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from motion import planner, vision_core as vc
from motion.demo import simulate
from motion.kinematics import Chain, rot_log
from motion.observations import fuse
from motion.trace import phase_peaks


def frame(**changes):
    data = dict(board_id="A", valid=True, center=[0, 0, 0.6],
                normal=[0, 0, -1], board_x=[1, 0, 0])
    return {**data, **changes}


class GeometryTests(unittest.TestCase):
    def test_recover_rotation_with_inverse_target_motion(self):
        R = vc.exp_rot([0.25, -0.3, 0.1])
        moves = np.diag([0.07, 0.04, 0.05])
        estimated, errors = vc.solve_rotation(moves, -moves @ R.T)
        assert_allclose(estimated, R, atol=1e-12)
        assert_allclose(errors, 0, atol=1e-10)

    def test_collinear_translations_do_not_determine_rotation(self):
        moves = np.array([[0, 0, 1], [0, 0, 2]])
        with self.assertRaises(ValueError):
            vc.solve_rotation(moves, -moves)

    def test_one_pose_cannot_identify_camera_offset(self):
        samples = [(np.eye(3), np.zeros(3), np.ones(3))] * 10
        with self.assertRaises(ValueError):
            vc.refine_handeye(np.eye(3), samples)
        with self.assertRaises(ValueError):
            vc.solve_translation(np.eye(3), samples)

    def test_translation_affects_position_only(self):
        R = vc.exp_rot([0, 0, np.pi / 2])
        box = vc.box_in_base(R, np.array([1, 2, 3]), np.eye(3), [0.1, 0, 0], frame())
        assert_allclose(box["center"], [1, 2.1, 3.6])
        assert_allclose(box["board_x"], [0, 1, 0], atol=1e-12)
        assert_allclose(box["normal"], [0, 0, -1])

    def test_opposite_axes_still_define_a_proper_rotation(self):
        R, tilt, roll = vc.aligned_rotation(np.eye(3), np.eye(3), [0, 0, 1], [-1, 0, 0])
        assert_allclose(R[:, 2], [0, 0, -1], atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(R), 1)
        self.assertAlmostEqual(tilt, 180)
        self.assertAlmostEqual(roll, 0)

    def test_tip_offset_is_removed_before_placing_wrist(self):
        eye, zero = np.eye(3), np.zeros(3)
        tip = [0.02, 0, 0.12]
        goal = vc.approach_pose(eye, zero, eye, zero, frame(), tip, 0.14)
        assert_allclose(goal["p"], [-0.02, 0, 0.34])
        assert_allclose(goal["tcp_target"], [0, 0, 0.46])
        with self.assertRaises(ValueError):
            vc.approach_pose(eye, zero, eye, zero, frame(), tip, 0)


class MeasurementTests(unittest.TestCase):
    def test_select_only_requested_board_and_align_axis_signs(self):
        frames = [frame(), frame(board_x=[-1, 0, 0])] * 6
        frames += [frame(board_id="B", center=[1, 2, 3]), frame(valid=False)]
        result = fuse(frames, "A")
        assert_allclose(result["board_x"], [1, 0, 0])
        assert_allclose(result["center"], [0, 0, 0.6])

    def test_missing_frames_do_not_count(self):
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            fuse([frame()] * 11 + [frame(valid=False), frame(board_id="B")], "A")

    def test_bad_depth_and_back_facing_normals_are_rejected(self):
        for bad in (frame(center=[0, 0, 0]), frame(center=[0, np.nan, 1]),
                    frame(normal=[0, 0, 1]), frame(board_x=[0, 0, -1])):
            with self.subTest(frame=bad), self.assertRaises(ValueError):
                fuse([bad] * 12, "A")

    def test_burst_with_position_jitter_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unstable"):
            fuse([frame(), frame(center=[0.006, 0, 0.6])] * 6, "A")


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.arm = Chain()
        self.q = np.radians([5, -98, 132, -42, 56, 6])

    def test_rotation_log_at_half_turn(self):
        R = vc.exp_rot(np.pi * vc.unit([1, -2, 1]))
        assert_allclose(vc.exp_rot(rot_log(R)), R, atol=1e-10)

    def test_geometric_jacobian_matches_finite_differences(self):
        _, J = self.arm.fk(self.q, jacobian=True)
        h = 1e-6
        for j, axis in enumerate(np.eye(6)):
            plus = self.arm.fk(self.q + h * axis)
            minus = self.arm.fk(self.q - h * axis)
            dp = plus[:3, 3] - minus[:3, 3]
            dr = rot_log(plus[:3, :3] @ minus[:3, :3].T)
            assert_allclose(np.r_[dp, dr] / (2 * h), J[:, j], atol=1e-8)

    def test_maximum_joint_change_ranks_distinct_solutions(self):
        target = self.arm.fk(self.q)
        options = planner.ik_candidates(self.arm, self.q, target[:3, 3],
                                        target[:3, :3], self.arm.limits)
        self.assertGreaterEqual(len(options), 2)
        self.assertAlmostEqual(options[0][1], 0)
        scores = [x[1] for x in options]
        self.assertEqual(scores, sorted(scores))
        for q, score in options:
            self.assertAlmostEqual(score, np.degrees(np.abs(q - self.q)).max())
            assert_allclose(self.arm.fk(q), target, atol=1e-6)

    def test_quintic_profile_is_monotone(self):
        s = planner.quintic(np.linspace(0, 1, 501))
        self.assertTrue((np.diff(s) >= 0).all())
        assert_allclose(s[[0, 250, -1]], [0, 0.5, 1])

    def test_reach_check_reports_incomplete_segment(self):
        length, reason = planner.line_reach(self.arm, np.zeros(6), [1, 0, 0], 2)
        self.assertLess(length, 2)
        self.assertIsNotNone(reason)
        with self.assertRaises(ValueError):
            planner.line_reach(self.arm, self.q, [0, 0, 1], 0.1, step=0)

    def test_reject_endpoint_behind_target_or_out_of_limits(self):
        box = dict(center=self.arm.fk(self.q)[:3, 3], normal=np.array([1, 0, 0]))
        with self.assertRaisesRegex(ValueError, "target plane"):
            planner.sample_path(self.arm, self.q, self.q, box, np.zeros(3))
        with self.assertRaisesRegex(ValueError, "joint limit"):
            planner.sample_path(self.arm, self.q * 5, self.q, box, np.zeros(3))


class IntegrationTests(unittest.TestCase):
    def test_ideal_inputs_recover_hidden_target(self):
        _, metrics, report = simulate(0)
        self.assertLess(metrics["calibration_rms_mm"], 1e-7)
        self.assertLess(metrics["lateral_error_mm"], 0.001)
        self.assertAlmostEqual(metrics["standoff_mm"], 140, places=3)
        self.assertLess(metrics["tilt_deg"], 0.001)
        self.assertIsNone(report[-1]["rejection"])

    def test_noisy_example_ends_at_estimated_plane_offset(self):
        scene, metrics, report = simulate(0.2)
        self.assertGreater(metrics["calibration_rms_mm"], 0)
        self.assertLess(metrics["lateral_error_mm"], 1)
        self.assertAlmostEqual(report[-1]["reach_mm"], 140)
        tip = np.array(scene["links"][-1][-1]) + np.array(scene["rotations"][-1]) @ scene["tcp"]
        estimate = scene["box"]
        distance = (tip - estimate["center"]) @ estimate["normal"]
        self.assertAlmostEqual(distance, scene["standoff"], places=5)

    def test_bundled_viewer_matches_demo(self):
        raw = (Path(__file__).parents[1] / "viewer" / "scene.js").read_text()
        bundled = json.loads(raw.split("window.scene = ")[1].strip().removesuffix(";"))
        generated, _, _ = simulate()
        for name in ("links", "rotations", "tcp"):
            assert_allclose(bundled[name], generated[name], atol=2e-6)
        for name in ("center", "normal", "board_x"):
            assert_allclose(bundled["box"][name], generated["box"][name], atol=1e-8)

    def test_trace_absolute_peaks_per_joint_and_phase(self):
        row = {f"{key}{i}": "0" for key in ("q", "tq") for i in range(6)}
        rows = [dict(row, label="release", tq1="-0.01"),
                dict(row, label="release", q1="0.001", q5="-0.02"),
                dict(row, label="approach", tq1="0.2")]
        summary = phase_peaks(rows, "release")
        self.assertEqual(summary["samples"], 2)
        self.assertAlmostEqual(summary["peak_deg"]["J2"], np.degrees(0.01))
        self.assertAlmostEqual(summary["peak_deg"]["J6"], np.degrees(0.02))
        with self.assertRaises(ValueError):
            phase_peaks(rows, "missing")
        with self.assertRaises(ValueError):
            phase_peaks([dict(row, label="release", tq1="nan")], "release")
