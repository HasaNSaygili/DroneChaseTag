"""Üstten görünüm kamerası: arenanın tamamı kadraja girmeli (MuJoCo sürümünden bağımsız)."""
import mujoco
import pytest

from chase_tag.viewer import CAM_TOP, ortho_fovy


def test_top_view_covers_the_whole_arena():
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = CAM_TOP["distance"], CAM_TOP["azimuth"], CAM_TOP["elevation"]
    cam.orthographic = 1
    model.vis.global_.fovy = ortho_fovy(CAM_TOP["height"], CAM_TOP["distance"])
    scene = mujoco.MjvScene(model, 10)
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), mujoco.MjvPerturb(), cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
    # frustum_top = görünen dikey genişliğin yarısı (m)
    assert 2 * scene.camera[0].frustum_top == pytest.approx(CAM_TOP["height"], rel=1e-3)
