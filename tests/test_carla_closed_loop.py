"""Offline unit tests for live CARLA closed-loop reward, privileged expert, RL PPO & CarlaLiveBackend."""

from __future__ import annotations

import numpy as np
import torch
import yaml

from data_pipeline.schema import AgentBox3D
from inference.sim_backend import CarlaLiveBackend
from models.geometry import load_sensor_rig
from sim.carla_env import PrivilegedRouteExpert, StepMetrics, compute_closed_loop_reward
from training.train_policy import PolicySystem
from training.train_rl_ppo import RLPolicyWrapper, compute_gae, ppo_update


def test_closed_loop_reward_shaping() -> None:
    clear_prog = compute_closed_loop_reward(StepMetrics(route_progress_m=2.0, speed_mps=8.0, lateral_error_m=0.1))
    veh_col = compute_closed_loop_reward(StepMetrics(route_progress_m=0.5, collision_intensity=5.0, collision_type="vehicle"))
    ped_col = compute_closed_loop_reward(StepMetrics(route_progress_m=0.5, collision_intensity=5.0, collision_type="pedestrian"))
    solid_lane = compute_closed_loop_reward(StepMetrics(route_progress_m=1.0, lane_invasion_type="solid"))
    broken_lane = compute_closed_loop_reward(StepMetrics(route_progress_m=1.0, lane_invasion_type="broken"))
    red_viol = compute_closed_loop_reward(StepMetrics(route_progress_m=1.0, red_light_violation=True))
    stop_viol = compute_closed_loop_reward(StepMetrics(route_progress_m=1.0, stop_sign_violation=True))
    done_bonus = compute_closed_loop_reward(StepMetrics(route_progress_m=1.0, completed=True))

    assert clear_prog > 1.5
    assert ped_col < veh_col < 0.0
    assert solid_lane < broken_lane < clear_prog
    assert red_viol < stop_viol < 0.0
    assert done_bonus > clear_prog + 12.0


def test_privileged_route_expert_clear_yield_and_stops() -> None:
    expert = PrivilegedRouteExpert()
    route = np.stack([np.linspace(3.5, 35.0, 10), np.zeros(10)], axis=-1).astype(np.float32)

    wps_clear, spd_clear, stop_clear = expert.compute_targets(route, ego_speed_mps=6.0, speed_limit_mps=11.11)
    assert wps_clear.shape == (8, 2)
    assert spd_clear > 8.0 and stop_clear == 0.0

    # Lead stopped vehicle 5m ahead
    lead = [AgentBox3D(category="vehicle", x=6.0, y=0.0, z=0.8, length=4.5, width=2.0, height=1.6, vx=0.0)]
    wps_lead, spd_lead, stop_lead = expert.compute_targets(route, ego_speed_mps=6.0, agents=lead)
    assert wps_lead.shape == (8, 2)
    assert spd_lead < spd_clear and stop_lead == 1.0

    # Red light at 6m
    _, spd_red, stop_red = expert.compute_targets(route, ego_speed_mps=5.0, tl_state=3, tl_dist_m=6.0)
    assert spd_red < 1.0 and stop_red == 1.0

    # STOP sign at 4m
    _, spd_sign, stop_sign = expert.compute_targets(route, ego_speed_mps=4.0, sign_state=1, sign_dist_m=4.0)
    assert spd_sign == 0.0 and stop_sign == 1.0


def test_rl_ppo_wrapper_freezes_perception_and_updates_policy() -> None:
    with open("configs/train_policy.yaml", "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    cfg["backbone"]["name"] = "tiny_stub"
    cfg["backbone"]["pretrained"] = False
    cfg["backbone"]["out_dim"] = 64
    cfg["vector_space"]["num_queries"] = 16
    cfg["vector_space"]["d_model"] = 64
    cfg["vector_space"]["n_layers"] = 1
    cfg["vector_space"]["n_heads"] = 4
    cfg["decision_policy"]["d_model"] = 64
    cfg["decision_policy"]["n_layers"] = 2
    cfg["decision_policy"]["n_heads"] = 4

    sys_model = PolicySystem(cfg, pretrained_backbone=False)
    wrapper = RLPolicyWrapper(sys_model, num_vs_tokens=16)

    bb_before = {k: v.clone() for k, v in wrapper.system.backbone.state_dict().items()}
    vs_before = {k: v.clone() for k, v in wrapper.system.vector_space.state_dict().items()}
    ref_before = {k: v.clone() for k, v in wrapper.ref_policy.state_dict().items()}
    pol_before = next(wrapper.system.policy.parameters()).clone()

    ctx = torch.randn(16, 19, 64)
    route = torch.randn(16, 10, 2)
    spd = torch.rand(16, 1) * 10.0

    act_dict, raw_act, old_lp, val = wrapper.act(ctx[:1], route[:1], spd[:1])
    assert act_dict["waypoints"].shape == (8, 2)
    assert raw_act.shape == (1, 18)
    assert old_lp.shape == (1,) and val.shape == (1,)

    opt = torch.optim.AdamW(
        list(wrapper.system.policy.parameters()) + list(wrapper.value_head.parameters()) + [wrapper.log_std],
        lr=1e-3,
    )
    rews = torch.ones(16)
    vals = torch.zeros(16)
    dones = torch.zeros(16)
    adv, ret = compute_gae(rews, vals, dones)
    actions = raw_act.expand(16, -1).clone()
    old_lps = old_lp.expand(16).clone()

    stats = ppo_update(wrapper, opt, ctx, route, spd, actions, old_lps, adv, ret, ppo_epochs=2, batch_size=8)
    assert "kl_div" in stats and "policy_loss" in stats

    # Backbone, VectorSpace, and ref_policy remain untouched
    for k, v in wrapper.system.backbone.state_dict().items():
        assert torch.equal(v, bb_before[k])
    for k, v in wrapper.system.vector_space.state_dict().items():
        assert torch.equal(v, vs_before[k])
    for k, v in wrapper.ref_policy.state_dict().items():
        assert torch.equal(v, ref_before[k])
    assert not torch.equal(next(wrapper.system.policy.parameters()), pol_before)


def test_carla_live_backend_delegation() -> None:
    calibs, _ = load_sensor_rig("configs/sensors.yaml", preset="bench2drive_6cam")

    class _MockEnv:
        def __init__(self) -> None:
            self.applied = []

        def reset(self, route_idx: int = 0, town: str = "Town05"):
            return {"calibs": len(calibs), "route_idx": route_idx}, {"town": town}

        def step(self, steer: float, throttle: float, brake: float):
            self.applied.append((steer, throttle, brake))
            return {"step": len(self.applied)}, 1.25, False, {"metrics": StepMetrics(route_progress_m=1.25)}

        def close(self) -> None:
            pass

    mock_env = _MockEnv()
    backend = CarlaLiveBackend(env=mock_env, town="Town05")
    s0 = backend.reset(clip_idx=2)
    assert s0["route_idx"] == 2 and backend.scenario_names == ["Town05_CARLA_Live"]

    s1 = backend.step(0.4, 0.6, 0.0)
    assert s1["step"] == 1 and backend.last_reward == 1.25 and not backend.last_done
    assert mock_env.applied == [(0.4, 0.6, 0.0)]
