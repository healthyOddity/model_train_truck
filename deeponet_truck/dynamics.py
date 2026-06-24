from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def wrap_angle_error_np(angle: np.ndarray) -> np.ndarray:
    return ((angle + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)


def wrap_angle_error_torch(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + torch.pi, 2.0 * torch.pi) - torch.pi


class NominalTruckDynamics(nn.Module):
    """Single-unit truck dynamics extracted from the no-trailer branch of the modular model."""

    def __init__(self, params: dict[str, float]) -> None:
        super().__init__()
        self.register_buffer("m_t", torch.tensor(float(params["m_t"])))
        self.register_buffer("Iz_t", torch.tensor(float(params["Iz_t"])))
        self.register_buffer("L_t", torch.tensor(float(params["L_t"])))
        self.register_buffer("a_t", torch.tensor(float(params["a_t"])))
        self.register_buffer("Cf", torch.tensor(float(params["Cf"])))
        self.register_buffer("Cr", torch.tensor(float(params["Cr"])))
        self.register_buffer("wheel_radius", torch.tensor(float(params["wheel_radius"])))
        self.register_buffer("track_width", torch.tensor(float(params["track_width"])))
        self.register_buffer("steering_ratio", torch.tensor(float(params["steering_ratio"])))
        self.register_buffer("rho", torch.tensor(float(params["rho"])))
        self.register_buffer("CdA_t", torch.tensor(float(params["CdA_t"])))
        self.register_buffer("rolling_coeff", torch.tensor(float(params["rolling_coeff"])))
        self.register_buffer("min_speed_mps", torch.tensor(float(params["min_speed_mps"])))
        self.register_buffer("g", torch.tensor(9.81))
        self.register_buffer("_eps", torch.tensor(1.0e-8))

    def _signed_safe_velocity(self, velocity: torch.Tensor) -> torch.Tensor:
        sign = torch.where(velocity >= 0.0, 1.0, -1.0).to(dtype=velocity.dtype, device=velocity.device)
        return sign * torch.clamp(torch.abs(velocity), min=float(self.min_speed_mps.item()))

    def derivatives(
        self,
        state: torch.Tensor,
        control: torch.Tensor,
        force_residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x_t = state[:, 0]
        y_t = state[:, 1]
        psi_t = state[:, 2]
        vx_t = state[:, 3]
        vy_t = state[:, 4]
        r_t = state[:, 5]

        steer_sw_rad = control[:, 0]
        torque_fl = control[:, 1]
        torque_fr = control[:, 2]
        torque_rl = control[:, 3]
        torque_rr = control[:, 4]

        delta_f = steer_sw_rad / self.steering_ratio
        b_t = self.L_t - self.a_t
        vx_t_safe = self._signed_safe_velocity(vx_t)

        alpha_f = delta_f - torch.atan2(vy_t + self.a_t * r_t, vx_t_safe + self._eps)
        alpha_r = -torch.atan2(vy_t - b_t * r_t, vx_t_safe + self._eps)

        fyf = self.Cf * alpha_f
        fyr = self.Cr * alpha_r

        fx_fl = torque_fl / self.wheel_radius
        fx_fr = torque_fr / self.wheel_radius
        fx_rl = torque_rl / self.wheel_radius
        fx_rr = torque_rr / self.wheel_radius

        cos_delta = torch.cos(delta_f)
        sin_delta = torch.sin(delta_f)
        front_longitudinal = fx_fl + fx_fr
        rear_longitudinal = fx_rl + fx_rr
        fx_front_body = front_longitudinal * cos_delta
        fy_front_from_drive = front_longitudinal * sin_delta

        speed = torch.sqrt(vx_t * vx_t + vy_t * vy_t + self._eps)
        drag_t = -0.5 * self.rho * self.CdA_t * speed * vx_t
        roll_t = self.rolling_coeff * self.m_t * self.g * torch.tanh(10.0 * vx_t)

        if force_residual is None:
            delta_fx = torch.zeros_like(vx_t)
            delta_fy = torch.zeros_like(vx_t)
            delta_mz = torch.zeros_like(vx_t)
        else:
            delta_fx = force_residual[:, 0]
            delta_fy = force_residual[:, 1]
            delta_mz = force_residual[:, 2]

        fx_total_t = fx_front_body + rear_longitudinal + fyf * sin_delta + drag_t - roll_t + delta_fx
        fy_total_t = fyf * cos_delta + fyr + fy_front_from_drive + delta_fy

        dvx_t = fx_total_t / self.m_t + r_t * vy_t
        dvy_t = fy_total_t / self.m_t - r_t * vx_t
        dpsi_t = r_t
        dr_t = (
            self.a_t * (fyf * cos_delta + fy_front_from_drive)
            - b_t * fyr
            + (fx_fr - fx_fl) * (self.track_width * 0.5)
            + (fx_rr - fx_rl) * (self.track_width * 0.5)
            + delta_mz
        ) / self.Iz_t

        dx_t = vx_t * torch.cos(psi_t) - vy_t * torch.sin(psi_t)
        dy_t = vx_t * torch.sin(psi_t) + vy_t * torch.cos(psi_t)

        derivatives = torch.stack([dx_t, dy_t, dpsi_t, dvx_t, dvy_t, dr_t], dim=1)
        aux = {
            "alpha_f": alpha_f,
            "alpha_r": alpha_r,
            "fyf": fyf,
            "fyr": fyr,
            "fx_total_t": fx_total_t,
            "fy_total_t": fy_total_t,
        }
        return derivatives, aux

    def step(
        self,
        state: torch.Tensor,
        control: torch.Tensor,
        dt: torch.Tensor,
        force_residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dt.ndim == 1:
            dt = dt.unsqueeze(1)

        k1, _ = self.derivatives(state, control, force_residual)
        k2, _ = self.derivatives(state + 0.5 * dt * k1, control, force_residual)
        k3, _ = self.derivatives(state + 0.5 * dt * k2, control, force_residual)
        k4, _ = self.derivatives(state + dt * k3, control, force_residual)
        next_state = state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        next_state = next_state.clone()
        next_state[:, 2] = wrap_angle_error_torch(next_state[:, 2])
        return next_state, k1

    def rollout(
        self,
        initial_state: torch.Tensor,
        control_sequence: torch.Tensor,
        dt_sequence: torch.Tensor,
        force_residual_sequence: torch.Tensor | None = None,
        transition_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, transition_count, _ = control_sequence.shape
        state_steps: list[torch.Tensor] = [initial_state]
        derivative_steps: list[torch.Tensor] = []

        for step_index in range(transition_count):
            current_state = state_steps[-1]
            step_force = None if force_residual_sequence is None else force_residual_sequence[:, step_index]
            next_state, derivatives = self.step(
                current_state,
                control_sequence[:, step_index],
                dt_sequence[:, step_index],
                step_force,
            )
            if transition_mask is not None:
                valid = transition_mask[:, step_index : step_index + 1].to(dtype=next_state.dtype)
                next_state = valid * next_state + (1.0 - valid) * current_state
                derivatives = valid * derivatives
            state_steps.append(next_state)
            derivative_steps.append(derivatives)

        state_rollout = torch.stack(state_steps, dim=1)
        derivative_rollout = torch.stack(derivative_steps, dim=1)
        return state_rollout, derivative_rollout
