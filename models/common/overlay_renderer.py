"""Module 4: Deterministic Geometric Overlay (< 2 ms) for DashSplat / Tesla Reality View.

Projects:
1. Smooth translucent glowing trajectory ribbon along the planned path;
2. Stacked 4-blade floating 3D turn chevrons at the far end of the route;
3. Sculpted multi-station 3D fastback Tesla sedan with metallic/clearcoat specular
   shading, glass roof, steered alloy wheels, soft asphalt contact shadow, and wraparound LED tail bar.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from models.common.geometry import CameraCalibration, orbital_camera_calibration, project_points_ego_to_image

_LIGHT_DIR = np.array([0.42, -0.35, 0.84], dtype=np.float32)
_LIGHT_DIR /= np.linalg.norm(_LIGHT_DIR)


def _shade_poly_rgb(
    verts: np.ndarray,
    base_rgb: tuple[int, int, int],
    cam_pos_ego: np.ndarray,
    center_ref: np.ndarray,
    shininess: float = 28.0,
    spec_strength: float = 0.25,
) -> tuple[int, int, int]:
    """Compute directional + hemisphere + Blinn-Phong clearcoat shading for a 3D face."""
    n = np.cross(verts[1] - verts[0], verts[2] - verts[0])
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-7:
        return base_rgb
    n /= n_len
    cent = verts.mean(axis=0)
    if float(np.dot(n, cent - center_ref)) < 0.0:
        n = -n

    diff = max(0.0, float(np.dot(n, _LIGHT_DIR)))
    hemi = 0.5 + 0.5 * float(n[2])  # brighter top, darker bottom skirt
    ambient = 0.42 + 0.28 * hemi

    v_dir = cam_pos_ego - cent
    v_len = float(np.linalg.norm(v_dir)) + 1e-6
    half_v = _LIGHT_DIR + (v_dir / v_len)
    half_v /= float(np.linalg.norm(half_v)) + 1e-6
    spec = spec_strength * (max(0.0, float(np.dot(n, half_v))) ** shininess)

    lit = min(1.18, ambient + 0.52 * diff)
    out = tuple(
        int(min(255, max(0, ch * lit + 255.0 * spec)))
        for ch in base_rgb
    )
    return out


def _append_loft_quads(
    faces: list[tuple[np.ndarray, tuple[int, int, int], float, float, bool]],
    stations: list[np.ndarray],
    colors: list[tuple[int, int, int]],
    shininess: float = 28.0,
    spec: float = 0.22,
) -> None:
    """Connect closed/open N-vertex cross-section rings into quad faces."""
    for si in range(len(stations) - 1):
        r0 = stations[si]
        r1 = stations[si + 1]
        m = len(r0)
        for pi in range(m - 1):
            quad = np.stack([r0[pi], r1[pi], r1[pi + 1], r0[pi + 1]], axis=0)
            col = colors[min(pi, len(colors) - 1)]
            faces.append((quad, col, shininess, spec, True))


def _append_box(
    faces: list[tuple[np.ndarray, tuple[int, int, int], float, float, bool]],
    cx: float,
    cy: float,
    cz: float,
    lx: float,
    wy: float,
    hz: float,
    color_rgb: tuple[int, int, int],
    yaw_rad: float = 0.0,
    shaded: bool = True,
) -> None:
    """Append 6 faces of an oriented box (used for trim, mirrors, calipers, LED light bars)."""
    hx, hy, hz2 = lx * 0.5, wy * 0.5, hz * 0.5
    local = np.array(
        [
            [-hx, -hy, -hz2],
            [+hx, -hy, -hz2],
            [+hx, +hy, -hz2],
            [-hx, +hy, -hz2],
            [-hx, -hy, +hz2],
            [+hx, -hy, +hz2],
            [+hx, +hy, +hz2],
            [-hx, +hy, +hz2],
        ],
        dtype=np.float32,
    )
    if abs(yaw_rad) > 1e-5:
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        local = local @ R.T
    pts = local + np.array([cx, cy, cz], dtype=np.float32)
    for idx in ([0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]):
        faces.append((pts[idx], color_rgb, 24.0, 0.15, shaded))


def _append_wheel(
    faces: list[tuple[np.ndarray, tuple[int, int, int], float, float, bool]],
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    width: float,
    yaw_rad: float = 0.0,
    n_seg: int = 12,
) -> None:
    """Append a 12-sided cylindrical tire + recessed metallic alloy rim disc."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float32)
    rx = radius * np.cos(ang)
    rz = radius * np.sin(ang)
    hy = width * 0.5

    outer = np.stack([rx, np.full_like(rx, hy), rz], axis=-1)
    inner = np.stack([rx, np.full_like(rx, -hy), rz], axis=-1)
    rim_out = np.stack([0.62 * rx, np.full_like(rx, hy + 0.008), 0.62 * rz], axis=-1)
    rim_in = np.stack([0.62 * rx, np.full_like(rx, -hy - 0.008), 0.62 * rz], axis=-1)

    if abs(yaw_rad) > 1e-5:
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        outer = outer @ R.T
        inner = inner @ R.T
        rim_out = rim_out @ R.T
        rim_in = rim_in @ R.T

    shift = np.array([cx, cy, cz], dtype=np.float32)
    outer = outer + shift
    inner = inner + shift
    rim_out = rim_out + shift
    rim_in = rim_in + shift

    tire_col = (34, 38, 44)
    rim_col = (128, 138, 152)
    # Sidewalls & rim discs (push outer/inner face normals naturally)
    faces.append((outer, tire_col, 8.0, 0.04, True))
    faces.append((inner[::-1], tire_col, 8.0, 0.04, True))
    faces.append((rim_out if cy >= 0.0 else rim_in[::-1], rim_col, 36.0, 0.35, True))
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tread = np.stack([inner[i], inner[j], outer[j], outer[i]], axis=0)
        faces.append((tread, (28, 31, 36), 6.0, 0.03, True))


class OverlayRenderer:
    """Fast 3D trajectory ribbon + end-of-road stacked chevrons + sculpted 3D Tesla sedan renderer."""

    def __init__(
        self,
        orbital_radius: float = 16.5,
        orbital_pitch_deg: float = -19.0,
        orbital_fov_deg: float = 58.0,
        orbital_target: tuple[float, float, float] = (3.0, 0.0, 1.0),
        width: int = 512,
        height: int = 288,
        lane_half_width_m: float = 0.90,
    ) -> None:
        self.orbital_radius = orbital_radius
        self.orbital_pitch_deg = orbital_pitch_deg
        self.orbital_fov_deg = orbital_fov_deg
        self.orbital_target = orbital_target
        self.width = width
        self.height = height
        self.lane_half_width_m = lane_half_width_m

    def _status_color_rgb(self, brake: float, target_speed: float) -> tuple[int, int, int]:
        if brake > 0.25 or target_speed < 0.5:
            return (245, 70, 85)    # Braking / Red light stop
        if target_speed < 4.0:
            return (250, 190, 55)   # Slowing / Turning
        return (56, 200, 255)       # Autonomous cruising (Tesla cyan-blue)

    def render_trajectory_ribbon(
        self,
        frame_rgb: np.ndarray,
        waypoints_ego: np.ndarray,
        calib: CameraCalibration,
        brake: float = 0.0,
        target_speed: float = 8.0,
    ) -> np.ndarray:
        """Project predicted [N, 2] ego waypoints as a smooth luminous ground path ribbon."""
        wps = np.asarray(waypoints_ego, dtype=np.float32)
        if len(wps) < 2:
            return frame_rgb
        route_span = float(np.linalg.norm(wps[-1] - wps[0]))
        if float(np.max(wps[:, 0])) < 3.0 or route_span < 1.2:
            return frame_rgb

        pts_2d = np.vstack([np.array([[2.20, 0.0]], dtype=np.float32), wps])
        tangents = np.zeros_like(pts_2d)
        tangents[:-1] = pts_2d[1:] - pts_2d[:-1]
        tangents[-1] = tangents[-2]
        norms_v = np.linalg.norm(tangents, axis=-1, keepdims=True)
        tangents = np.where(norms_v > 1e-3, tangents / norms_v.clip(min=1e-3), np.array([1.0, 0.0], dtype=np.float32))
        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)

        tapers = np.linspace(1.0, 0.68, len(pts_2d), dtype=np.float32)[:, None]
        left_xy = pts_2d + normals * (self.lane_half_width_m * 0.92) * tapers
        right_xy = pts_2d - normals * (self.lane_half_width_m * 0.92) * tapers
        glow_l_xy = pts_2d + normals * (self.lane_half_width_m * 1.24) * tapers
        glow_r_xy = pts_2d - normals * (self.lane_half_width_m * 1.24) * tapers

        n_p = len(pts_2d)
        z_col = np.full(n_p, 0.035, dtype=np.float32)
        all_3d = np.vstack(
            [
                np.column_stack([left_xy, z_col]),
                np.column_stack([right_xy, z_col]),
                np.column_stack([glow_l_xy, np.full(n_p, 0.025, dtype=np.float32)]),
                np.column_stack([glow_r_xy, np.full(n_p, 0.025, dtype=np.float32)]),
            ]
        )
        uv_all, z_all, _ = project_points_ego_to_image(all_3d, calib)
        uv_l, uv_r = uv_all[:n_p], uv_all[n_p : 2 * n_p]
        uv_gl, uv_gr = uv_all[2 * n_p : 3 * n_p], uv_all[3 * n_p : 4 * n_p]
        z_l, z_r = z_all[:n_p], z_all[n_p : 2 * n_p]

        valid_mask = (z_l > 0.35) & (z_r > 0.35)
        if np.count_nonzero(valid_mask) < 2:
            return frame_rgb

        uv_l_v = uv_l[valid_mask]
        uv_r_v = uv_r[valid_mask]
        uv_gl_v = uv_gl[valid_mask]
        uv_gr_v = uv_gr[valid_mask]

        color = self._status_color_rgb(brake, target_speed)
        soft_col = tuple(min(255, int(c * 0.85 + 35)) for c in color)

        # Outer halo glow pass
        glow_poly = np.vstack([uv_gl_v, uv_gr_v[::-1]]).astype(np.int32)
        glow_layer = frame_rgb.copy()
        cv2.fillPoly(glow_layer, [glow_poly], soft_col)
        cv2.addWeighted(glow_layer, 0.20, frame_rgb, 0.80, 0.0, dst=frame_rgb)

        # Crisp glowing core ribbon
        core_poly = np.vstack([uv_l_v, uv_r_v[::-1]]).astype(np.int32)
        core_layer = frame_rgb.copy()
        cv2.fillPoly(core_layer, [core_poly], color)
        cv2.addWeighted(core_layer, 0.44, frame_rgb, 0.56, 0.0, dst=frame_rgb)

        rail_w = max(1, int(round(frame_rgb.shape[1] / 512.0 * 1.6)))
        cv2.polylines(frame_rgb, [uv_l_v.astype(np.int32)], False, soft_col, rail_w, cv2.LINE_AA)
        cv2.polylines(frame_rgb, [uv_r_v.astype(np.int32)], False, soft_col, rail_w, cv2.LINE_AA)
        return frame_rgb

    def render_ego_car_3d(
        self,
        frame_rgb: np.ndarray,
        calib: CameraCalibration,
        steer: float = 0.0,
        brake: float = 0.0,
    ) -> np.ndarray:
        """Render a sculpted fastback 3D sedan with clearcoat shading, glass roof, steered alloy wheels & LED bar."""
        steer_rad = float(np.clip(steer, -1.0, 1.0)) * 0.52
        cam_pos_ego = calib.T_ego_from_cam[:3, 3].astype(np.float32)
        center_ref = np.array([0.0, 0.0, 0.58], dtype=np.float32)

        # 1. Ground contact shadows (outer penumbra + dark umbra right beneath tires & pan)
        shad_t = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False, dtype=np.float32)
        ring_outer = np.stack([2.45 * np.cos(shad_t), 1.18 * np.sin(shad_t), np.full_like(shad_t, 0.014)], axis=-1)
        ring_inner = np.stack([2.18 * np.cos(shad_t), 0.96 * np.sin(shad_t), np.full_like(shad_t, 0.016)], axis=-1)
        uv_so, z_so, _ = project_points_ego_to_image(np.vstack([ring_outer, ring_inner]), calib)
        if np.all(z_so > 0.3):
            sh_layer = frame_rgb.copy()
            cv2.fillPoly(sh_layer, [np.rint(uv_so[:24]).astype(np.int32)], (8, 11, 16), cv2.LINE_AA)
            cv2.addWeighted(sh_layer, 0.34, frame_rgb, 0.66, 0.0, dst=frame_rgb)
            sh_layer2 = frame_rgb.copy()
            cv2.fillPoly(sh_layer2, [np.rint(uv_so[24:]).astype(np.int32)], (6, 8, 12), cv2.LINE_AA)
            cv2.addWeighted(sh_layer2, 0.45, frame_rgb, 0.55, 0.0, dst=frame_rgb)

        # Tuple: (verts [K, 3], rgb, shininess, spec_strength, use_shading)
        faces: list[tuple[np.ndarray, tuple[int, int, int], float, float, bool]] = []

        # 2. Lofted lower metallic pearl-white bodywork (10 longitudinal stations)
        # Station format: (x, half_width_bottom, z_bottom, half_width_shoulder, z_shoulder)
        body_spec = [
            (-2.30, 0.72, 0.28, 0.80, 0.78),   # rear diffuser lip
            (-2.12, 0.85, 0.26, 0.92, 0.86),   # rear quarter haunch / trunk
            (-1.55, 0.86, 0.28, 0.94, 0.88),   # rear wheel arch (cleared)
            (-0.75, 0.92, 0.26, 0.94, 0.85),   # rear doors
            (0.10,  0.92, 0.26, 0.94, 0.83),   # B-pillar / front doors
            (0.95,  0.90, 0.26, 0.93, 0.81),   # cowl / A-pillar base
            (1.62,  0.84, 0.28, 0.90, 0.75),   # front wheel arch (cleared)
            (2.08,  0.78, 0.27, 0.82, 0.62),   # sloped Tesla hood nose
            (2.32,  0.58, 0.27, 0.60, 0.46),   # rounded front bumper nose
        ]
        body_rings = []
        for x, wb, zb, ws, zs in body_spec:
            w_deck = ws * 0.90
            ring = np.array(
                [
                    [x, -wb, zb],
                    [x, -ws, zs],
                    [x, -w_deck, zs + 0.05],
                    [x, +w_deck, zs + 0.05],
                    [x, +ws, zs],
                    [x, +wb, zb],
                ],
                dtype=np.float32,
            )
            body_rings.append(ring)

        pearl_body = (224, 232, 242)
        pearl_hood = (232, 239, 248)
        _append_loft_quads(faces, body_rings, [pearl_body, pearl_body, pearl_hood, pearl_body, pearl_body], shininess=38.0, spec=0.26)
        # Rear fascia & front bumper caps (painted pearl/diffuser trim)
        faces.append((body_rings[0][[0, 1, 4, 5]], (44, 50, 62), 18.0, 0.12, True))     # lower diffuser
        faces.append((body_rings[0][[1, 2, 3, 4]], pearl_body, 32.0, 0.22, True))       # trunk face
        faces.append((body_rings[-1][[0, 5, 4, 1]], pearl_body, 36.0, 0.24, True))      # front nose
        faces.append((body_rings[-1][[1, 4, 3, 2]], pearl_hood, 36.0, 0.24, True))

        # 3. Sculpted fastback glasshouse (panoramic windshield -> roof -> fastback rear window)
        # Station format: (x, half_w_belt, z_belt, half_w_roof, z_roof)
        cabin_spec = [
            (-1.82, 0.74, 0.86, 0.62, 0.94),   # fastback tail base
            (-1.25, 0.82, 0.88, 0.68, 1.24),   # sleek sloped rear glass
            (-0.45, 0.83, 0.86, 0.69, 1.37),   # C/B-pillar roof crown
            (0.20,  0.82, 0.84, 0.68, 1.34),   # panoramic roof center
            (0.82,  0.82, 0.82, 0.65, 1.04),   # steep windshield rake
            (1.06,  0.80, 0.80, 0.68, 0.82),   # windshield base cowl
        ]
        glass_rings = []
        for x, wb, zb, wr, zr in cabin_spec:
            glass_rings.append(
                np.array(
                    [
                        [x, -wb, zb],
                        [x, -wr, zr],
                        [x, +wr, zr],
                        [x, +wb, zb],
                    ],
                    dtype=np.float32,
                )
            )
        glass_col = (26, 36, 52)
        side_glass = (32, 42, 58)
        _append_loft_quads(faces, glass_rings, [side_glass, glass_col, side_glass], shininess=72.0, spec=0.45)

        # Slim painted A/B/C roof shoulder arches on both sides
        for side in (-1.0, 1.0):
            for idx_a, idx_b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
                xa, _, zba, wra, zra = cabin_spec[idx_a]
                xb, _, zbb, wrb, zrb = cabin_spec[idx_b]
                pillar = np.array(
                    [
                        [xa, side * (wra - 0.01), zra + 0.01],
                        [xb, side * (wrb - 0.01), zrb + 0.01],
                        [xb, side * (wrb + 0.05), zrb - 0.02],
                        [xa, side * (wra + 0.05), zra - 0.02],
                    ],
                    dtype=np.float32,
                )
                faces.append((pillar, pearl_body, 36.0, 0.24, True))

        # Side mirrors
        _append_box(faces, 0.68, +1.01, 0.88, 0.20, 0.16, 0.09, pearl_body, shaded=True)
        _append_box(faces, 0.68, -1.01, 0.88, 0.20, 0.16, 0.09, pearl_body, shaded=True)

        # 4. 4 Cylindrical steered wheels with alloy rims seated cleanly outboard of arches
        for wx, wy, y_steer in ((1.42, 0.95, steer_rad), (1.42, -0.95, steer_rad), (-1.42, 0.95, 0.0), (-1.42, -0.95, 0.0)):
            _append_wheel(faces, wx, wy, 0.33, radius=0.33, width=0.25, yaw_rad=y_steer, n_seg=12)

        # 5. Full-width wraparound rear LED bar + crisp front headlights (unshaded emissive)
        if brake > 0.1:
            tail_bar_col = (255, 58, 70)
            _append_box(faces, -2.31, 0.0, 0.74, 0.06, 1.48, 0.09, tail_bar_col, shaded=False)
            _append_box(faces, -2.26, +0.76, 0.74, 0.12, 0.18, 0.09, (255, 90, 95), shaded=False)
            _append_box(faces, -2.26, -0.76, 0.74, 0.12, 0.18, 0.09, (255, 90, 95), shaded=False)
        else:
            tail_bar_col = (185, 36, 46)
            _append_box(faces, -2.31, 0.0, 0.74, 0.05, 1.42, 0.06, tail_bar_col, shaded=False)

        _append_box(faces, 2.24, +0.62, 0.50, 0.12, 0.30, 0.08, (238, 248, 255), shaded=False)
        _append_box(faces, 2.24, -0.62, 0.50, 0.12, 0.30, 0.08, (238, 248, 255), shaded=False)

        # Batch project every vertex in one vectorized matrix multiply
        vert_counts = [len(f[0]) for f in faces]
        all_verts = np.vstack([f[0] for f in faces])
        uv_all, z_all, _ = project_points_ego_to_image(all_verts, calib)
        R = calib.T_cam_from_ego[:3, :3]
        t = calib.T_cam_from_ego[:3, 3]

        sortable = []
        off = 0
        for (verts, base_col, shin, spec, use_sh), k_v in zip(faces, vert_counts):
            uv_f = uv_all[off : off + k_v]
            z_f = z_all[off : off + k_v]
            off += k_v
            if np.any(z_f <= 0.25):
                continue
            cent_cam_z = float(((verts.mean(axis=0) @ R.T) + t)[2])
            col = _shade_poly_rgb(verts, base_col, cam_pos_ego, center_ref, shininess=shin, spec_strength=spec) if use_sh else base_col
            sortable.append((cent_cam_z, np.rint(uv_f).astype(np.int32), col))

        sortable.sort(key=lambda item: item[0], reverse=True)
        for _, poly, col in sortable:
            cv2.fillPoly(frame_rgb, [poly], col, cv2.LINE_AA)

        return frame_rgb

    def render_floating_route_arrows(
        self,
        frame_rgb: np.ndarray,
        waypoints_ego: np.ndarray,
        calib: CameraCalibration,
        brake: float = 0.0,
        target_speed: float = 8.0,
    ) -> np.ndarray:
        """Render stacked floating 3D turn chevrons (<<<<) at the far end of the planned route."""
        wps = np.asarray(waypoints_ego, dtype=np.float32)
        if len(wps) < 2 or brake > 0.25:
            return frame_rgb
        route_span = float(np.linalg.norm(wps[-1] - wps[0]))
        if float(np.max(wps[:, 0])) < 4.5 or route_span < 2.0:
            return frame_rgb

        pts_2d = np.vstack([np.array([[2.20, 0.0]], dtype=np.float32), wps])
        tangents = np.zeros_like(pts_2d)
        tangents[:-1] = pts_2d[1:] - pts_2d[:-1]
        tangents[-1] = tangents[-2]
        norms_v = np.linalg.norm(tangents, axis=-1, keepdims=True)
        tangents = np.where(norms_v > 1e-3, tangents / norms_v.clip(min=1e-3), np.array([1.0, 0.0], dtype=np.float32))
        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)

        # Anchor chevron stack at the far end of the route (minimum 16m ahead so never crowded next to ego)
        t_end = tangents[-1]
        n_end = normals[-1]
        end_dist = float(np.linalg.norm(pts_2d[-1]))
        anchor_xy = pts_2d[-1].copy()
        if end_dist < 16.0:
            anchor_xy = anchor_xy + t_end * (16.0 - end_dist)

        # Turn side & chevron pointing direction (+1 = pointing left, -1 = pointing right)
        lat_y = float(pts_2d[-1, 1] - pts_2d[1, 1])
        point_sign = 1.0 if lat_y >= 0.0 else -1.0
        # Place billboard cleanly slightly outside the road curve so it doesn't sit in oncoming traffic
        sign_xy = anchor_xy + n_end * (-point_sign * 3.4)

        # Orient 4 tall blades perpendicular to road view vector toward ego camera
        cam_xy = calib.T_ego_from_cam[:2, 3].astype(np.float32)
        to_cam = cam_xy - sign_xy
        to_cam_n = float(np.linalg.norm(to_cam)) + 1e-6
        fwd_dir = to_cam / to_cam_n
        right_axis = np.array([-fwd_dir[1], fwd_dir[0]], dtype=np.float32)  # screen-right horizontal unit dir

        # Stack direction follows pointing vector in horizontal screen plane
        dot_pt = float(np.dot(n_end * point_sign, right_axis))
        horiz_dir = right_axis if dot_pt >= 0.0 else -right_axis
        point_dir = n_end * point_sign

        base_col = self._status_color_rgb(brake, target_speed)
        rim_col = tuple(min(255, int(c * 0.72 + 25)) for c in base_col)
        h_img, w_img = frame_rgb.shape[:2]

        # Subtle ground shadow below chevron bank at z=0.02m
        shad_c = sign_xy
        shad_poly_xy = np.stack(
            [
                shad_c - 2.2 * horiz_dir - 0.35 * fwd_dir,
                shad_c + 2.2 * horiz_dir - 0.35 * fwd_dir,
                shad_c + 2.2 * horiz_dir + 0.35 * fwd_dir,
                shad_c - 2.2 * horiz_dir + 0.35 * fwd_dir,
            ],
            axis=0,
        )
        shad_3d = np.column_stack([shad_poly_xy, np.full(4, 0.02, dtype=np.float32)])
        uv_s, z_s, _ = project_points_ego_to_image(shad_3d, calib)
        if np.all(z_s > 0.4):
            sh_layer = frame_rgb.copy()
            cv2.fillPoly(sh_layer, [np.rint(uv_s).astype(np.int32)], (10, 14, 20), cv2.LINE_AA)
            cv2.addWeighted(sh_layer, 0.25, frame_rgb, 0.75, 0.0, dst=frame_rgb)

        # Build 4 tall standing 3D chevron blades along the stack axis at z = 1.9..3.45m
        z_bot, z_mid, z_top = 1.95, 2.68, 3.42
        blade_w = 0.36
        blade_tip = 0.56 * point_dir
        depth_off = np.array([0.14 * fwd_dir[0], 0.14 * fwd_dir[1], 0.0], dtype=np.float32)
        R_cam = calib.T_cam_from_ego[:3, :3]
        t_cam = calib.T_cam_from_ego[:3, 3]

        blades = []
        for bi in range(4):
            offset = (bi - 1.5) * 0.92
            bc = sign_xy + offset * point_dir
            # 6-point vertical '>' chevron polygon in 3D space
            front_3d = np.array(
                [
                    [bc[0] - blade_w * point_dir[0], bc[1] - blade_w * point_dir[1], z_top],
                    [bc[0], bc[1], z_top],
                    [bc[0] + blade_tip[0], bc[1] + blade_tip[1], z_mid],
                    [bc[0], bc[1], z_bot],
                    [bc[0] - blade_w * point_dir[0], bc[1] - blade_w * point_dir[1], z_bot],
                    [bc[0] + (blade_tip[0] - blade_w * point_dir[0]), bc[1] + (blade_tip[1] - blade_w * point_dir[1]), z_mid],
                ],
                dtype=np.float32,
            )
            back_3d = front_3d - depth_off[None, :]
            uv_f, z_f, _ = project_points_ego_to_image(front_3d, calib)
            uv_b, z_b, _ = project_points_ego_to_image(back_3d, calib)
            if np.all(z_f > 0.4) and np.all(z_b > 0.4) and np.any((uv_f[:, 0] >= -60) & (uv_f[:, 0] <= w_img + 60) & (uv_f[:, 1] >= -40) & (uv_f[:, 1] <= h_img + 40)):
                cz = float(((front_3d.mean(axis=0) @ R_cam.T) + t_cam)[2])
                blades.append((cz, np.rint(uv_f).astype(np.int32), np.rint(uv_b).astype(np.int32)))

        if not blades:
            return frame_rgb

        # Soft cyan glow aura + crisp backlit white chevron blades
        glow_layer = frame_rgb.copy()
        blades.sort(key=lambda item: item[0], reverse=True)
        for _, p_f, _ in blades:
            cv2.polylines(glow_layer, [p_f], True, base_col, max(4, int(round(w_img / 160.0))), cv2.LINE_AA)
        cv2.addWeighted(glow_layer, 0.35, frame_rgb, 0.65, 0.0, dst=frame_rgb)

        for _, p_f, p_b in blades:
            cv2.fillPoly(frame_rgb, [p_b], rim_col, cv2.LINE_AA)
            cv2.fillPoly(frame_rgb, [p_f], (244, 250, 255), cv2.LINE_AA)
        return frame_rgb

    def render(
        self,
        frame_rgb: np.ndarray,
        waypoints_ego: np.ndarray,
        theta_rad: float,
        steer: float = 0.0,
        brake: float = 0.0,
        target_speed: float = 8.0,
        pitch_deg: float | None = None,
        radius: float | None = None,
        target: tuple[float, float, float] | None = None,
        show_floating_arrows: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Apply deterministic trajectory ribbon + end-of-road chevrons + sculpted 3D Tesla sedan overlay."""
        t0 = time.perf_counter()
        out = frame_rgb.copy()
        calib = orbital_camera_calibration(
            theta_rad=theta_rad,
            radius=self.orbital_radius if radius is None else float(radius),
            pitch_deg=self.orbital_pitch_deg if pitch_deg is None else float(pitch_deg),
            fov_deg=self.orbital_fov_deg,
            width=out.shape[1],
            height=out.shape[0],
            target=self.orbital_target if target is None else target,
        )
        out = self.render_trajectory_ribbon(out, waypoints_ego, calib, brake=brake, target_speed=target_speed)
        if show_floating_arrows:
            out = self.render_floating_route_arrows(out, waypoints_ego, calib, brake=brake, target_speed=target_speed)
        out = self.render_ego_car_3d(out, calib, steer=steer, brake=brake)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms
