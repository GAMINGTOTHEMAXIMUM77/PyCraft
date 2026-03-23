"""Vector math utilities using numpy."""
import numpy as np
import math

def normalize(v):
    """Normalize a vector."""
    n = np.linalg.norm(v)
    if n < 1e-10:
        return v
    return v / n

def look_at(eye, target, up):
    """Create a look-at view matrix."""
    f = normalize(target - eye)
    s = normalize(np.cross(f, up))
    u = np.cross(s, f)
    
    result = np.eye(4, dtype=np.float32)
    result[0, 0:3] = s
    result[1, 0:3] = u
    result[2, 0:3] = -f
    result[0, 3] = -np.dot(s, eye)
    result[1, 3] = -np.dot(u, eye)
    result[2, 3] = np.dot(f, eye)
    return result

def perspective(fov_rad, aspect, near, far):
    """Create a perspective projection matrix (wgpu/WebGPU clip space: y up, z 0..1)."""
    f = 1.0 / math.tan(fov_rad / 2.0)
    result = np.zeros((4, 4), dtype=np.float32)
    result[0, 0] = f / aspect
    result[1, 1] = f  # wgpu (WebGPU) handles Vulkan Y-flip internally; no manual flip needed
    result[2, 2] = far / (near - far)
    result[2, 3] = (near * far) / (near - far)
    result[3, 2] = -1.0
    return result

def ray_block_intersect(origin, direction, max_dist=8.0):
    """DDA raycasting through voxel grid. Returns list of (ix, iy, iz, face_normal)."""
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
    
    # Current voxel
    ix = math.floor(ox)
    iy = math.floor(oy)
    iz = math.floor(oz)
    
    # Step direction
    step_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
    step_y = 1 if dy > 0 else (-1 if dy < 0 else 0)
    step_z = 1 if dz > 0 else (-1 if dz < 0 else 0)
    
    # tMax: distance to next voxel boundary
    if dx != 0:
        t_max_x = ((ix + (1 if dx > 0 else 0)) - ox) / dx
        t_delta_x = abs(1.0 / dx)
    else:
        t_max_x = float('inf')
        t_delta_x = float('inf')
    
    if dy != 0:
        t_max_y = ((iy + (1 if dy > 0 else 0)) - oy) / dy
        t_delta_y = abs(1.0 / dy)
    else:
        t_max_y = float('inf')
        t_delta_y = float('inf')
    
    if dz != 0:
        t_max_z = ((iz + (1 if dz > 0 else 0)) - oz) / dz
        t_delta_z = abs(1.0 / dz)
    else:
        t_max_z = float('inf')
        t_delta_z = float('inf')
    
    results = []
    t = 0.0
    face = np.array([0, 0, 0], dtype=np.int32)
    
    for _ in range(int(max_dist / 0.5) + 200):
        results.append((ix, iy, iz, face.copy()))
        
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                t = t_max_x
                ix += step_x
                t_max_x += t_delta_x
                face = np.array([-step_x, 0, 0], dtype=np.int32)
            else:
                t = t_max_z
                iz += step_z
                t_max_z += t_delta_z
                face = np.array([0, 0, -step_z], dtype=np.int32)
        else:
            if t_max_y < t_max_z:
                t = t_max_y
                iy += step_y
                t_max_y += t_delta_y
                face = np.array([0, -step_y, 0], dtype=np.int32)
            else:
                t = t_max_z
                iz += step_z
                t_max_z += t_delta_z
                face = np.array([0, 0, -step_z], dtype=np.int32)
        
        if t > max_dist:
            break
    
    return results
