import numpy as np

def rot2d(theta: float) -> np.ndarray:
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)

def FK_2d(
    theta1: float,
    theta2: float,
    l1: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray]:
    p0 = np.array([0, 0], dtype=float)
    p1 = p0 + rot2d(theta1) @ np.array([l1, 0], dtype=float)
    p2 = p1 + rot2d(theta1 + theta2) @ np.array([l2, 0], dtype=float)
    return (p1, p2)

def IK_2d(
    x: float,
    y: float,
    l1: float,
    l2: float,
    elbow_down: bool = True,
) -> tuple[float, float]:
    err = 1e-9
    if not (l1 - l2)**2 - err <= (x**2 + y**2) <= (l1 + l2)**2 + err:
        raise ValueError("Out of range")
    
    cos_t2 = (x**2 + y**2 - l1**2 - l2**2) / (2 * l1 * l2)
    cos_t2 = float(max(-1.0, min(cos_t2, 1.0)))
    sin_t2_sq = max(0.0, 1.0 - cos_t2**2)
    sin_t2 = np.sqrt(sin_t2_sq) if elbow_down else -np.sqrt(sin_t2_sq)
    
    theta2 = float(np.arctan2(sin_t2, cos_t2))
    theta1 = float(np.arctan2(y, x) - np.arctan2(l2 * np.sin(theta2), l1 + l2 * np.cos(theta2)))
    return (theta1, theta2)