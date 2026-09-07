import numpy as np
from vispy import app, scene

canvas = scene.SceneCanvas(keys='interactive', show=True, bgcolor='black', size=(800, 600))
view = canvas.central_widget.add_view()
view.camera = 'turntable'
view.camera.distance = 20

line = scene.visuals.Line(color='white', method='gl')
view.add(line)

floor_verts = np.array([
    [-5, -5, 0], [ 5, -5, 0], [ 5,  5, 0], [-5,  5, 0],
], dtype=np.float32)
floor_faces = np.array([[0, 1, 2], [0, 2, 3]])
floor = scene.visuals.Mesh(vertices=floor_verts, faces=floor_faces, color=(0.3, 0.3, 0.3, 0.5))
view.add(floor)

cube = scene.visuals.Box(2, 2, 2, parent=view.scene, color=(0.5, 0.2, 0.2, 1.0))
cube.transform = scene.transforms.STTransform(translate=(0, 0, 1.5))

ROWS, COLS = 25, 25

def make_grid():
    points = []
    for r in range(ROWS):
        for c in range(COLS):
            points.append({
                "pos":     np.array([float(c/5 - 2.5), float(r/5 - 2.5), 7.0]),
                "prevPos": np.array([float(c/5 - 2.5), float(r/5 - 2.5), 7.0]),
                "acc":     np.array([0.0, 0.0, -9.8]),
                "pinned":  False
            })
    return points

points = make_grid()

def get_line_connections():
    connections = []
    for r in range(ROWS):
        for c in range(COLS):
            i = r * COLS + c
            if c < COLS - 1:
                connections.append([i, i + 1])
            if r < ROWS - 1:
                connections.append([i, i + COLS])
    return np.array(connections)

connections = get_line_connections()

def make_constraints(points):
    constraints = []
    for r in range(ROWS):
        for c in range(COLS):
            i = r * COLS + c
            if c < COLS - 1:
                L = np.linalg.norm(points[i]["pos"] - points[i + 1]["pos"])
                constraints.append((i, i + 1, L))
            if r < ROWS - 1:
                L = np.linalg.norm(points[i]["pos"] - points[i + COLS]["pos"])
                constraints.append((i, i + COLS, L))
            if c < COLS - 2:
                L = np.linalg.norm(points[i]["pos"] - points[i + 2]["pos"])
                constraints.append((i, i + 2, L))
            if r < ROWS - 2:
                L = np.linalg.norm(points[i]["pos"] - points[i + COLS * 2]["pos"])
                constraints.append((i, i + COLS * 2, L))
    return constraints

constraints = make_constraints(points)

def make_bend_constraints(points):
    bends = []
    for r in range(ROWS - 1):
        for c in range(COLS - 1):
            i  = r * COLS + c
            p1 = i
            p2 = i + 1
            p3 = i + COLS
            p4 = i + COLS + 1

            a = points[p1]["pos"]
            b = points[p2]["pos"]
            c_ = points[p3]["pos"]
            d = points[p4]["pos"]

            n1 = np.cross(b - a, c_ - a)
            n2 = np.cross(b - a, d - a)
            n1l = np.linalg.norm(n1)
            n2l = np.linalg.norm(n2)
            if n1l < 1e-10 or n2l < 1e-10:
                continue
            n1 = n1 / n1l
            n2 = n2 / n2l
            dot = np.clip(np.dot(n1, n2), -1, 1)
            angle0 = np.arccos(dot)
            bends.append((p1, p2, p3, p4, angle0))
    return bends

bend_constraints = make_bend_constraints(points)

def formConstraint(point1, point2, L):
    delta = point2["pos"] - point1["pos"]
    distance = np.linalg.norm(delta)
    if distance == 0:
        return
    error = distance - L
    correction = (delta / distance) * error * 0.5
    if not point1["pinned"]: point1["pos"] += correction
    if not point2["pinned"]: point2["pos"] -= correction

def apply_bend(pts, i1, i2, i3, i4, angle0):
    p1 = pts[i1]["pos"].copy()
    p2 = pts[i2]["pos"].copy()
    p3 = pts[i3]["pos"].copy()
    p4 = pts[i4]["pos"].copy()

    n1 = np.cross(p2 - p1, p3 - p1)
    n2 = np.cross(p2 - p1, p4 - p1)
    n1l = np.linalg.norm(n1)
    n2l = np.linalg.norm(n2)
    if n1l < 1e-10 or n2l < 1e-10:
        return

    n1 = n1 / n1l
    n2 = n2 / n2l
    d = np.clip(np.dot(n1, n2), -1, 1)
    angle = np.arccos(d)

    if abs(angle - angle0) < 1e-6:
        return

    q3 = (np.cross(p2, n2) + np.cross(n1, p2) * d) / n1l
    q4 = (np.cross(p2, n1) + np.cross(n2, p2) * d) / n2l
    q2 = -(np.cross(p3, n2) + np.cross(n1, p3) * d) / n1l \
         -(np.cross(p4, n1) + np.cross(n2, p4) * d) / n2l
    q1 = -q2 - q3 - q4

    denom = sum(np.dot(q, q) for q in [q1, q2, q3, q4])
    if denom < 1e-10:
        return

    factor = np.sqrt(max(1 - d**2, 1e-10))
    scale = (angle - angle0) / (factor * denom) * 0.5

    if not pts[i1]["pinned"]: pts[i1]["pos"] += scale * q1
    if not pts[i2]["pinned"]: pts[i2]["pos"] += scale * q2
    if not pts[i3]["pinned"]: pts[i3]["pos"] += scale * q3
    if not pts[i4]["pinned"]: pts[i4]["pos"] += scale * q4

def cubeCollision(point, center, half_size):
    p = point["pos"]
    c = center
    if (abs(p[0]-c[0]) < half_size and
        abs(p[1]-c[1]) < half_size and
        abs(p[2]-c[2]) < half_size):
        dx = half_size - abs(p[0]-c[0])
        dy = half_size - abs(p[1]-c[1])
        dz = half_size - abs(p[2]-c[2])
        if dz <= dx and dz <= dy:
            point["pos"][2] = c[2] + half_size * np.sign(p[2]-c[2])
        elif dx <= dy:
            point["pos"][0] = c[0] + half_size * np.sign(p[0]-c[0])
        else:
            point["pos"][1] = c[1] + half_size * np.sign(p[1]-c[1])

def update(event):
    dt = 1/60
    for point in points:
        if point["pinned"]:
            continue
        newPos = 2 * point["pos"] - point["prevPos"] + point["acc"] * dt**2
        if newPos[2] < 0:
            old_z = point["pos"][2]
            old_prev_z = point["prevPos"][2]
            newPos[2] = 0
            point["prevPos"] = point["pos"].copy()
            point["prevPos"][2] = 0.2 * (old_z - old_prev_z)
        else:
            point["prevPos"] = point["pos"].copy()
        point["pos"] = newPos

    for _ in range(10):
        for (i, j, L) in constraints:
            formConstraint(points[i], points[j], L)
        for (i1, i2, i3, i4, angle0) in bend_constraints:
            apply_bend(points, i1, i2, i3, i4, angle0)

    for point in points:
        cubeCollision(point, np.array([0.0, 0.0, 1.5]), 1.0)

    positions = np.array([p["pos"] for p in points])
    line.set_data(pos=positions, connect=connections)

timer = app.Timer(interval=1/60, connect=update, start=True)
app.run()