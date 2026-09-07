import numpy as np
from vispy import app, scene

canvas = scene.SceneCanvas(keys='interactive', show=True, bgcolor='black', size=(800, 600))
view = canvas.central_widget.add_view()
view.camera = 'turntable'
view.camera.distance = 20

scatter = scene.visuals.Markers()
view.add(scatter)

line = scene.visuals.Line(color='white', method='gl')
view.add(line)

floor_verts = np.array([
    [-5, -5, 0],
    [ 5, -5, 0],
    [ 5,  5, 0],
    [-5,  5, 0],
], dtype=np.float32)

floor_faces = np.array([
    [0, 1, 2],
    [0, 2, 3],
])

floor = scene.visuals.Mesh(vertices=floor_verts, faces=floor_faces, color=(0.3, 0.3, 0.3, 0.5))
view.add(floor)

cube = scene.visuals.Box(2, 2, 2, parent = view.scene, color = (0.5, 0.2, 0.2, 1.0))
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
                "pinned": False # r == 0 # and c == 0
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

            # shear — diagonals
            if r < ROWS - 1 and c < COLS - 1:
                L = np.linalg.norm(points[i]["pos"] - points[i + COLS + 1]["pos"])
                constraints.append((i, i + COLS + 1, L))
            if r < ROWS - 1 and c > 0:
                L = np.linalg.norm(points[i]["pos"] - points[i + COLS - 1]["pos"])
                constraints.append((i, i + COLS - 1, L))

    return constraints

constraints = make_constraints(points)

def formConstraint(point1, point2, L):
    delta = point2["pos"] - point1["pos"]
    distance = np.linalg.norm(delta)
    error = distance - L
    correction = (delta / distance) * error * 0.2
    if not point1["pinned"]: point1["pos"] += correction
    if not point2["pinned"]: point2["pos"] -= correction

def cubeCollision(point, center, half_size):
    p = point["pos"]
    c = center
    
    if (abs(p[0] - c[0]) < half_size and 
        abs(p[1] - c[1]) < half_size and 
        abs(p[2] - c[2]) < half_size):
        
        dx = half_size - abs(p[0] - c[0])
        dy = half_size - abs(p[1] - c[1])
        dz = half_size - abs(p[2] - c[2])
        
        if dz <= dx and dz <= dy:
            point["pos"][2] = c[2] + half_size * np.sign(p[2] - c[2])
        elif dx <= dy:
            point["pos"][0] = c[0] + half_size * np.sign(p[0] - c[0])
        else:
            point["pos"][1] = c[1] + half_size * np.sign(p[1] - c[1])

def update(event):
    dt = 1/60
    for point in points:
        if point["pinned"]:
            continue
        DAMPING = 0.95

        newPos = point["pos"] + (point["pos"] - point["prevPos"]) * DAMPING + point["acc"] * dt**2
        if newPos[2] < 0:
            old_z = point["pos"][2]
            old_prev_z = point["prevPos"][2]
            newPos[2] = 0
            point["prevPos"] = point["pos"].copy()
            point["prevPos"][2] = 0.2 * (old_z - old_prev_z)
        else:
            point["prevPos"] = point["pos"].copy()
        point["pos"] = newPos

    for n in range(5):
        for (i, j, L) in constraints:
            formConstraint(points[i], points[j], L)
    
    for point in points:
        cubeCollision(point, np.array([0.0, 0.0, 1.5]), 1.0)
        
    positions = np.array([p["pos"] for p in points])
    scatter.set_data(positions, face_color='white', size=10)
    line.set_data(pos=positions, connect=connections)


timer = app.Timer(interval=1/60, connect=update, start=True)
app.run()