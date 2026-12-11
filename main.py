"""三维 SPH 溃坝演示。左键拖动环绕，调试面板或空格、R 键可暂停和重置。"""

import math

import numpy as np
import taichi as ti


# 计算域与邻域网格。格宽取核支撑半径 h，查自身和相邻 26 格即可。
size = (2.0, 1.5, 1.0)   # 水箱尺寸，米，Y 轴向上
h = 0.05                 # 核支撑半径
grid_shape = tuple(math.ceil(length / h) for length in size)
# 每一侧各加一层空格，边界粒子也可以使用同一个 27 格搜索循环。
padded_grid_shape = tuple(n + 2 for n in grid_shape)

dt = 0.01           # 每帧推进的模拟时间，秒
rest_rho = 1000.0   # 静止密度，kg/m³
c = 15.0            # 弱可压缩模型中的声速，m/s
visc = 1.5          # 动力黏度，Pa·s

poly6_coeff = 315 / (64 * math.pi * h**9)
visc_laplacian_coeff = 45 / (math.pi * h**6)
# 每个子步内，声波传播距离最多为核半径的 15%。
substeps = math.ceil(dt * c / (0.15 * h))
substep_dt = dt / substeps

# 在水箱中填充初始水柱。每个方向只放完整的一层粒子。
block_size = (0.5, 1.0, 0.5)  # 水柱尺寸，米
spacing = h / 2               # 初始粒子中心间距，米
if any(not spacing <= length <= limit for length, limit in zip(block_size, size)):
    raise ValueError("水柱各方向至少要容纳一层粒子，并且不能超出水箱")
# 向上修正一位浮点舍入误差，避免整除的尺寸少算一层。
block_shape = tuple(math.floor(math.nextafter(length / spacing, math.inf)) for length in block_size)
n_particles = math.prod(block_shape)
radius = spacing / 2
m = rest_rho * spacing**3


@ti.data_oriented
class Fluid:
    def __init__(self):
        self.x = ti.Vector.field(3, ti.f32, shape=n_particles)
        self.v = ti.Vector.field(3, ti.f32, shape=n_particles)
        self.a = ti.Vector.field(3, ti.f32, shape=n_particles)
        self.rho = ti.field(ti.f32, shape=n_particles)
        self.p = ti.field(ti.f32, shape=n_particles)

        # 每个网格占用 particle_ids 中的连续区间 [begin, end)。
        self.count = ti.field(ti.i32, shape=padded_grid_shape)
        self.begin = ti.field(ti.i32, shape=padded_grid_shape)
        self.end = ti.field(ti.i32, shape=padded_grid_shape)
        self.next_slot = ti.field(ti.i32, shape=())
        self.particle_ids = ti.field(ti.i32, shape=n_particles)
        self.reset()

    @ti.kernel
    def reset(self):
        for x, y, z in ti.ndrange(*block_shape):
            i = (x * block_shape[1] + y) * block_shape[2] + z
            origin = ti.Vector([radius, radius, (size[2] - (block_shape[2] - 1) * spacing) / 2])
            self.x[i] = origin + spacing * ti.Vector([x, y, z])
            self.v[i] = ti.Vector.zero(ti.f32, 3)

    @ti.func
    def cell_of(self, position):
        # 存储下标 0 留给水箱外侧的空格。
        return ti.cast(position / h, ti.i32) + 1

    @ti.kernel
    def build_grid(self):
        self.next_slot[None] = 0
        for cell in ti.grouped(self.count):
            self.count[cell] = 0
        for i in self.x:
            ti.atomic_add(self.count[self.cell_of(self.x[i])], 1)
        for cell in ti.grouped(self.count):
            start = 0
            if self.count[cell] > 0:
                start = ti.atomic_add(self.next_slot[None], self.count[cell])
            self.begin[cell] = start
            self.end[cell] = start
        for i in self.x:
            index = ti.atomic_add(self.end[self.cell_of(self.x[i])], 1)
            self.particle_ids[index] = i

    @ti.kernel
    def compute_density_pressure(self):
        for i in self.x:
            x_i = self.x[i]
            center = self.cell_of(x_i)
            rho_i = 0.0
            for offset in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
                cell = center + offset
                for slot in range(self.begin[cell], self.end[cell]):
                    j = self.particle_ids[slot]
                    r2 = (x_i - self.x[j]).norm_sqr()
                    if r2 < h * h:  # Poly6 密度求和包含粒子自身。
                        rho_i += m * poly6_coeff * (h * h - r2)**3
            self.rho[i] = rho_i
            self.p[i] = c**2 * ti.max(rho_i - rest_rho, 0.0)

    @ti.kernel
    def compute_acceleration(self):
        for i in self.x:
            x_i = self.x[i]
            center = self.cell_of(x_i)
            rho_i = self.rho[i]
            a_i = ti.Vector([0.0, -9.8, 0.0])
            for offset in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
                cell = center + offset
                for slot in range(self.begin[cell], self.end[cell]):
                    j = self.particle_ids[slot]
                    delta = x_i - self.x[j]
                    r2 = delta.norm_sqr()
                    if 1e-12 < r2 < h * h:
                        r = ti.sqrt(r2)
                        rho_j = self.rho[j]
                        
                        # 压力使用密度核 Poly6 的梯度，黏性使用黏性核的拉普拉斯。
                        grad_w = -6 * poly6_coeff * (h * h - r2)**2 * delta
                        p_term = self.p[i] / rho_i**2 + self.p[j] / rho_j**2
                        a_i -= m * p_term * grad_w
                        lap_w = visc_laplacian_coeff * (h - r)
                        a_i += visc * m * lap_w * (self.v[j] - self.v[i]) / (rho_i * rho_j)
                        
            self.a[i] = a_i

    @ti.kernel
    def integrate(self):
        for i in self.x:
            v_i = self.v[i] + substep_dt * self.a[i]
            x_i = self.x[i] + substep_dt * v_i
            for axis in ti.static(range(3)):
                if x_i[axis] < radius:
                    x_i[axis] = radius
                    v_i[axis] = -0.25 * ti.min(v_i[axis], 0.0)
                elif x_i[axis] > size[axis] - radius:
                    x_i[axis] = size[axis] - radius
                    v_i[axis] = -0.25 * ti.max(v_i[axis], 0.0)
            self.x[i] = x_i
            self.v[i] = v_i

    def step(self):
        self.build_grid()
        self.compute_density_pressure()
        self.compute_acceleration()
        self.integrate()


class OrbitCamera:
    def __init__(self):
        self.camera = ti.ui.Camera()
        self.target = tuple(length / 2 for length in size)
        self.distance = 2 * max(size)
        self.yaw = math.radians(30)
        self.pitch = math.radians(20)
        self.pitch_limit = math.radians(85)
        self.last_cursor = None
        self.drag_start_angles = None
        self.camera.lookat(*self.target)
        self.camera.up(0, 1, 0)
        self.camera.fov(40)

    def update(self, window, control_clicked=False):
        # 原生按钮在释放时触发。若这次手势点中了按钮，保留按下时的视角。
        if control_clicked and self.drag_start_angles is not None:
            self.yaw, self.pitch = self.drag_start_angles
        if window.is_pressed(ti.ui.LMB):
            cursor = window.get_cursor_pos()
            if self.last_cursor is None:
                self.drag_start_angles = (self.yaw, self.pitch)
            else:
                dx = cursor[0] - self.last_cursor[0]
                dy = cursor[1] - self.last_cursor[1]
                self.yaw -= dx * math.tau
                self.pitch = max(-self.pitch_limit, min(self.pitch_limit, self.pitch - dy * math.pi))
            self.last_cursor = cursor
        else:
            self.last_cursor = None
            self.drag_start_angles = None

        x, y, z = self.target
        horizontal = self.distance * math.cos(self.pitch)
        self.camera.position(
            x + horizontal * math.sin(self.yaw),
            y + self.distance * math.sin(self.pitch),
            z + horizontal * math.cos(self.yaw),
        )


def line_vertices(points):
    vertices = ti.Vector.field(3, ti.f32, shape=len(points))
    vertices.from_numpy(np.array(points, dtype=np.float32))
    return vertices


def tank_lines():
    width, height, depth = size
    edges = []
    for y in (0, height):
        corners = [(0, y, 0), (width, y, 0), (width, y, depth), (0, y, depth)]
        for k in range(4):
            edges.extend([corners[k], corners[(k + 1) % 4]])
    for x in (0, width):
        for z in (0, depth):
            edges.extend([(x, 0, z), (x, height, z)])
    floor = []
    for x in np.arange(0.2, width, 0.2):
        floor.extend([(x, 0, 0), (x, 0, depth)])
    for z in np.arange(0.2, depth, 0.2):
        floor.extend([(0, 0, z), (width, 0, z)])
    return line_vertices(edges), line_vertices(floor)


def main():
    ti.init(arch=ti.vulkan)
    fluid = Fluid()
    window = ti.ui.Window("3D SPH | LMB drag: orbit | Space: pause | R: reset", (1000, 700), vsync=True)
    canvas = window.get_canvas()
    canvas.set_background_color((0.035, 0.055, 0.085))
    scene = window.get_scene()
    gui = window.get_gui()
    orbit = OrbitCamera()
    edges, floor = tank_lines()
    paused = False
    simulation_frame = 0
    while window.running:
        reset_requested = False
        for event in window.get_events(ti.ui.PRESS):
            if event.key == ti.ui.SPACE:
                paused = not paused
            elif event.key == "r":
                reset_requested = True
            elif event.key == ti.ui.LMB:
                orbit.last_cursor = None
        with gui.sub_window("SPH Debug", 0.02, 0.03, 0.21, 0.20) as panel:
            pause_clicked = panel.button("Resume [Space]###pause" if paused else "Pause [Space]###pause")
            reset_clicked = panel.button("Reset [R]")
            if pause_clicked:
                paused = not paused
            reset_requested = reset_requested or reset_clicked
            if reset_requested:
                fluid.reset()
                simulation_frame = 0
            elif not paused:
                simulation_frame += 1
            panel.text(f"Particles  {n_particles:,}")
            panel.text(f"Time       {simulation_frame * dt:.2f} s")

        orbit.update(window, control_clicked=pause_clicked or reset_clicked)
        if not paused and not reset_requested:
            for _ in range(substeps):
                fluid.step()
        scene.set_camera(orbit.camera)
        scene.ambient_light((0.42, 0.48, 0.56))
        scene.point_light(pos=(1.0, 3.2, 2.0), color=(0.9, 0.94, 1.0))
        scene.lines(floor, width=1, color=(0.16, 0.23, 0.30))
        scene.lines(edges, width=1.6, color=(0.43, 0.55, 0.64))
        scene.particles(fluid.x, radius=radius, color=(0.12, 0.62, 0.90))
        canvas.scene(scene)
        window.show()


if __name__ == "__main__":
    main()

