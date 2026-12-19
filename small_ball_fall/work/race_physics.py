from pathlib import Path
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime_deps"))

import numpy as np
import pymunk


WORLD_WIDTH = 720
LEFT, RIGHT = 36, 684
BALL_RADIUS = 21
PHYSICS_FPS = 360
LEADER_TOLERANCE = 0.5
CHAMBER_HEIGHT = 1080
CHAMBER_NAMES = ["双环脱困", "逆流投篮", "错位齿轮", "移动针眼", "火山投球", "回旋跳台", "三层锁孔", "最后一跃"]
CHAMBER_HINTS = ["穿过两道反向旋转的缺口", "被拨杆抛起，越过右侧高台", "找准齿轮之间的落点", "追上移动中的窄出口",
                 "跳过中央高墙，落入火山口", "从回流盆跳入左侧出口", "连续对准三层移动缺口", "越过高台，穿过终点窄口"]
FINISH_Y = len(CHAMBER_NAMES)*CHAMBER_HEIGHT - 30


def mechanism_pose(item, time):
    kind = item["motion"]
    if kind == "rotate":
        return (item["x"], item["y"]), item["phase"] + item["omega"]*time
    if kind == "slide":
        return (item["x"] + item["amplitude"]*math.sin(item["omega"]*time+item["phase"]), item["y"]), 0.0
    raise ValueError(f"未知运动类型：{kind}")


class Race:
    def __init__(self, count=12, seed=20261217):
        self.count, self.seed = count, seed
        self.rng = np.random.default_rng(seed)
        self.space = pymunk.Space()
        self.space.gravity = (0, 850)
        self.space.damping = 0.998
        self.space.iterations = 24
        self.space.collision_slop = 0.08
        self.obstacles = []
        self.mechanisms = []
        self.bodies = []
        self.time = 0.0
        self.chambers = [{"index": i, "name": name, "hint": CHAMBER_HINTS[i],
                          "top": i*CHAMBER_HEIGHT, "bottom": (i+1)*CHAMBER_HEIGHT}
                         for i, name in enumerate(CHAMBER_NAMES)]
        self._line((LEFT, -200), (LEFT, FINISH_Y+700), 11, visible=False)
        self._line((RIGHT, -200), (RIGHT, FINISH_Y+700), 11, visible=False)
        self._build_course()
        for index in range(count):
            body = pymunk.Body(1, pymunk.moment_for_circle(1, 0, BALL_RADIUS))
            body.position = (255 + index%4*70, 334 + index//4*48 + self.rng.uniform(-3, 3))
            body.velocity = (self.rng.uniform(-28, 28), self.rng.uniform(-4, 4))
            shape = pymunk.Circle(body, BALL_RADIUS)
            shape.elasticity = 0.76
            shape.friction = 0.42
            self.space.add(body, shape)
            self.bodies.append(body)

    def _line(self, a, b, width=8, elasticity=0.65, visible=True, accent=False):
        shape = pymunk.Segment(self.space.static_body, a, b, width)
        shape.elasticity, shape.friction = elasticity, 0.22
        self.space.add(shape)
        if visible:
            self.obstacles.append({"kind": "line", "a": a, "b": b, "y": (a[1]+b[1])/2,
                                   "width": width, "accent": accent})
        return shape

    def _path(self, points, width=8, elasticity=0.65, radius=48, accent=False):
        points = np.asarray(points,dtype=np.float64)
        smooth = [points[0]]
        for previous,corner,following in zip(points,points[1:],points[2:]):
            incoming,outgoing = corner-previous,following-corner
            before,after = np.linalg.norm(incoming),np.linalg.norm(outgoing)
            incoming,outgoing = incoming/before,outgoing/after
            turn = math.atan2(np.cross(incoming,outgoing),np.dot(incoming,outgoing))
            if abs(turn) < 1e-5:
                smooth.append(corner)
                continue
            tangent = math.tan(abs(turn)/2)
            cut = min(radius*tangent,before*.4,after*.4)
            effective_radius = cut/tangent
            start = corner-incoming*cut
            normal = np.array((-incoming[1],incoming[0]))*math.copysign(1,turn)
            center = start+normal*effective_radius
            angle = math.atan2(*(start-center)[::-1])
            steps = max(4,math.ceil(abs(turn)*effective_radius/5))
            smooth.extend(center+effective_radius*np.array((math.cos(a),math.sin(a)))
                          for a in np.linspace(angle,angle+turn,steps+1))
        smooth.append(points[-1])
        smooth = [tuple(point) for point in smooth]
        for index,(a,b) in enumerate(zip(smooth,smooth[1:])):
            shape = self._line(a,b,width,elasticity,accent=accent)
            previous = smooth[index-1] if index else a
            following = smooth[index+2] if index+2 < len(smooth) else b
            shape.set_neighbors(previous,following)

    def _motor(self, x, y, segments, omega, phase=0, motion="rotate", amplitude=0, style="paddle"):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        item = {"kind": "motor", "x": x, "y": y, "segments": segments, "omega": omega,
                "phase": phase, "motion": motion, "amplitude": amplitude, "style": style}
        body.position, body.angle = mechanism_pose(item, 0)
        self.space.add(body)
        shapes = []
        for a, b, width in segments:
            shape = pymunk.Segment(body, a, b, width)
            shape.elasticity = 0.78
            shape.friction = 0.65 if motion == "rotate" else 0.05
            self.space.add(shape)
            shapes.append(shape)
        if style in ("ring","gear"):
            outline_count = len(segments) if style == "ring" else len(segments)-12
            for index in range(outline_count):
                a,b,_ = segments[index]
                previous = segments[index-1][0] if index else (
                    segments[outline_count-1][0] if style == "gear" else a)
                following = segments[index+1][1] if index+1 < outline_count else (
                    segments[0][1] if style == "gear" else b)
                shapes[index].set_neighbors(previous,following)
        self.mechanisms.append((body, item))
        self.obstacles.append(item)

    def _ring(self, x, y, radius, gap, omega, phase):
        angles = np.linspace(gap/2,math.tau-gap/2,128)
        points = [(radius*math.cos(a), radius*math.sin(a)) for a in angles]
        self._motor(x, y, [(a, b, 7) for a, b in zip(points, points[1:])], omega, phase, style="ring")

    def _paddle(self, x, y, radius, omega, phase=0, arms=3):
        segments = []
        for index in range(arms):
            angle = index*math.tau/arms
            end = (radius*math.cos(angle), radius*math.sin(angle))
            segments.append(((0, 0), end, 10))
        self._motor(x, y, segments, omega, phase, style="paddle")

    def _gear(self, x, y, radius, omega, phase):
        points = []
        for index in range(96):
            angle = index*math.tau/96
            distance = radius*(.84+.16*math.cos(6*angle))
            points.append((distance*math.cos(angle), distance*math.sin(angle)))
        segments = [(a, b, 8) for a, b in zip(points, points[1:]+points[:1])]
        # 齿轮内部填充短辐条，球体不能从轮心穿过。
        segments.extend([((0, 0), (radius*.63*math.cos(a), radius*.63*math.sin(a)), 12)
                         for a in np.linspace(0, math.tau, 12, endpoint=False)])
        self._motor(x, y, segments, omega, phase, style="gear")

    def _exit_floor(self, y, x, gap=98):
        self._line((LEFT, y-80), (x-gap/2, y), 10)
        self._line((RIGHT, y-80), (x+gap/2, y), 10)
        self.obstacles.append({"kind": "target", "x": x, "y": y+22, "radius": gap/2})

    def _basket_room(self, top, left_exit=False, final=False):
        # 高出口配合回流盆与持续转动拨杆，落空的小球沿斜面回到搅动区。
        mirror = lambda x: WORLD_WIDTH-x if left_exit else x
        points = [(LEFT, top+420), (95, top+700), (200, top+860), (330, top+890), (470, top+840), (565, top+720)]
        self._path([(mirror(x), y) for x, y in points], width=10)
        exit_start = 500 if final else (500 if left_exit else 530)
        exit_end = exit_start + (120 if final else 144)
        self._line((mirror(565), top+100), (mirror(565), top+exit_start), 10)
        self._line((mirror(565), top+exit_end), (mirror(565), top+720), 10)
        self._path([(mirror(565),top+exit_end),(mirror(610),top+exit_end+85),
                    (mirror(610),top+900)],8,radius=34,accent=True)
        self._line((mirror(565), top+100), (mirror(RIGHT), top+25), 10)
        self._line((mirror(RIGHT), top+150), (mirror(LEFT+110), top+330), 9)
        self._line((mirror(180), top+330), (mirror(180), top+670), 9)
        speed = 3.15 if final else 3.0
        self._paddle(mirror(320), top+718, 153, -speed if left_exit else speed, phase=0.4, arms=3)
        self.obstacles.append({"kind": "target", "x": mirror(565), "y": top+(exit_start+exit_end)/2, "radius": (exit_end-exit_start)/2})
        self._exit_floor(top+1000, mirror(635), 100)

    def _build_course(self):
        self._ring(360, 425, 173, 0.60, 0.37, -math.pi/2)
        self._ring(360, 425, 253, 0.42, -0.25, -math.pi/2+1.8)
        self._exit_floor(990, 615)
        self._basket_room(CHAMBER_HEIGHT)
        top = 2*CHAMBER_HEIGHT
        self._path([(RIGHT, top+60), (430, top+140), (LEFT+130, top+180)], 8)
        for row in range(3):
            y = top+330+row*235
            for col in range(2):
                x = 198+col*324+(24 if row%2 else 0)
                self._gear(x, y, 108, (1.2+row*.18)*(-1 if col else 1), row*.7+col*.3)
        self._exit_floor(top+1000, 110, 98)
        top = 3*CHAMBER_HEIGHT
        self._paddle(350, top+340, 145, 1.35, arms=4)
        for row, amplitude in enumerate([205, 190]):
            y = top+590+row*300
            segments = [((-1000, 0), (-52, 0), 9), ((52, 0), (1000, 0), 9)]
            self._motor(360, y, segments, 0.74+row*.19, row*2.3, "slide", amplitude, "slot")
        top = 4*CHAMBER_HEIGHT
        self._path([(LEFT, top+450), (120, top+760), (225, top+930), (312, top+850)], 10)
        self._path([(RIGHT, top+450), (600, top+760), (495, top+930), (408, top+850)], 10)
        self._line((312, top+660), (312, top+1030), 8, accent=True)
        self._line((408, top+660), (408, top+1030), 8, accent=True)
        self._paddle(205, top+765, 130, 2.9, .2, arms=3)
        self._paddle(515, top+765, 130, -2.9, 1.3, arms=3)
        self.obstacles.append({"kind": "target", "x": 360, "y": top+660, "radius": 40})
        self._basket_room(5*CHAMBER_HEIGHT, left_exit=True)
        top = 6*CHAMBER_HEIGHT
        for row in range(3):
            y = top+250+row*285
            segments = [((-1000, 0), (-54, 0), 10), ((54, 0), (1000, 0), 10)]
            self._motor(360, y, segments, .62+row*.17, row*1.9, "slide", 210-row*12, "slot")
            if row < 2:
                self._paddle(360, y+130, 86, (-1)**row*2.1, row*.8, arms=3)
        self._basket_room(7*CHAMBER_HEIGHT, final=True)
        self._line((LEFT, FINISH_Y+240), (RIGHT, FINISH_Y+240), 12)

    def step(self):
        dt = 1/PHYSICS_FPS
        for body, item in self.mechanisms:
            body.position, body.angle = mechanism_pose(item, self.time)
            if item["motion"] == "rotate":
                body.angular_velocity = item["omega"]
                body.velocity = (0, 0)
            else:
                body.velocity = (item["amplitude"]*item["omega"]*math.cos(item["omega"]*self.time+item["phase"]), 0)
        self.space.step(dt)
        self.time += dt


def select_leader(positions, previous):
    values = positions[:, 1]
    best = int(np.argmax(values))
    return previous if values[best]-values[previous] <= LEADER_TOLERANCE else best


def rank_balls(positions, leader):
    values = positions[:, 1].copy()
    values[np.abs(values-values[leader]) <= LEADER_TOLERANCE] = values[leader]
    indices = np.arange(len(values))
    return np.lexsort((indices, indices != leader, -values))


def simulate(max_duration=600, fps=90, count=12, seed=20261217):
    if PHYSICS_FPS % fps:
        raise ValueError("输出帧率必须整除360 Hz物理频率")
    race = Race(count, seed)
    records, leader_records, camera_records = [], [], []
    leader, camera_y, view_chamber = 0, 0.0, 0
    arrival = None
    chamber_times = [None]*len(CHAMBER_NAMES)
    chamber_times[0] = 0.0
    for frame in range(round(max_duration*fps)):
        if frame and arrival is None:
            for _ in range(PHYSICS_FPS//fps):
                race.step()
        state = np.array([(body.position.x, body.position.y, body.velocity.x, body.velocity.y)
                          for body in race.bodies], dtype=np.float32)
        if not np.isfinite(state).all():
            raise RuntimeError("物理状态出现无效数值")
        if (state[:, 0] < LEFT-8).any() or (state[:, 0] > RIGHT+8).any():
            raise RuntimeError(f"小球越过赛道边界：{frame/fps:.3f}秒，{state.tolist()}")
        leader = select_leader(state, leader)
        chamber = min(len(CHAMBER_NAMES)-1, max(0, int(state[leader, 1]//CHAMBER_HEIGHT)))
        if chamber_times[chamber] is None:
            chamber_times[chamber] = frame/fps
        # 镜头显示完整当前机关，上下转场只跟随真实世界坐标。
        view_chamber = max(view_chamber,chamber)
        target_camera = max(0, view_chamber*CHAMBER_HEIGHT-25)
        if arrival is None:
            camera_y += (target_camera-camera_y)*(1-math.exp(-4/fps))
        records.append(state)
        leader_records.append(leader)
        camera_records.append(camera_y)
        if arrival is None and state[leader, 1] >= FINISH_Y:
            arrival = {"frame": frame, "time": frame/fps, "winner": leader}
            print(f"真实完赛：{frame/fps:.2f}秒，冠军{leader+1}", flush=True)
        if arrival is not None and frame-arrival["frame"] >= round(fps*4):
            break
        if frame % (fps*30) == 0:
            print(f"物理 {frame/fps:.0f}秒，机关{chamber+1}，领先深度{state[leader,1]:.0f}", flush=True)
    states = np.asarray(records)
    leaders = np.asarray(leader_records, dtype=np.int16)
    camera = np.asarray(camera_records, dtype=np.float32)
    frames = len(leaders)
    switches = np.flatnonzero(np.r_[True, leaders[1:] != leaders[:-1]])
    events = [{"frame": int(frame), "time": float(frame/fps), "leader": int(leaders[frame])} for frame in switches]
    seconds = np.bincount(leaders, minlength=count)/fps
    metrics = {"duration": frames/fps, "fps": fps, "frames": frames, "seed": seed,
               "switches": len(events)-1, "leaders_heard": int(np.count_nonzero(seconds)),
               "leader_seconds": seconds.tolist(), "depth": states[-1,:,1].tolist(),
               "final_order": rank_balls(states[-1], leader).tolist(), "finish": arrival,
               "chamber_first_arrival": chamber_times}
    return race, states, leaders, camera, events, metrics
