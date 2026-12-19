from pathlib import Path
from functools import lru_cache
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import gaussian_filter1d

from race_physics import BALL_RADIUS, FINISH_Y, LEFT, RIGHT, mechanism_pose


WIDTH, HEIGHT = 720, 1280
SCALE = 2
OUTPUT_WIDTH, OUTPUT_HEIGHT = WIDTH*SCALE, HEIGHT*SCALE
TOP, BOTTOM = 0, 1280
FONT_PATH = "C:/Windows/Fonts/msyhbd.ttc"
INK = (66, 56, 72)
MUTED = (135, 117, 136)
PANEL = (255, 251, 245)
ACCENT = (186, 113, 98)
COLORS = [(209, 120, 109), (204, 167, 85), (164, 126, 189), (112, 165, 135),
          (126, 146, 187), (139, 163, 128), (185, 136, 179), (192, 133, 151),
          (103, 159, 157), (174, 142, 114), (152, 162, 102), (191, 148, 115),
          (154, 139, 174), (171, 154, 139)]


def bgr(color):
    return tuple(reversed(color))


def smooth_camera(states, leaders, camera, fps, finish_frame):
    # 同时提前缓入关卡，并将反弹中的领先者保留在画面内。
    leader_y = states[np.arange(len(leaders)), leaders, 1]
    desired = np.maximum(0, np.clip(camera, leader_y-920, leader_y-160))
    result = gaussian_filter1d(desired.astype(np.float64), .32*fps, mode="nearest")
    result[finish_frame:] = result[finish_frame]
    return result


@lru_cache(maxsize=2048)
def text_sprite(value, size=24, color=INK, stroke=0):
    size, stroke = size*SCALE, stroke*SCALE
    font = ImageFont.truetype(FONT_PATH, size)
    box = font.getbbox(value)
    image = Image.new("RGBA", (max(1, box[2]-box[0]+12*SCALE), size+18*SCALE), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((6*SCALE-box[0], 3*SCALE-box[1]), value, font=font,
                              fill=(*color, 255), stroke_width=stroke, stroke_fill=(*PANEL, 255))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGBA2BGRA)


def blit(frame, sprite, x, y):
    x, y = int(round(x*SCALE)), int(round(y*SCALE))
    h, w = sprite.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(OUTPUT_WIDTH, x+w), min(OUTPUT_HEIGHT, y+h)
    if x0 >= x1 or y0 >= y1:
        return
    piece = sprite[y0-y:y1-y, x0-x:x1-x]
    alpha = piece[:,:,3:4].astype(np.float32)/255
    region = frame[y0:y1,x0:x1]
    region[:] = region*(1-alpha)+piece[:,:,:3]*alpha


def text(frame, value, x, y, size=24, color=INK, stroke=0, center=False, max_width=None):
    sprite = text_sprite(value, size, color, stroke)
    if max_width is not None and sprite.shape[1] > max_width*SCALE:
        size = max(11, math.floor(size*max_width*SCALE/sprite.shape[1]))
        sprite = text_sprite(value, size, color, stroke)
    blit(frame, sprite, x-sprite.shape[1]/(2*SCALE) if center else x, y)


def scaled(point):
    return int(round(point[0]*SCALE)), int(round(point[1]*SCALE))


def line(frame, a, b, color, width):
    points = [tuple(int(round(v*SCALE*16)) for v in p) for p in (a,b)]
    cv2.line(frame, *points, color, max(1, round(width*SCALE)), cv2.LINE_AA, shift=4)


def circle(frame, center, radius, color, width=-1):
    point = tuple(int(round(v*SCALE*16)) for v in center)
    cv2.circle(frame, point, max(1, round(radius*SCALE*16)), color,
               width if width < 0 else max(1, round(width*SCALE)), cv2.LINE_AA, shift=4)


def rectangle(frame, a, b, color):
    cv2.rectangle(frame, scaled(a), scaled(b), color, -1)


def rounded_rectangle(frame, a, b, color, radius=14):
    x0,y0 = scaled(a)
    x1,y1 = scaled(b)
    r = max(1,min(round(radius*SCALE),(x1-x0)//2,(y1-y0)//2))
    cv2.rectangle(frame,(x0+r,y0),(x1-r,y1),color,-1)
    cv2.rectangle(frame,(x0,y0+r),(x1,y1-r),color,-1)
    for x,y in ((x0+r,y0+r),(x1-r,y0+r),(x0+r,y1-r),(x1-r,y1-r)):
        cv2.circle(frame,(x,y),r,color,-1,cv2.LINE_AA)


class Renderer:
    def __init__(self, race, tracks, metrics, fps=90):
        self.race, self.tracks, self.metrics, self.fps = race, tracks, metrics, fps
        self.root = Path(__file__).resolve().parents[1]
        self.arrival = metrics["finish"]
        self.background = self._background()
        self.covers = [self._cover(track, index) for index, track in enumerate(tracks)]

    def _background(self):
        y,x = np.mgrid[0:OUTPUT_HEIGHT,0:OUTPUT_WIDTH].astype(np.float32)
        x,y = x/OUTPUT_WIDTH,y/OUTPUT_HEIGHT
        lavender = np.exp(-((x-.10)**2/.32+(y-.24)**2/.22))
        peach = np.exp(-((x-.97)**2/.32+(y-.87)**2/.24))
        base = np.zeros((OUTPUT_HEIGHT,OUTPUT_WIDTH,3),dtype=np.float32)
        base[:] = (236,228,223)
        base += lavender[:,:,None]*np.array((-6,-7,8),dtype=np.float32)
        base += peach[:,:,None]*np.array((3,-9,-10),dtype=np.float32)
        frame = cv2.cvtColor(np.uint8(np.clip(base,0,255)),cv2.COLOR_RGB2BGR)
        rounded_rectangle(frame,(LEFT-3,TOP+4),(RIGHT+3,BOTTOM+5),bgr((206,193,197)),27)
        rounded_rectangle(frame,(LEFT-1,TOP-1),(RIGHT+1,BOTTOM+1),bgr((255,252,248)),26)
        arena = np.zeros_like(base)
        arena[:] = (250,247,239)
        arena += lavender[:,:,None]*np.array((-12,-14,0),dtype=np.float32)
        arena += peach[:,:,None]*np.array((3,-11,-15),dtype=np.float32)
        arena -= y[:,:,None]*np.array((1,2,3),dtype=np.float32)
        # 固定细微颗粒减轻渐变编码后的色带。
        grain = np.random.RandomState(261214).normal(0,.32,(OUTPUT_HEIGHT,OUTPUT_WIDTH,1))
        arena = cv2.cvtColor(np.uint8(np.clip(arena+grain,0,255)),cv2.COLOR_RGB2BGR)
        mask = np.zeros((OUTPUT_HEIGHT,OUTPUT_WIDTH),dtype=np.uint8)
        rounded_rectangle(mask,(LEFT+2,TOP+2),(RIGHT-2,BOTTOM-2),255,24)
        cv2.copyTo(arena,mask,frame)
        self.outside_mask = cv2.bitwise_not(mask)
        return frame

    def _cover(self, track, index):
        size = 58*SCALE
        image = Image.open(self.root/track["cover_path"]).convert("RGB")
        image = ImageOps.fit(image,(2*BALL_RADIUS*SCALE,2*BALL_RADIUS*SCALE),Image.Resampling.LANCZOS)
        yy,xx = np.mgrid[0:size,0:size]/SCALE
        shadow = np.zeros((size,size,4),dtype=np.uint8)
        shadow[:,:,:3] = (75,52,77)
        shadow[:,:,3] = np.uint8(65*np.exp(-((xx-29)**2+(yy-32)**2)/(2*13**2)))
        canvas = Image.fromarray(shadow,"RGBA")
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).ellipse((0, 0, image.width-1, image.height-1), fill=255)
        canvas.paste(image,(8*SCALE,8*SCALE),mask)
        sprite = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGBA2BGRA)
        circle(sprite,(29,29),BALL_RADIUS+.9,(*bgr(COLORS[index]),255),1.5)
        circle(sprite,(29,29),BALL_RADIUS-.7,(248,250,255,210),.7)
        shine = np.zeros_like(sprite)
        cv2.ellipse(shine,scaled((29,29)),scaled((17.5,17.5)),0,205,285,(255,255,255,100),
                    max(1,round(1.2*SCALE)),cv2.LINE_AA)
        alpha = shine[:,:,3:4].astype(np.float32)/255
        sprite[:,:,:3] = sprite[:,:,:3]*(1-alpha)+shine[:,:,:3]*alpha
        return sprite

    def point(self, x, y, camera, zoom=1, origin=(0, TOP)):
        return origin[0]+x*zoom, origin[1]+(y-camera)*zoom

    def terrain(self, frame, camera, time, zoom=1, origin=(0, TOP), viewport=BOTTOM-TOP):
        project = lambda x, y: self.point(x, y, camera, zoom, origin)
        segments, decorations, targets = [],[],[]
        for item in self.race.obstacles:
            if item["kind"] == "line":
                lower, upper = min(item["a"][1],item["b"][1]), max(item["a"][1],item["b"][1])
                if upper < camera-20 or lower > camera+viewport+20:
                    continue
                segments.append((project(*item["a"]),project(*item["b"]),item["width"]*2*zoom,item["accent"]))
            elif item["kind"] == "motor":
                if item["y"] < camera-300 or item["y"] > camera+viewport+300:
                    continue
                position, angle = mechanism_pose(item, time)
                cosine, sine = math.cos(angle), math.sin(angle)
                def transformed(p):
                    return project(position[0]+p[0]*cosine-p[1]*sine,
                                   position[1]+p[0]*sine+p[1]*cosine)
                for a, b, width in item["segments"]:
                    segments.append((transformed(a),transformed(b),width*2*zoom,False))
                if item["style"] in ("paddle", "gear"):
                    decorations.append((project(*position),14*zoom,"hub"))
                if item["style"] == "ring":
                    for p in (item["segments"][0][0], item["segments"][-1][1]):
                        decorations.append((transformed(p),7*zoom,"cap"))
                elif item["style"] == "slot":
                    for px in (item["segments"][0][1][0],item["segments"][1][0][0]):
                        decorations.append((project(position[0]+px, position[1]),5*zoom,"cap"))
            elif item["kind"] == "target" and camera < item["y"] < camera+viewport:
                targets.append(project(item["x"],item["y"]))
        self.material(frame,segments)
        for point,radius,kind in decorations:
            circle(frame,point,radius,bgr((250,239,217)))
            circle(frame,point,max(1,radius-2),bgr((220,181,133)),1)
            if kind == "hub":
                circle(frame,point,5*zoom,bgr((116,96,121)))
                circle(frame,(point[0]-1,point[1]-1),1.7*zoom,bgr((242,222,192)))
        for x,y in targets:
            for dy in (0,9):
                line(frame,(x-7*zoom,y-(38+dy)*zoom),(x,y-(32+dy)*zoom),bgr(ACCENT),2*zoom)
                line(frame,(x,y-(32+dy)*zoom),(x+7*zoom,y-(38+dy)*zoom),bgr(ACCENT),2*zoom)
        if camera < FINISH_Y < camera+viewport:
            for index in range(16):
                x = LEFT+(RIGHT-LEFT)*index/16
                color = bgr((252,248,239) if index%2 else (103,87,111))
                rectangle(frame, project(x,FINISH_Y), project(x+(RIGHT-LEFT)/16,FINISH_Y+18), color)

    def material(self, frame, segments):
        groups = {}
        for a,b,width,accent in segments:
            groups.setdefault((width,accent),[]).append((a,b))
        shadow = np.zeros((HEIGHT,WIDTH),dtype=np.uint8)
        for (width,accent),paths in groups.items():
            contours = [np.rint((np.asarray(path)+(2.0,3.5))*16).astype(np.int32) for path in paths]
            cv2.polylines(shadow,contours,False,255,max(1,round(width+1)),cv2.LINE_AA,shift=4)
        # 所有机关合并后只在逻辑分辨率模糊一次。
        shadow = cv2.GaussianBlur(shadow,(0,0),3.5)
        shade = cv2.resize(255-np.uint8(shadow*.16),(OUTPUT_WIDTH,OUTPUT_HEIGHT),interpolation=cv2.INTER_LINEAR)
        cv2.multiply(frame,cv2.cvtColor(shade,cv2.COLOR_GRAY2BGR),dst=frame,scale=1/255)
        for (width,accent),paths in groups.items():
            palette = ((177,157,181),(111,96,124),(153,131,164)) if not accent else (
                       (226,186,158),(187,132,114),(229,182,151))
            for offset,thickness,color in (((0,0),width,palette[0]),
                                           ((0,.2),max(1,width-1.6),palette[1]),
                                           ((-.4,-width*.17),max(1.2,width*.28),palette[2])):
                contours = [np.rint((np.asarray(path)+offset)*SCALE*16).astype(np.int32) for path in paths]
                cv2.polylines(frame,contours,False,bgr(color),max(1,round(thickness*SCALE)),cv2.LINE_AA,shift=4)

    def draw_balls(self, frame, states, leader, camera, labels=True):
        visible = []
        for index in np.argsort(states[:,1]):
            x,y = self.point(states[index,0], states[index,1],camera)
            if TOP-35 < y < BOTTOM+35:
                visible.append((int(index),x,y))
                if index == leader:
                    circle(frame,(x,y),BALL_RADIUS+6,bgr((236,205,161)),3)
                    circle(frame,(x,y),BALL_RADIUS+6,bgr(ACCENT),1)
                blit(frame,self.covers[index],x-29,y-29)
        if not labels:
            return
        # 歌名固定跟随球体上方，重叠时保持固定绘制顺序。
        for index,x,y in sorted(visible):
            sprite = text_sprite(self.tracks[index]["title"],17,INK,0)
            width = min(270,sprite.shape[1]/SCALE)+8
            label_x,label_y = x-width/2,y-50
            rounded_rectangle(frame,(label_x,label_y-1),(label_x+width,label_y+23),bgr(PANEL),7)
            text(frame,self.tracks[index]["title"],label_x+4,label_y,17,max_width=270)

    def frame(self, frame_index, states, leader, camera):
        time = frame_index/self.fps
        physics_time = min(time,self.arrival["time"])
        frame = self.background.copy()
        self.terrain(frame,camera,physics_time)
        self.draw_balls(frame,states,leader,camera)
        cv2.copyTo(self.background,self.outside_mask,frame)
        return frame
