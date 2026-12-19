from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime_deps"))

import argparse
import json

import cv2
import numpy as np
from PIL import Image, ImageOps

from race_audio import compose_audio, load_tracks, write_credits
from race_encode import encode_video
from race_physics import CHAMBER_NAMES, Race, simulate
from race_render import OUTPUT_HEIGHT, OUTPUT_WIDTH, Renderer, smooth_camera, text


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
OUTPUTS = ROOT / "outputs"
STATES_PATH = WORK / "race_states.npz"
META_PATH = WORK / "race_metadata.json"
VIDEO_NAME = "album_marble_pastel_2k_90fps.mp4"
COURSE_VERSION = "rounded_pastel_large_balls_v6"


def prepare(args):
    tracks = load_tracks(ROOT)
    race, states, leaders, camera, events, metrics = simulate(args.max_duration, args.fps, len(tracks), args.seed)
    if metrics["finish"] is None:
        (WORK / "unfinished_course.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
        raise RuntimeError("诊断上限内尚未穿过终点，拒绝生成未完赛视频")
    if metrics["leaders_heard"] < 8:
        raise RuntimeError("赛程中实际领先的歌曲数量不足八首")
    np.savez_compressed(STATES_PATH, states=states, leaders=leaders, camera=camera)
    audio = compose_audio(ROOT, tracks, events, len(leaders), args.fps,
                          WORK / "race_audio.wav", OUTPUTS / "race_song_timeline.csv")
    metadata = {"tracks": tracks, "events": events, "metrics": metrics, "audio": audio,
                "course_version": COURSE_VERSION}
    META_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUTS / "race_statistics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    write_credits(ROOT, tracks, OUTPUTS / "music_credits.txt")
    camera = smooth_camera(states,leaders,camera,args.fps,metrics["finish"]["frame"])
    renderer = Renderer(race, tracks, metrics, args.fps)
    preview_index = min(round(26.5 * args.fps), len(leaders)-1)
    preview = renderer.frame(preview_index, states[preview_index], int(leaders[preview_index]), float(camera[preview_index]))
    cv2.imwrite(str(OUTPUTS / "pastel_marble_preview.png"), preview)
    panels = []
    arrivals = metrics["chamber_first_arrival"]+[metrics["finish"]["time"]]
    for index in range(len(CHAMBER_NAMES)):
        seconds = (arrivals[index]+arrivals[index+1])/2
        index = min(round(seconds * args.fps), len(leaders) - 1)
        panel = renderer.frame(index, states[index], int(leaders[index]), float(camera[index]))
        panels.append(cv2.resize(panel, (360, 640), interpolation=cv2.INTER_AREA))
    rows = [np.concatenate(panels[:4],axis=1),np.concatenate(panels[4:],axis=1)]
    cv2.imwrite(str(OUTPUTS / "pastel_terrain_preview.jpg"),np.concatenate(rows,axis=0))
    gallery = np.full((OUTPUT_HEIGHT,OUTPUT_WIDTH,3),(233,239,244),dtype=np.uint8)
    text(gallery,"十二首歌曲 · 真实歌曲与专辑封面",360,35,29,center=True)
    for index,track in enumerate(tracks):
        x,y = 44+(index%3)*228,150+(index//3)*270
        picture = Image.open(ROOT/track["cover_path"]).convert("RGB")
        picture = ImageOps.fit(picture,(350,350),Image.Resampling.LANCZOS)
        gallery[y*2:y*2+350,x*2:x*2+350] = np.asarray(picture)[:,:,::-1]
        text(gallery,track["title"],x-12,y+185,19,max_width=212)
        text(gallery,track["author"],x-12,y+216,13,(135,117,136),max_width=212)
    cv2.imwrite(str(OUTPUTS / "album_ball_roster.jpg"),gallery)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    return race, states, leaders, camera, metadata


def load_prepared(args):
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    metrics = metadata["metrics"]
    if (metrics["fps"],metrics["seed"],metadata["course_version"]) != (args.fps,args.seed,COURSE_VERSION):
        raise ValueError("缓存赛程参数与当前命令不一致")
    arrays = np.load(STATES_PATH)
    race = Race(len(metadata["tracks"]), args.seed)
    states,leaders = arrays["states"],arrays["leaders"]
    camera = smooth_camera(states,leaders,arrays["camera"],args.fps,metrics["finish"]["frame"])
    return race,states,leaders,camera,metadata


def render(args, race, states, leaders, camera, metadata):
    video_path = OUTPUTS / VIDEO_NAME
    encode_video(WORK,video_path,metadata["metrics"])
    print(f"视频已写入：{video_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="生成真实物理下落竞赛与领先者BGM视频")
    parser.add_argument("--max-duration",type=int,default=600)
    parser.add_argument("--fps", type=int, default=90)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--stage", choices=["all", "prepare", "render"], default="all")
    args = parser.parse_args()
    if args.max_duration < 60 or args.max_duration > 1200:
        raise ValueError("诊断上限范围60至1200秒，实际时长由通过终点决定")
    if args.fps != 90:
        raise ValueError("当前交付要求90 FPS")
    return args


def main():
    args = parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    prepared = load_prepared(args) if args.stage == "render" else prepare(args)
    if args.stage != "prepare":
        render(args, *prepared)


if __name__ == "__main__":
    main()
