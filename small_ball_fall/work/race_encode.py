from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import multiprocessing
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np

from race_physics import Race
from race_render import OUTPUT_HEIGHT, OUTPUT_WIDTH, Renderer, smooth_camera


STOP_EVENT = None


def initialize_worker(stop_event):
    global STOP_EVENT
    STOP_EVENT = stop_event
    cv2.setNumThreads(2)


def encode_part(job):
    work_path,part_index,start,end = job
    work = Path(work_path)
    metadata = json.loads((work/"race_metadata.json").read_text(encoding="utf-8"))
    metrics = metadata["metrics"]
    fps = metrics["fps"]
    data = np.load(work/"race_states.npz")
    states,leaders = data["states"],data["leaders"]
    camera = smooth_camera(states,leaders,data["camera"],fps,metrics["finish"]["frame"])
    race = Race(len(metadata["tracks"]),metrics["seed"])
    renderer = Renderer(race,metadata["tracks"],metrics,fps)
    output = work/f"pastel_part_{part_index:02d}.mp4"
    log_path = work/f"encode_part_{part_index:02d}.log"
    progress_path = work/f"render_part_{part_index:02d}_progress.json"
    command = [imageio_ffmpeg.get_ffmpeg_exe(),"-y","-hide_banner","-f","rawvideo",
               "-vcodec","rawvideo","-pix_fmt","bgr24","-s",f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
               "-r",str(fps),"-i","-","-an","-c:v","h264_nvenc","-preset","fast",
               "-rc","vbr","-cq","19","-b:v","16M","-pix_fmt","yuv420p",
               "-g",str(fps*2),"-bf","0","-frames:v",str(end-start),str(output)]
    started = time.perf_counter()
    with log_path.open("wb") as log:
        process = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=log,stderr=log)
        try:
            for index in range(start,end):
                if STOP_EVENT.is_set():
                    raise RuntimeError("其他编码分段失败，停止剩余绘制")
                if process.poll() is not None:
                    raise RuntimeError(log_path.read_text(encoding="utf-8",errors="replace")[-2000:])
                frame = renderer.frame(index,states[index],int(leaders[index]),float(camera[index]))
                process.stdin.write(frame.tobytes())
                completed = index-start+1
                if completed == 1 or completed % (fps*10) == 0 or index == end-1:
                    elapsed = time.perf_counter()-started
                    progress = {"frames":completed,"total_frames":end-start,"elapsed_seconds":elapsed}
                    progress_path.write_text(json.dumps(progress),encoding="utf-8")
                    print(f"分段{part_index+1}：{completed}/{end-start}帧",flush=True)
        finally:
            try:
                process.stdin.close()
            finally:
                process.wait()
    if process.returncode:
        raise RuntimeError(log_path.read_text(encoding="utf-8",errors="replace")[-3000:])
    return output


def encode_video(work, output, metrics, workers=3, frame_count=None):
    count = metrics["frames"] if frame_count is None else frame_count
    if count <= 0 or count > metrics["frames"]:
        raise ValueError("输出帧数超出真实赛程")
    boundaries = np.linspace(0,count,workers+1,dtype=int)
    jobs = [(str(work),index,int(start),int(end))
            for index,(start,end) in enumerate(zip(boundaries,boundaries[1:]))]
    # 各进程读取同一份物理记录，分段绘制后直接拼接压缩视频流。
    context = multiprocessing.get_context("spawn")
    stop_event = context.Event()
    parts = [None]*len(jobs)
    with ProcessPoolExecutor(max_workers=workers,mp_context=context,
                             initializer=initialize_worker,initargs=(stop_event,)) as executor:
        futures = {executor.submit(encode_part,job):index for index,job in enumerate(jobs)}
        try:
            for future in as_completed(futures):
                parts[futures[future]] = future.result()
        except BaseException:
            stop_event.set()
            for future in futures:
                future.cancel()
            raise
    manifest = work/"pastel_video_parts.txt"
    manifest.write_text("".join(f"file '{part.name}'\nduration {(end-start)/metrics['fps']:.9f}\n"
                                for part,(_,_,start,end) in zip(parts,jobs)),encoding="utf-8")
    command = [imageio_ffmpeg.get_ffmpeg_exe(),"-y","-hide_banner","-f","concat","-safe","0",
               "-i",manifest.as_posix(),"-i",str(work/"race_audio.wav"),"-map","0:v:0","-map","1:a:0",
               "-c:v","copy","-c:a","aac","-b:a","192k","-movflags","+faststart",
               "-t",str(count/metrics["fps"]),str(output)]
    with (work/"race_encode.log").open("wb") as log:
        subprocess.run(command,stdout=log,stderr=log,check=True)
    return output
