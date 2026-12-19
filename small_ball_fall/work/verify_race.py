from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/"runtime_deps"))

import argparse
import csv
import hashlib
import json
import subprocess
import wave

import cv2
import imageio_ffmpeg
import numpy as np
import pymunk
from PIL import Image

from generate_music_ball_video import COURSE_VERSION, VIDEO_NAME
from race_audio import SAMPLE_RATE, decode_track
from race_physics import BALL_RADIUS, FINISH_Y, LEFT, RIGHT, Race, rank_balls, select_leader
from race_render import Renderer, smooth_camera


def check_ring_endcaps(race):
    checked=0
    for body,item in race.mechanisms:
        if item["style"] != "ring":
            continue
        for segment_index,at_start in ((0,True),(len(item["segments"])-1,False)):
            a,b,_=item["segments"][segment_index]
            shape=next(shape for shape in body.shapes if tuple(shape.a) == a and tuple(shape.b) == b)
            endpoint,other=(shape.a,shape.b) if at_start else (shape.b,shape.a)
            endpoint,other=body.local_to_world(endpoint),body.local_to_world(other)
            direction=(endpoint-other).normalized()
            probe_body=pymunk.Body(body_type=pymunk.Body.KINEMATIC)
            probe_body.position=endpoint+direction*(shape.radius+4)
            probe=pymunk.Circle(probe_body,5)
            assert any(contact.shape is shape for contact in race.space.shape_query(probe)),"圆环端帽丢失碰撞"
            checked+=1
    return checked


def check_reference_audio(root, metadata, rows, job):
    from prepare_reference_tracks import file_hash, verify_recording

    tracks = metadata["tracks"]
    source_hash = file_hash(root / tracks[0]["recording_source_path"])
    evidence = []
    for track in tracks:
        assert track["source_sha256"] == source_hash
        assert file_hash(root / track["cover_path"]) == track["cover_sha256"]
        evidence.append(verify_recording(track))
    with wave.open(str(job / "race_audio.wav"), "rb") as source:
        actual = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").reshape(-1, 2)
    buffers = [decode_track(root, track) for track in tracks]
    checked = 0
    for row in rows:
        begin = round(int(row["start_frame"]) / metadata["metrics"]["fps"] * SAMPLE_RATE)
        end = round(int(row["end_frame_exclusive"]) / metadata["metrics"]["fps"] * SAMPLE_RATE)
        fade = min(round(.004 * SAMPLE_RATE), (end - begin) // 2)
        safe_begin, safe_end = begin + fade, min(end - fade, len(actual) - SAMPLE_RATE)
        length = min(960, safe_end - safe_begin)
        if length <= 0:
            raise ValueError("领先片段过短，无法核对BGM采样")
        first = safe_begin + (safe_end - safe_begin - length) // 2
        ball = int(row["ball_number"]) - 1
        buffer = buffers[ball]
        offset = round(float(row["source_start_seconds"]) * SAMPLE_RATE)
        assert abs(float(row["reference_playback_start_seconds"]) -
                   (tracks[ball]["reference_start_seconds"] + offset / SAMPLE_RATE)) < .00001
        expected = buffer[(offset + np.arange(first - begin, first - begin + length)) % len(buffer)]
        expected = np.clip(expected * 32767, -32768, 32767).astype("<i2")
        error = np.max(np.abs(actual[first:first + length].astype(np.int32) - expected.astype(np.int32)))
        assert error <= 1, f"领先歌曲与实际BGM不一致：{row['title']}，采样误差{error}"
        checked += 1
    return {"source_audio_sha256": source_hash, "recording_segment_checks": evidence,
            "bgm_event_pcm_checks": checked, "all_recordings_from_reference_audio": True}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--video",action="store_true")
    parser.add_argument("--job",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    job=args.job.resolve()
    metadata=json.loads((job/"race_metadata.json").read_text(encoding="utf-8"))
    assert metadata["course_version"] == COURSE_VERSION
    data=np.load(job/"race_states.npz")
    states,leaders,camera=data["states"],data["leaders"],data["camera"]
    metrics=metadata["metrics"]
    frames,fps=metrics["frames"],metrics["fps"]
    count=len(metadata["tracks"])
    assert states.shape == (frames,count,4)
    assert np.isfinite(states).all() and np.isfinite(camera).all()
    assert np.min(states[:,:,0]) > LEFT and np.max(states[:,:,0]) < RIGHT
    previous=0
    for frame in range(frames):
        previous=select_leader(states[frame],previous)
        assert previous == leaders[frame],f"领先者不一致：{frame}"
        assert rank_balls(states[frame],previous)[0] == previous
    event_frames=np.flatnonzero(np.r_[True,leaders[1:] != leaders[:-1]])
    assert event_frames.tolist() == [event["frame"] for event in metadata["events"]]
    with (root/"outputs"/metadata.get("timeline_name","race_song_timeline.csv")).open(encoding="utf-8-sig",newline="") as source:
        rows=list(csv.DictReader(source))
    coverage=np.zeros(frames,dtype=np.int16)
    for row in rows:
        begin,end=int(row["start_frame"]),int(row["end_frame_exclusive"])
        assert np.all(leaders[begin:end] == int(row["ball_number"])-1)
        assert row["title"] == metadata["tracks"][int(row["ball_number"])-1]["title"]
        coverage[begin:end]+=1
    assert np.all(coverage == 1),"歌曲时间线存在空隙或重复"
    assert metrics["leaders_heard"] >= 8
    finish=metrics["finish"]
    assert finish is not None
    finish_frame=finish["frame"]
    camera=smooth_camera(states,leaders,camera,fps,finish_frame)
    leader_local_y=states[np.arange(frames),leaders,1]-camera
    assert np.min(leader_local_y) > 50 and np.max(leader_local_y) < 1030
    assert np.max(states[:finish_frame,:,1]) < FINISH_Y
    assert states[finish_frame,finish["winner"],1] >= FINISH_Y
    assert finish["winner"] == leaders[finish_frame]
    assert frames-finish_frame == fps*4+1
    assert np.all(states[finish_frame:] == states[finish_frame])
    assert np.all(camera[finish_frame:] == camera[finish_frame])
    assert all(value is not None for value in metrics["chamber_first_arrival"])
    with wave.open(str(job/"race_audio.wav"),"rb") as source:
        assert source.getnchannels() == 2
        assert source.getframerate() == SAMPLE_RATE
        assert source.getnframes() == round(frames/fps*SAMPLE_RATE)
    hashes=[]
    for track in metadata["tracks"]:
        assert "nickname" not in track
        path=root/track["cover_path"]
        with Image.open(path) as cover:
            assert min(cover.size) >= 300
            cover.verify()
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        assert track["cover_source_url"] and track["cover_match_basis"]
    assert len(set(hashes)) == count,"专辑图片出现重复"
    race=Race(count,metrics["seed"])
    endcaps=check_ring_endcaps(race)
    assert all(not race.space.shape_query(shape) for body in race.bodies for shape in body.shapes)
    assert all("activation" not in item and "triggered" not in item for item in race.obstacles)
    renderer=Renderer(race,metadata["tracks"],metrics,fps)
    background_saturation=float(np.mean(cv2.cvtColor(renderer.background,cv2.COLOR_BGR2HSV)[:,:,1])/255)
    assert background_saturation < .1
    samples=[0,1.2,10,26.5,43,57,75,105,140,finish["time"],metrics["duration"]-1/fps]
    for seconds in samples:
        frame_index=min(round(seconds*fps),frames-1)
        frame=renderer.frame(frame_index,states[frame_index],int(leaders[frame_index]),float(camera[frame_index]))
        assert frame.shape == (2560,1440,3) and frame.dtype == np.uint8
        gray=cv2.cvtColor(frame[48:-48,96:-96],cv2.COLOR_BGR2GRAY)
        assert np.count_nonzero(gray < 180) > 5000
        assert np.mean(gray > 210) > .6
    report={"simulation_frames_checked":frames,"fps":fps,"width":1440,"height":2560,
            "leader_events":len(rows),"songs_heard":metrics["leaders_heard"],
            "real_cover_count":len(hashes),"audio_video_event_match":True,
            "natural_finish_seconds":finish["time"],"fixed_wait_gates":False,
            "duration_seconds":frames/fps,"ball_diameter_logical_pixels":2*BALL_RADIUS,
            "information_bars":False,
            "visual_style":"low_saturation_cream_mauve",
            "background_mean_saturation":background_saturation,
            "initial_ball_overlaps":0,
            "open_ring_endcaps_checked":endcaps,
            "leader_visible_in_all_frames":True,
            "camera_max_speed":float(np.max(np.abs(np.diff(camera)))*fps)}
    if "reference" in metadata:
        assert count == 14
        assert metrics["leaders_heard"] == len(set(leaders.tolist()))
        assert [track["title"] for track in metadata["tracks"]] == [track["title"] for track in metadata["reference"]["tracks"]]
        report.update(check_reference_audio(root,metadata,rows,job))
    if args.video:
        video=root/"outputs"/metadata.get("video_name",VIDEO_NAME)
        capture=cv2.VideoCapture(str(video))
        assert capture.isOpened()
        actual_frames=round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        actual_fps=capture.get(cv2.CAP_PROP_FPS)
        assert actual_frames == frames and abs(actual_fps-fps) < .001
        assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 1440
        assert capture.get(cv2.CAP_PROP_FRAME_HEIGHT) == 2560
        capture.set(cv2.CAP_PROP_POS_FRAMES,frames-1)
        assert capture.read()[0]
        boundaries=np.linspace(0,frames,4,dtype=int)[1:-1]
        boundary_samples=sorted({0,frames-1}|{int(frame)+offset for frame in boundaries for offset in (-1,0,1)})
        boundary_errors={}
        for frame_index in boundary_samples:
            capture.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
            success,actual=capture.read()
            assert success
            expected=renderer.frame(frame_index,states[frame_index],int(leaders[frame_index]),float(camera[frame_index]))
            error=float(np.mean(np.abs(actual.astype(np.int16)-expected.astype(np.int16))))
            assert error < 3,f"分段画面与真实状态不符：{frame_index}，平均误差{error}"
            boundary_errors[frame_index]=error
        capture.release()
        command=[imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-xerror","-i",str(video),
                 "-map","0:v:0","-map","0:a:0","-f","null","-"]
        subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
        report.update({"encoded_frames":actual_frames,"encoded_fps":actual_fps,"full_video_audio_decode":True,
                       "encoded_boundary_frame_errors":boundary_errors})
    (root/"outputs"/metadata.get("verification_name","pastel_verification.json")).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
