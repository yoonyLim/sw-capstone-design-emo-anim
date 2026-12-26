"""Render one WAV with two training-set mean vectors on each frozen checkpoint."""
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile
import torch

from limb_training.export_direct_speech import DEMO
from limb_training.limb_specific import ROOT, load, predict
from limb_training.preview_speech_models import AA, body, find_ffmpeg, label, line, project, skeleton, dot
from limb_training.preview_limb_specific import BACKGROUND, COLORS
from limb_training.separated import branches, synthesize
from limb_training.speech_features import speech_features, FPS
from limb_training.speech_metrics import _rig
from limb_training.train_audio_condition import as_float
from limb_training.train_emotional_direct import conditions, vectors

CENTERS = [304, 746, 1188]
ROWS = [267, 581]
W,H = 1440,900


@torch.inference_mode()
def prepare():
    rate, samples = wavfile.read(DEMO)
    x = speech_features(as_float(samples),rate)
    cache = conditions("train")
    vectors_all = vectors("embedding",cache)
    codes = [vectors_all[cache["labels"]==list(cache["class_order"]).index(c)].mean(0)
             for c in ("neutral","sadness")]
    models = [load(2026),load(2027)]
    _, _, old, cfg, _ = models[0]
    base, scores = branches(old,x)
    tracks = []
    for e in codes:
        tracks.append(synthesize(base,scores,e,cfg))
        tracks.extend(predict(m,x,e) for m in models)
    xyz, _, parents = skeleton(torch.from_numpy(np.stack(tracks)))
    wrists = xyz[:,:,_rig()[2]]
    # Rig order is right, then left. Show the change for this WAV only.
    mean_speed = np.linalg.norm(np.diff(wrists,axis=1),axis=-1).mean(1)*FPS*100
    delta = mean_speed[3:] - mean_speed[:3]
    points = project(xyz)
    extent = points[..., :2]
    lo,hi = extent.min(axis=(0,1,2)),extent.max(axis=(0,1,2))
    points[...,:2] = (extent-(lo+hi)/2)*min(352/(hi[0]-lo[0]),251/(hi[1]-lo[1]))
    points += np.array([[x,y,0] for y in ROWS for x in CENTERS])[:,None,None,:]
    return parents,points,delta


def main():
    torch.set_num_threads(4)
    parents, points, delta = prepare()
    n = points.shape[1]
    canvas = Image.new("RGB",(W*AA,H*AA),BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    label(draw,28,33,"Same speech, different emotion vectors",29,COLORS[0],True)
    label(draw,1406,34,"Speech demo   /   20.2 s   /   15 Hz",20,anchor="rm")
    line(draw,(26,66),(1414,66),"#43546A")
    for x,title,values in zip(CENTERS,["Separated   /   2026","Five-part   /   2026","Five-part   /   2027"],delta):
        label(draw,x,101,title,24,COLORS[0],True,"mm")
        label(draw,x,796,f"Left  {values[1]:+.2f}      Right  {values[0]:+.2f}",23,COLORS[0],True,"mm")
    for label_text,y,color in zip(("Neutral","Sadness"),ROWS,COLORS[1:]):
        label(draw,28,y,label_text,22,color,True)
    line(draw,(26,424),(1414,424),"#273B54")
    line(draw,(26,730),(1414,730),"#43546A")
    label(draw,720,756,"Change in mean wrist speed for this WAV    /    Sadness minus Neutral, cm/s",20,anchor="mm")
    label(draw,28,867,"Training-set mean vectors    /    fixed camera and scale",18)
    line(draw,(579,867),(1268,867),"#425C70",2)
    out = ROOT/"examples"/"same_audio.mp4"
    ffmpeg = find_ffmpeg()
    cmd = [str(ffmpeg),"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}",
           "-r",str(FPS),"-i","-","-i",str(DEMO),"-map","0:v","-map","1:a","-t",str(n/FPS),"-c:v",
           "libx264","-preset","veryfast","-crf","16","-pix_fmt","yuv420p","-threads","4","-c:a","aac",
           "-b:a","96k","-movflags","+faststart",str(out)]
    out.parent.mkdir(parents=True,exist_ok=True)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for i in range(n):
            image = canvas.copy()
            draw = ImageDraw.Draw(image)
            for j,pose in enumerate(points[:,i]):
                body(draw,pose,parents,COLORS[1+j//3])
            progress = 579+689*(i+1)/n
            line(draw,(579,867),(progress,867),COLORS[0],2)
            dot(draw,(progress,867),5,COLORS[0])
            label(draw,1406,867,f"{(i+1)/FPS:.1f} s",20,COLORS[0],True,"rm")
            frame = image.resize((W,H),Image.Resampling.LANCZOS)
            if i == int(.8*n):
                frame.save(out.with_suffix(".png"))
            p.stdin.write(frame.tobytes())
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode,cmd)
    print(out, n, delta.round(3))


if __name__ == "__main__":
    main()
