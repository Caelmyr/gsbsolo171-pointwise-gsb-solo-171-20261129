"""Synthetic paper recorder plots with a printed blue origin and dark pen."""
from datetime import datetime,timedelta,timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene

WIDTH, HEIGHT=466,288
TRAINING_SOURCE="stripclock-recorder-t8-v1"
TRAINING_LABEL="T-8 · Synthetic paper trace"


def diagram(index):
    y,x=np.indices((HEIGHT,WIDTH))
    paper=(x>=29)&(x<=438)&(y>=24)&(y<=259)
    image=np.zeros((HEIGHT,WIDTH,3))+[84,88,81]
    image[paper]=[234,224,203]
    shimmer=(3*np.sin(x/69)+2*np.cos(y/53))[paper]
    image[paper]+=shimmer[:,None]
    plot=(x>=49)&(x<=418)&(y>=45)&(y<=234)
    grid_x=plot & ((x-49)%18==0)
    grid_y=plot & ((y-54)%16==0)
    image[grid_x|grid_y]=[180,190,192]
    major=plot & (((x-49)%72==0)|((y-54)%64==0))
    image[major]=[145,166,181]
    # Dedicated 3 x 3 blue lattice patch used by the printed-grid trace exercise.
    px0,py0,px1,py1=150,161,222,233
    dx=x-px0
    dy=y-py0
    vertical_guide=np.abs(dx-36*np.round(dx/36))<=1
    horizontal_guide=np.abs(dy-36*np.round(dy/36))<=1
    inside=(x>=px0)&(x<=px1)&(y>=py0)&(y<=py1)
    lattice=plot&inside&(vertical_guide|horizontal_guide)
    image[lattice]=[52,104,205]
    zero=181+((0,4,2,0)[index])
    image[plot&(y==zero)]=[64,121,210]
    pen_y=138.9+22*np.sin((x-78)/50)+10*np.sin((x-52)/22)
    pen=plot & (x>=72)&(abs(y-pen_y)<=1.5)
    image[pen]=[49,48,45]
    pen_core=plot & (x>=72)&(y==np.rint(pen_y))
    image[pen_core]=[29,28,26]
    tab=(y>=264)&(y<=277)
    for i,value in enumerate((50,82,116,151,186,216,239)):
        image[tab&(x>=36+55*i)&(x<81+55*i)]=[value,value,value-2]
    for center,colour in ((63,[51,95,181]),(398,[168,82,53]),(360,[111,155,143])):
        image[(abs(x-center)<10)&(y>=32)&(y<=40)]=colour
    stamp=Image.fromarray(np.uint8(np.rint(np.clip(image,0,255))))
    draw=ImageDraw.Draw(stamp)
    for i in range(6):
        draw.text((49+i*72,239),str(i*10),fill=(73,79,85))
    draw.text((48,29),"T-8   RECORDER CARD",fill=(49,57,66))
    draw.text((34,zero-4),"0",fill=(61,108,166))
    return np.asarray(stamp)


def survey_frames():
    stamp=datetime(2026,11,28,8,12,tzinfo=timezone.utc)
    labels=("T-8 · Original pen card","T-8 · Moved zero line","T-8 · Original reference missing","T-8 · Printed paper grid")
    output=[]
    for i,title in enumerate(labels):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i==2:
            native[182:186,54:67]=False
        metadata=Scene.read({
            "name":title,"captured_at":(stamp+timedelta(minutes=i*5)).isoformat(),
            "instrument":"Synthetic recorder-card photography stand","orientation":"upright","light_mode":"reflected",
            "specimen_kind":"recorder-chart" if i<3 else "grid-reference",
            "specimen_part":"pen-track" if i<3 else "printed-grid","mm_per_pixel":.02,
            "notes":"Synthetic pen rows and paper grid, recorded independently of display."},synthetic=True)
        output.append(Frame(diagram(i),native,metadata))
    return output
