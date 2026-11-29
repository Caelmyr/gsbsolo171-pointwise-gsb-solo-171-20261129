"""Synthetic paper recorder plots with a printed blue origin and dark pen."""
from datetime import datetime,timedelta,timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene

WIDTH, HEIGHT=466,320
TRAINING_SOURCE="stripclock-recorder-t8-v1"
TRAINING_LABEL="T-8 · Synthetic paper trace"

CARD_COLUMN_PITCH=24
CARD_ROW_PITCH=16
CARD_ORIGIN=(60.0,150.0)
CARD_BEATS=12
CARD_SHAFTS=3
CARD_FIRST_ROWS=[-2,0,2]
CARD_MAX_MOVE=3
CARD_MAX_DELTA=2
CARD_LOW=-3
CARD_HIGH=3


def _stamp_dot(image,x,y,colour=(29,28,26)):
    cx,cy=int(round(x)),int(round(y))
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            image[max(0,cy+dy),max(0,min(WIDTH-1,cx+dx))]=colour


def _card_sequences():
    rng=np.random.default_rng(20261129)

    def build(shaft):
        start=CARD_FIRST_ROWS[shaft]
        for _ in range(400):
            rows=[start]
            moves=[0]
            for _ in range(CARD_BEATS-1):
                options=[move for move in range(-CARD_MAX_MOVE,CARD_MAX_MOVE+1)
                         if abs(move-moves[-1])<=CARD_MAX_DELTA
                         and CARD_LOW<=rows[-1]+move<=CARD_HIGH]
                if not options:
                    break
                move=options[int(rng.integers(len(options)))]
                moves.append(move)
                rows.append(rows[-1]+move)
            if len(rows)==CARD_BEATS:
                return rows
        raise RuntimeError("Could not build a feasible demo channel row.")

    per_shaft=[build(shaft) for shaft in range(CARD_SHAFTS)]
    for _retry in range(400):
        if all(len(set(rows[beat] for rows in per_shaft))==CARD_SHAFTS for beat in range(CARD_BEATS)):
            break
        per_shaft=[build(shaft) for shaft in range(CARD_SHAFTS)]
    else:
        raise RuntimeError("Could not build a collision-free demo channel table.")
    return per_shaft


CARD_TABLE=_card_sequences()


def dot_card_diagram():
    y,x=np.indices((HEIGHT,WIDTH))
    image=np.zeros((HEIGHT,WIDTH,3))+[84,88,81]
    paper=(x>=30)&(x<=442)&(y>=24)&(y<=296)
    image[paper]=[236,227,207]
    image[paper]+=((2*np.sin(x/61)+np.cos(y/47))[paper])[:,None]
    x0,y0=CARD_ORIGIN
    columns=[x0+(beat-1)*CARD_COLUMN_PITCH for beat in range(1,CARD_BEATS+1)]
    rows=list(range(CARD_LOW,CARD_HIGH+1))
    grid=np.zeros((HEIGHT,WIDTH),dtype=bool)
    for column in columns:
        grid |= paper&(abs(x-column)<0.5)
    for row in rows:
        grid |= paper&(abs(x-0)>=0)&(abs(y-(y0-row*CARD_ROW_PITCH))<0.5)
    image[grid]=[185,193,194]
    zero=paper&(abs(y-y0)<0.5)
    image[zero]=[150,168,182]
    for beat in range(1,CARD_BEATS+1):
        for shaft_rows in CARD_TABLE:
            row=shaft_rows[beat-1]
            _stamp_dot(image,columns[beat-1],y0-row*CARD_ROW_PITCH)
    stamp=Image.fromarray(np.uint8(np.rint(np.clip(image,0,255))))
    draw=ImageDraw.Draw(stamp)
    draw.text((34,28),"M-3   MULTI-CHANNEL DOT STRIP",fill=(49,57,66))
    for beat,column in enumerate(columns,start=1):
        draw.text((column-3,250),str(beat),fill=(73,79,85))
    for row in rows:
        draw.text((34,y0-row*CARD_ROW_PITCH-4),str(row),fill=(73,79,85))
    return np.asarray(stamp)


REPLAY_ZERO_ROWS=(80,158,236)
REPLAY_FIRST_COLUMN=60.0
REPLAY_GAP_BEAT=8


def replay_diagram(table,wrong_rows):
    y,x=np.indices((HEIGHT,WIDTH))
    image=np.zeros((HEIGHT,WIDTH,3))+[84,88,81]
    paper=(x>=30)&(x<=442)&(y>=12)&(y<=308)
    image[paper]=[234,225,205]
    image[paper]+=((np.sin(x/58)+2*np.cos(y/43))[paper])[:,None]
    columns=[REPLAY_FIRST_COLUMN+(beat-1)*CARD_COLUMN_PITCH for beat in range(1,CARD_BEATS+1)]
    for band,zero_row in enumerate(REPLAY_ZERO_ROWS):
        band_paper=paper&(y>=zero_row-52)&(y<=zero_row+52)
        for column in columns:
            image[band_paper&(abs(x-column)<0.5)]=[201,206,205]
        for row in range(-3,4):
            image[band_paper&(abs(y-(zero_row-row*CARD_ROW_PITCH))<0.5)]=[207,211,209]
        image[band_paper&(abs(y-zero_row)<0.5)]=[150,168,182]
        for beat in range(1,CARD_BEATS+1):
            row=wrong_rows[band][beat-1]
            _stamp_dot(image,columns[beat-1],zero_row-row*CARD_ROW_PITCH)
    stamp=Image.fromarray(np.uint8(np.rint(np.clip(image,0,255))))
    draw=ImageDraw.Draw(stamp)
    draw.text((34,16),"R-2   SEPARATE CHANNEL REPLAY PAPER",fill=(49,57,66))
    for band,zero_row in enumerate(REPLAY_ZERO_ROWS,start=1):
        draw.text((404,zero_row-52),f"BAND {band}",fill=(73,79,85))
    for beat,column in enumerate(columns,start=1):
        draw.text((column-3,300),str(beat),fill=(73,79,85))
    image=np.asarray(stamp)
    valid=np.ones((HEIGHT,WIDTH),dtype=bool)
    gap_column=columns[REPLAY_GAP_BEAT-1]
    gx=int(round(gap_column))
    third_zero=REPLAY_ZERO_ROWS[2]
    gap_row=table[2][REPLAY_GAP_BEAT-1]
    gap_y=int(round(third_zero-gap_row*CARD_ROW_PITCH))
    valid[gap_y-12:gap_y+13,gx-6:gx+7]=False
    return image,valid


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
    labels=("T-8 · Original pen card","T-8 · Moved zero line","T-8 · Original reference missing","T-8 · Printed paper grid",
            "M-3 · Multi-channel dot card","R-2 · Separate-channel replay paper")
    output=[]
    wrong_rows=[list(rows) for rows in CARD_TABLE]
    wrong_rows[1][4]=CARD_TABLE[1][4]-1
    for i,title in enumerate(labels):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i==2:
            native[182:186,54:67]=False
        if i==5:
            _,native=replay_diagram(CARD_TABLE,wrong_rows)
        metadata=Scene.read({
            "name":title,"captured_at":(stamp+timedelta(minutes=i*5)).isoformat(),
            "instrument":"Synthetic recorder-card photography stand","orientation":"upright","light_mode":"reflected",
            "specimen_kind":"recorder-chart" if i<5 else "chart-repeat",
            "specimen_part":"pen-track" if i!=3 else "printed-grid","mm_per_pixel":.02,
            "notes":"Synthetic pen rows and paper grid, recorded independently of display."},synthetic=True)
        if i==4:
            rgb=dot_card_diagram()
        elif i==5:
            rgb,_=replay_diagram(CARD_TABLE,wrong_rows)
        else:
            rgb=diagram(i)
        output.append(Frame(rgb,native,metadata))
    return output
