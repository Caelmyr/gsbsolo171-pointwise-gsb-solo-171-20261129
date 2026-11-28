"""Read fixed recorder-chart detector columns without filling missing samples."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame, rgb_luma
from .cover import share, summaries
from .spatial import image_points, read_polygon
from .values import InputError, integer, rounded, sequence, value_range


def same_grid(frame, guide):
    grid = sequence(guide.get("grid"),"Saved chart grid",2,2)
    saved_pitch=value_range(guide.get("scale_mm"),"Saved pixel size",.0001,200)
    if grid != list(frame.shape) or abs(saved_pitch/frame.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use a recorder image on the same native chart grid and pixel spacing.")
    if frame.metadata.orientation!=guide.get("orientation"):
        raise InputError("The recorder image uses a different original orientation.")


def mark_positions(frame,params):
    height,width = frame.shape
    defaults=[[width*.33,height*.47],[width*.66,height*.54],[width*.15,height*.65]]
    raw = image_points(params.get("points") or defaults,frame.shape,"Pen start, stop and zero strip",3,3)
    points = np.rint(raw).astype(int).tolist()
    if len({point[0] for point in points})!=3 or points[0][0]>=points[1][0]:
        raise InputError("Choose separate detector columns, with the first pen time left of the second.")
    return points


def limits(params):
    radius = integer(params.get("radius_px",6),"Original column half-span in pixels",1,60)
    black = value_range(params.get("pen_dark_limit",.28),"Dark pen threshold",.01,.9)
    blue = value_range(params.get("zero_blue_limit",.23),"Printed zero blue excess",.005,.95)
    pixels_per_unit = value_range(params.get("pixels_per_unit",4.),"Detector rows per chart division",.1,100)
    return radius,black,blue,pixels_per_unit


def blue_line(rgb):
    # Nonzero blue detector excess identifies the chart's printed zero, separate from dark pen ink.
    return (rgb[...,2].astype(float)-rgb[...,0])/255.0


def measured_row(field, valid, x, y, radius, threshold, dark):
    lo=max(0,y-radius)
    hi=min(field.shape[0]-1,y+radius)
    rows=np.arange(lo,hi+1)
    observed=valid[rows,x]
    series=field[rows,x]
    match=observed & ((series<=threshold) if dark else (series>=threshold))
    hits=rows[match]
    strongest=None
    if hits.size:
        values=series[match]
        strongest_hits=hits[values==(values.min() if dark else values.max())]
        # Keep the centre-aligned native reading for a thick line with a flat centre.
        ranked=np.lexsort((strongest_hits,np.abs(strongest_hits-y)))
        strongest=int(strongest_hits[ranked[0]])
    return {"column":x,"first_row":lo,"last_row":hi,"measured_rows":int(observed.sum()),
            "expected_rows":int(len(rows)),"original_row":strongest,
            "original_reading":rounded(field[strongest,x],6) if strongest is not None else None}


def chart_marks(frame,params):
    points=mark_positions(frame,params)
    radius,black,blue,pixels=limits(params)
    light,valid=luminance_from_frame(frame)
    distinct=blue_line(frame.rgb)
    scope=np.zeros(frame.shape,dtype=bool)
    selected=np.zeros(frame.shape,dtype=bool)
    records=[]
    for role,(x,y) in zip(("earlier pen","later pen","printed zero"),points,strict=True):
        dark=role!="printed zero"
        field=light if dark else distinct
        reading=measured_row(field,valid,x,y,radius,black if dark else blue,dark)
        records.append({"role":role,**reading})
        scope[reading["first_row"]:reading["last_row"]+1,x]=True
        if reading["original_row"] is not None:
            selected[reading["original_row"],x]=True
    keep=scope&valid
    report={
        "annotation":points,"stations":records,
        "statistics":{
            "expected_column_samples":int(scope.sum()),"observed_column_samples":int(keep.sum()),
            "native_column_coverage":share(keep.sum(),scope.sum()),
            "readable_pen_stations":sum(row["original_row"] is not None for row in records[:2]),
            "printed_zero_seen":records[-1]["original_row"] is not None,
        },
        "legend":"Shows dark native pen rows and the distinct printed zero in their original columns.",
    }
    controls={"grid":list(frame.shape),"scale_mm":frame.metadata.mm_per_pixel,
              "orientation":frame.metadata.orientation,"points":points,"radius_px":radius,
              "pen_dark_limit":black,"zero_blue_limit":blue,"pixels_per_unit":pixels}
    return report,{"main":np.where(keep,light,np.nan),"support":keep,"selection":selected,
                   "uncertain":scope&~valid},controls


def station_ledger(frame,params):
    report,planes,controls=chart_marks(frame,params)
    report["guidance"]=controls
    report["title"]="Pen station ledger"
    return report,planes


def chart_repeat(frame,params):
    saved=params.get("pen_finding")
    if saved is not None:
        same_grid(frame,saved)
    report,planes,_=chart_marks(frame,saved if saved is not None else params)
    report["title"]="Pen card repeat"
    return report,planes


def row_profile(frame,params):
    height,width=frame.shape
    raw=params.get("points") or [[width*.14,height*.51],[width*.85,height*.51]]
    a,b=np.rint(image_points(raw,frame.shape,"Original chart row ends",2,2)).astype(int).tolist()
    if a[1]!=b[1] or a[0]==b[0]:
        raise InputError("Mark the two ends of one native chart row.")
    start,end=sorted((a[0],b[0]))
    row=a[1]
    field,valid=luminance_from_frame(frame)
    expected=np.zeros(frame.shape,dtype=bool)
    expected[row,start:end+1]=True
    sampled=expected&valid
    return {
        "title":"Original chart horizontal profile","annotation":[[start,row],[end,row]],
        "statistics":{"expected_positions":end-start+1,"native_profile_positions":int(sampled.sum()),
                      "native_coverage":share(sampled.sum(),end-start+1)},
        "profile":{"original_column":list(range(start,end+1)),
                    "luminance":[rounded(field[row,x],6) if valid[row,x] else None for x in range(start,end+1)]},
        "legend":"Reports native values in the selected straight chart row.",
    },{"main":np.where(sampled,field,np.nan),"support":sampled,"path":sampled}


def dark_marks(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    field,valid=luminance_from_frame(frame)
    observed=region&valid
    maximum=limits(params)[1]
    dark=observed & (field<=maximum)
    groups,count=label(dark)
    size=integer(params.get("minimum_pixels",5),"Minimum original mark size",1,15000)
    records=summaries(groups,field,frame.metadata.mm_per_pixel,size,100)
    adopted=np.isin(groups,[row["patch"] for row in records])
    return {
        "title":"Original chart ink groups","annotation":outline.tolist(),
        "statistics":{"original_dark_pixels":int(dark.sum()),"actual_ink_regions":count,
                      "listed_ink_regions":len(records),"native_observed_pixels":int(observed.sum())},
        "components":records,"legend":"Groups original dark marks with four-neighbour detector connectivity.",
    },{"main":np.where(observed,field,np.nan),"support":observed,"selection":adopted,
       "uncertain":region&~valid}
