"""Chart paper grid and printed-line evidence in fixed native detector regions."""
import numpy as np

from .colour import luminance_from_frame, rgb_lab
from .cover import share
from .pen import blue_line, same_grid
from .spatial import read_polygon, rectangle
from .values import integer, rounded, sequence, value_range


def chart_box(frame,params):
    h,w=frame.shape
    ys,xs=rectangle(params.get("points") or [[w*.23,h*.31],[w*.73,h*.75]],frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def scope_for(shape,bounds):
    x0,y0,x1,y1=bounds
    scope=np.zeros(shape,dtype=bool)
    scope[y0:y1+1,x0:x1+1]=True
    return scope,[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]


def blue_threshold(params):
    return value_range(params.get("grid_blue_limit",.14),"Minimum printed grid blue excess",.005,.95)


def row_counts(blue,observed,region,threshold,y_start=0):
    baseline=observed&region
    ink=observed&region&(blue>=threshold)
    wanted=np.count_nonzero(region,axis=1)
    possible=np.count_nonzero(baseline,axis=1)
    found=np.count_nonzero(ink,axis=1)
    return [{"original_row":y+y_start,"row_native":int(possible[y]),"row_expected":int(wanted[y]),
             "blue_native_pixels":int(found[y]),"native_share":share(possible[y],wanted[y])}
            for y in range(len(wanted)) if wanted[y]]


def grid_measure(frame,options,bounds,title,save=False):
    region,outline=scope_for(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    field=blue_line(frame.rgb)
    threshold=blue_threshold(options)
    use=region&valid
    ink=use&(field>=threshold)
    row_data=row_counts(field,valid,region,threshold)
    report={
        "title":title,"annotation":outline,"statistics":{"grid_window_pixels":int(region.sum()),
        "grid_original_pixels":int(use.sum()),"blue_printed_pixels":int(ink.sum()),
        "native_coverage":share(use.sum(),region.sum()),"rows_with_printed_ink":sum(row["blue_native_pixels"]>0 for row in row_data)},
        "grid_rows":row_data,"legend":"Lists blue-printed ink and original detector coverage, row by row.",
    }
    if save:
        report["guidance"]={"grid":list(frame.shape),"scale_mm":frame.metadata.mm_per_pixel,
                             "orientation":frame.metadata.orientation,"bounds_xyxy":bounds,"grid_blue_limit":threshold}
    return report,{"main":np.where(use,light,np.nan),"support":use,"selection":ink,"uncertain":region&~valid}


def grid_ledger(frame,params):
    return grid_measure(frame,params,chart_box(frame,params),"Printed grid ledger",True)


def grid_repeat(frame,params):
    saved=params.get("grid_finding")
    if saved is None:
        return grid_measure(frame,params,chart_box(frame,params),"Printed grid repeat")
    same_grid(frame,saved)
    h,w=frame.shape
    left,top,right,bottom=sequence(saved.get("bounds_xyxy"),"Saved chart area",4,4)
    x0=integer(left,"Left detector column",0,w-1)
    y0=integer(top,"Top detector row",0,h-1)
    bounds=[x0,y0,integer(right,"Right detector column",x0,w-1),integer(bottom,"Bottom detector row",y0,h-1)]
    return grid_measure(frame,saved,bounds,"Printed grid repeat")


def guide_bands(frame,params):
    bounds=chart_box(frame,params)
    region,outline=scope_for(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    blue=blue_line(frame.rgb)
    threshold=blue_threshold(params)
    x0,y0,x1,y1=bounds
    step=integer(params.get("band_height_px",10),"Original printed band height",1,100)
    report=[]
    for y in range(y0,y1+1,step):
        stop=min(y+step,y1+1)
        band=np.s_[y:stop,x0:x1+1]
        measured=valid[band]&region[band]
        inner=measured & (blue[band]>=threshold)
        samples=light[band][measured]
        report.append({"first_row":y,"last_row":stop-1,"observed_in_band":len(samples),
                       "printed_pixels":int(inner.sum()),"paper_light":rounded(np.median(samples),6) if len(samples) else None})
    use=region&valid
    return {
        "title":"Blue printed chart bands","annotation":outline,
        "statistics":{"listed_native_bands":len(report),"observed_chart_pixels":int(use.sum())},
        "bands":report,"legend":"Keeps measured print strength separate from the overall photographed paper brightness.",
    },{"main":np.where(use,blue,np.nan),"support":use,"selection":use&(blue>=threshold)}


def printed_tiles(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    lab=rgb_lab(frame.rgb)
    width=integer(params.get("cell_px",12),"Original paper tile width",3,100)
    use=region&frame.valid
    field=np.full(frame.shape,np.nan)
    rows=[]
    for y in range(0,frame.shape[0],width):
        for x in range(0,frame.shape[1],width):
            patch=np.s_[y:y+width,x:x+width]
            keep=use[patch]
            if not keep.any():
                continue
            spectrum=np.mean(lab[patch][keep],axis=0)
            field[patch][keep]=spectrum[0]
            rows.append({"top":y,"left":x,"original_pixels":int(keep.sum()),"mean_L":rounded(spectrum[0],6),
                         "mean_a":rounded(spectrum[1],6),"mean_b":rounded(spectrum[2],6)})
    return {
        "title":"Chart paper colour tiles","annotation":outline.tolist(),
        "statistics":{"observed_tiles":len(rows),"native_paper_pixels":int(use.sum())},
        "cells":rows,"legend":"Reads the recorded paper and printed ink visually in original detector tiles.",
    },{"main":field,"support":use,"selection":use}


def pair_print(first,second,params):
    same_grid(second,{"grid":list(first.shape),"scale_mm":first.metadata.mm_per_pixel,
                      "orientation":first.metadata.orientation})
    outline,region=read_polygon(params.get("points"),first.shape)
    a,b=blue_line(first.rgb),blue_line(second.rgb)
    common=first.valid&second.valid&region
    difference=np.where(common,b-a,np.nan)
    threshold=blue_threshold(params)
    values=difference[common]
    return {
        "title":"Paired chart print strength","annotation":outline.tolist(),
        "statistics":{"native_pairs":int(common.sum()),"paired_coverage":share(common.sum(),region.sum()),
                      "mean_signed_blue_difference":rounded(values.mean(),6) if len(values) else None,
                      "above_print_limit":int(np.count_nonzero(np.abs(values)>=threshold))},
        "legend":"Reads blue print changes where both photographed chart images have original support.",
    },{"main":difference,"support":common,"selection":common&(np.abs(difference)>=threshold),"uncertain":region&~common}
