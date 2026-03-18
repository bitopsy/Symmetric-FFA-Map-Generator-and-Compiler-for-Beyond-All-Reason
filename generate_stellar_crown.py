#!/usr/bin/env python3
"""
generate_stellar_crown.py
=========================
Generates all source assets for Stellar Crown — a symmetrical FFA map for
Beyond All Reason.  Supports 5 player-count variants, each with a map size
scaled so that the gap between adjacent spawns stays roughly constant
(~2300-2950 elmos) regardless of player count.

  Players  Map size    Elmos           Spawn gap
  ──────── ─────────── ─────────────── ──────────
      2     8× 8 u      4096× 4096      2949
      4    10×10 u      5120× 5120      2607
      6    14×14 u      7168× 7168      2580
      8    18×18 u      9216× 9216      2539
     12    24×24 u     12288×12288      2290

Usage:
  pip install Pillow numpy
  python generate_stellar_crown.py              # 12-player default
  python generate_stellar_crown.py --players 2
  python generate_stellar_crown.py --players 4
  python generate_stellar_crown.py --players 6
  python generate_stellar_crown.py --players 8
  python generate_stellar_crown.py --players 12
"""

import argparse, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--players", type=int, choices=[2, 4, 6, 8, 12], default=12)
args = parser.parse_args()
N = args.players

# ── Per-variant settings ──────────────────────────────────────────────────────
# map_units   : Spring map units (each = 512 elmos). Must be even integer.
#               Sized so adjacent-spawn gap stays ~2300-2950 elmos across all counts.
# spawn_r     : Spawn ring radius as fraction of half-map width.
# mex_off     : Side-mex perpendicular offset (elmos), ~9.5% of spawn radius.
# ctr_mex_r   : Centre contested mex ring radius (elmos), ~4.8% of map width.
# ctr_mex_n   : Centre mex count. Chosen to share rotational symmetry with spawns.
VARIANT = {
    2:  dict(map_units= 8, spawn_r=0.72, mex_off=140, ctr_mex_r=196, ctr_mex_n=2),
    4:  dict(map_units=10, spawn_r=0.72, mex_off=175, ctr_mex_r=245, ctr_mex_n=4),
    6:  dict(map_units=14, spawn_r=0.72, mex_off=245, ctr_mex_r=344, ctr_mex_n=6),
    8:  dict(map_units=18, spawn_r=0.72, mex_off=315, ctr_mex_r=442, ctr_mex_n=4),
    12: dict(map_units=24, spawn_r=0.72, mex_off=420, ctr_mex_r=589, ctr_mex_n=6),
}[N]

MAP_UNITS    = VARIANT["map_units"]
SPAWN_R_FRAC = VARIANT["spawn_r"]
MEX_OFF_E    = VARIANT["mex_off"]
CTR_MEX_R    = VARIANT["ctr_mex_r"]
CTR_MEX_N    = VARIANT["ctr_mex_n"]
MEX_DOT_FRAC = 0.012   # mex dot radius as fraction of map width

MAP_ELMOS = MAP_UNITS * 512
cx = cy   = float(MAP_ELMOS) / 2
SPAWN_R_E = SPAWN_R_FRAC * MAP_ELMOS / 2
SPAWN_GAP = 2 * SPAWN_R_E * math.sin(math.pi / N) if N > 1 else SPAWN_R_E * 2

# BAR asset sizes
HM_SIZE    = MAP_UNITS * 64 + 1
MM_SIZE    = MAP_UNITS * 16
TX_SIZE    = MAP_UNITS * 512
SPEC_SIZE  = MAP_UNITS * 256
MINI_SIZE  = 1024
SPLAT_SIZE = 2048

MAP_NAME = f"stellar_crown_{N}p"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), MAP_NAME, "source")
os.makedirs(OUT, exist_ok=True)

print(f"Stellar Crown  {N}-player variant")
print(f"  Map   : {MAP_UNITS}x{MAP_UNITS} units  ({MAP_ELMOS}x{MAP_ELMOS} elmos)")
print(f"  Spawns: r={SPAWN_R_E:.0f} elmos from centre  gap={SPAWN_GAP:.0f} elmos")
print(f"  Mexes : {N*3} spawn  +  {CTR_MEX_N} contested centre  (offset={MEX_OFF_E}e, ctr_r={CTR_MEX_R}e)")
print(f"  Output: {OUT}\n")


# ── Geometry ──────────────────────────────────────────────────────────────────
def spawn_pos(i):
    a = (2*math.pi*i/N) - math.pi/2
    return cx + SPAWN_R_E*math.cos(a), cy + SPAWN_R_E*math.sin(a)

ALL_SPAWNS = [spawn_pos(i) for i in range(N)]


def norm_dist(size):
    """Radial distance grid: 0=centre, 1=edge of inscribed circle."""
    Y, X = np.mgrid[0:size, 0:size]
    return (np.sqrt(((X/(size-1))-0.5)**2 + ((Y/(size-1))-0.5)**2) * 2).astype(np.float32)


def road_mask(size, sig, end=0.90):
    Y, X = np.mgrid[0:size, 0:size]
    Xf = X.astype(np.float32); Yf = Y.astype(np.float32)
    s = size * sig; m = np.zeros((size,size), np.float32)
    for ex,ez in ALL_SPAWNS:
        x0=cx/MAP_ELMOS*size; y0=cy/MAP_ELMOS*size
        x1=(cx+end*(ex-cx))/MAP_ELMOS*size; y1=(cy+end*(ez-cy))/MAP_ELMOS*size
        dx=x1-x0; dy=y1-y0; seg2=dx**2+dy**2+1e-9
        t=np.clip(((Xf-x0)*dx+(Yf-y0)*dy)/seg2,0,1)
        px=(x0+t*dx).astype(np.float32); py=(y0+t*dy).astype(np.float32)
        m=np.maximum(m, np.exp(-((Xf-px)**2+(Yf-py)**2)/(2*s**2)))
    return np.clip(m,0,1)


def spawn_gauss(size, sig):
    Y, X = np.mgrid[0:size, 0:size]
    Xf=X.astype(np.float32); Yf=Y.astype(np.float32)
    s=size*sig; m=np.zeros((size,size), np.float32)
    for ex,ez in ALL_SPAWNS:
        m=np.maximum(m, np.exp(-((Xf-ex/MAP_ELMOS*size)**2+(Yf-ez/MAP_ELMOS*size)**2)/(2*s**2)))
    return np.clip(m,0,1)


def mex_dots(size):
    Y, X = np.mgrid[0:size, 0:size]
    Xf=X.astype(np.float32); Yf=Y.astype(np.float32)
    r=size*MEX_DOT_FRAC; positions=[]
    for i,(ex,ez) in enumerate(ALL_SPAWNS):
        a=(2*math.pi*i/N)-math.pi/2; p=a+math.pi/2
        positions+=[(ex,ez),(ex+MEX_OFF_E*math.cos(p),ez+MEX_OFF_E*math.sin(p)),
                            (ex-MEX_OFF_E*math.cos(p),ez-MEX_OFF_E*math.sin(p))]
    for j in range(CTR_MEX_N):
        a=j*(2*math.pi/CTR_MEX_N)+math.pi/CTR_MEX_N
        positions.append((cx+CTR_MEX_R*math.cos(a), cy+CTR_MEX_R*math.sin(a)))
    m=np.zeros((size,size), np.float32)
    for ex,ez in positions:
        px=ex/MAP_ELMOS*size; pz=ez/MAP_ELMOS*size
        m=np.maximum(m, ((Xf-px)**2+(Yf-pz)**2 <= r**2).astype(np.float32))
    return m, positions


def between_bumps(size):
    Y, X = np.mgrid[0:size, 0:size]
    Xf=X.astype(np.float32); Yf=Y.astype(np.float32)
    m=np.zeros((size,size), np.float32)
    # half_map_frac so bumps stay proportional regardless of map size
    hf = MAP_ELMOS/2
    for i in range(N):
        ba=(2*math.pi*(i+0.5)/N)-math.pi/2
        for rf in [0.38, 0.56]:
            bx=cx+rf*hf*math.cos(ba); bz=cy+rf*hf*math.sin(ba)
            px=bx/MAP_ELMOS*size; pz=bz/MAP_ELMOS*size
            s=size*0.023
            m=np.maximum(m, np.exp(-((Xf-px)**2+(Yf-pz)**2)/(2*s**2))*0.09)
    return m


# ═════════════════════════════════════════════════════════════════════════════
# 1. HEIGHTMAP  16-bit PNG
# ═════════════════════════════════════════════════════════════════════════════
print(f"[1/8] Heightmap {HM_SIZE}x{HM_SIZE}...")
d = norm_dist(HM_SIZE)
hm = (0.22 + 0.06*d**1.5).astype(np.float32)
hm += np.clip((d-0.92)/0.06,0,1)*0.45
cen = np.clip((0.13-d)/0.07,0,1)
hm = hm*(1-cen)+0.24*cen
hm += between_bumps(HM_SIZE)
rm = road_mask(HM_SIZE,0.024,0.90)
hm = hm*(1-rm*0.60)+0.14*rm*0.60
sm = spawn_gauss(HM_SIZE,0.048)
hm = np.clip(hm*(1-sm*0.75)+0.26*sm*0.75, 0, 1)
hm = np.array(Image.fromarray((hm*255).astype(np.uint8),'L').filter(ImageFilter.GaussianBlur(2)),np.float32)/255
Image.fromarray((hm*65535).astype(np.uint16)).save(os.path.join(OUT,"heightmap.png"))
print(f"   OK  heightmap.png")


# ═════════════════════════════════════════════════════════════════════════════
# 2. METALMAP  8-bit RGB BMP
# ═════════════════════════════════════════════════════════════════════════════
print(f"[2/8] Metalmap {MM_SIZE}x{MM_SIZE}...")
dots, all_mex_pos = mex_dots(MM_SIZE)
mm = np.zeros((MM_SIZE,MM_SIZE,3), np.uint8)
mm[:,:,0] = (dots*255).astype(np.uint8)
Image.fromarray(mm,"RGB").save(os.path.join(OUT,"metalmap.bmp"),format="BMP")
print(f"   OK  metalmap.bmp  ({len(all_mex_pos)} mex spots)")


# ═════════════════════════════════════════════════════════════════════════════
# 3. DIFFUSE TEXTURE  8-bit RGB BMP  (render at 2048 → upscale)
# ═════════════════════════════════════════════════════════════════════════════
print(f"[3/8] Diffuse {TX_SIZE}x{TX_SIZE} (render 2048→upscale)...")
W = 2048; dw = norm_dist(W)
CG=np.array([0.290,0.420,0.185],np.float32); CD=np.array([0.215,0.325,0.128],np.float32)
CR=np.array([0.490,0.415,0.285],np.float32); CK=np.array([0.265,0.248,0.232],np.float32)
CC=np.array([0.200,0.315,0.128],np.float32); CS=np.array([0.370,0.412,0.240],np.float32)
g=np.clip((dw-0.28)/0.55,0,1)[:,:,None]
tx=CG*(1-g)+CD*g
tx=tx*(1-np.clip((dw-0.83)/0.11,0,1)[:,:,None])+CK*np.clip((dw-0.83)/0.11,0,1)[:,:,None]
tx=tx*(1-np.clip((0.15-dw)/0.08,0,1)[:,:,None])+CC*np.clip((0.15-dw)/0.08,0,1)[:,:,None]
rm2=road_mask(W,0.022,0.90)[:,:,None]
tx=tx*(1-rm2*0.68)+CR*rm2*0.68
sm2=spawn_gauss(W,0.050)[:,:,None]
tx=tx*(1-sm2*0.60)+CS*sm2*0.60
np.random.seed(7)
noise=np.array(Image.fromarray(((np.random.uniform(-0.035,0.035,(W,W,3)).astype(np.float32)+0.5)*255).clip(0,255).astype(np.uint8),"RGB").filter(ImageFilter.GaussianBlur(12)),np.float32)/255-0.5
tx=np.clip(tx+noise*0.06,0,1)
tx_img=Image.fromarray((tx*255).astype(np.uint8),"RGB").filter(ImageFilter.GaussianBlur(1))
tx_img.resize((TX_SIZE,TX_SIZE),Image.LANCZOS).save(os.path.join(OUT,"diffuse.bmp"),format="BMP")
print(f"   OK  diffuse.bmp")


# ═════════════════════════════════════════════════════════════════════════════
# 4. TYPEMAP  8-bit RGB BMP
# ═════════════════════════════════════════════════════════════════════════════
print(f"[4/8] Typemap {MM_SIZE}x{MM_SIZE}...")
dm=norm_dist(MM_SIZE); typ=np.zeros((MM_SIZE,MM_SIZE,3),np.uint8)
typ[dm>0.88,:]=200; typ[road_mask(MM_SIZE,0.022)>0.35,:]=85
Image.fromarray(typ,"RGB").save(os.path.join(OUT,"typemap.bmp"),format="BMP")
print(f"   OK  typemap.bmp")


# ═════════════════════════════════════════════════════════════════════════════
# 5. MINIMAP  1024×1024  BMP + PNG  (both go in maps/ folder in SD7)
# ═════════════════════════════════════════════════════════════════════════════
print(f"[5/8] Minimap 1024x1024...")
mini=tx_img.resize((MINI_SIZE,MINI_SIZE),Image.LANCZOS).convert("RGB")
draw=ImageDraw.Draw(mini); sc=MINI_SIZE/MAP_ELMOS
for ex,ez in ALL_SPAWNS:
    draw.line([(int(cx*sc),int(cy*sc)),(int(cx*sc+0.88*(ex*sc-cx*sc)),int(cy*sc+0.88*(ez*sc-cy*sc)))],fill=(200,175,100),width=2)
for i,(ex,ez) in enumerate(ALL_SPAWNS):
    sx=int(ex*sc); sz=int(ez*sc)
    draw.ellipse([sx-9,sz-9,sx+9,sz+9],outline=(255,60,60),width=3)
    draw.text((sx-4,sz-7),str(i+1),fill=(255,255,255))
dr=max(3,int(MINI_SIZE*MEX_DOT_FRAC))
for ex,ez in all_mex_pos:
    mx=int(ex*sc); mz=int(ez*sc)
    draw.ellipse([mx-dr,mz-dr,mx+dr,mz+dr],fill=(255,215,0))
draw.ellipse([int(cx*sc)-10,int(cy*sc)-10,int(cx*sc)+10,int(cy*sc)+10],outline=(100,200,255),width=2)
Image.fromarray(np.array(mini,np.uint8),"RGB").save(os.path.join(OUT,"minimap.bmp"),format="BMP")
mini.save(os.path.join(OUT,"minimap.png"))
print(f"   OK  minimap.bmp + minimap.png")


# ═════════════════════════════════════════════════════════════════════════════
# 6. GRASSMAP  8-bit RGB BMP
# ═════════════════════════════════════════════════════════════════════════════
print(f"[6/8] Grassmap {MM_SIZE}x{MM_SIZE}...")
dm2=norm_dist(MM_SIZE); gm=np.full((MM_SIZE,MM_SIZE,3),155,np.uint8)
gm[dm2>0.86,:]=0; gm[road_mask(MM_SIZE,0.030)>0.28,:]=0
gm[spawn_gauss(MM_SIZE,0.060)>0.35,:]=0; gm[dm2<0.14,:]=210
Image.fromarray(gm,"RGB").save(os.path.join(OUT,"grassmap.bmp"),format="BMP")
print(f"   OK  grassmap.bmp")


# ═════════════════════════════════════════════════════════════════════════════
# 7. SPLATMAP  RGBA PNG 2048×2048
# ═════════════════════════════════════════════════════════════════════════════
print(f"[7/8] Splatmap 2048x2048...")
ds=norm_dist(SPLAT_SIZE); sp=np.zeros((SPLAT_SIZE,SPLAT_SIZE,4),np.uint8)
sp[:,:,0]=np.clip(255*(1-np.clip((ds-0.40)/0.50,0,1)),20,255).astype(np.uint8)
sp[:,:,2]=np.clip(255*np.clip((ds-0.82)/0.12,0,1),0,255).astype(np.uint8)
sp[:,:,3]=np.clip(255*np.clip((0.17-ds)/0.10,0,1),0,255).astype(np.uint8)
rms=(road_mask(SPLAT_SIZE,0.026)*230).astype(np.uint8)
sp[:,:,1]=rms; sp[:,:,0]=np.clip(sp[:,:,0].astype(np.int16)-rms.astype(np.int16),0,255).astype(np.uint8)
Image.fromarray(sp,"RGBA").save(os.path.join(OUT,"splatmap.png"))
print(f"   OK  splatmap.png")


# ═════════════════════════════════════════════════════════════════════════════
# 8. SPECULARMAP  8-bit RGBA BMP  (render 1024 → upscale)
# ═════════════════════════════════════════════════════════════════════════════
print(f"[8/8] Specular {SPEC_SIZE}x{SPEC_SIZE}...")
dsw=norm_dist(1024); spec=np.zeros((1024,1024,4),np.uint8)
spec[:,:,:3]=[30,28,22]; spec[:,:,3]=15
spec[:,:,3]=np.clip(spec[:,:,3].astype(np.int16)+(road_mask(1024,0.024)*50).astype(np.int16),0,255).astype(np.uint8)
spec[dsw>0.87,3]=60
Image.fromarray(spec,"RGBA").resize((SPEC_SIZE,SPEC_SIZE),Image.LANCZOS).save(os.path.join(OUT,"specularmap.bmp"),format="BMP")
print(f"   OK  specularmap.bmp")


# ── Preview ───────────────────────────────────────────────────────────────────
prev=mini.copy(); dp=ImageDraw.Draw(prev)
dp.rectangle([8,8,430,155],fill=(0,0,0,200))
dp.text((16, 12),f"STELLAR CROWN  —  {N} Players",fill=(255,215,0))
dp.text((16, 34),f"{MAP_UNITS}x{MAP_UNITS} units  ({MAP_ELMOS}x{MAP_ELMOS} elmos)",fill=(200,200,200))
dp.text((16, 54),f"Spawn gap ~{SPAWN_GAP:.0f} elmos  r={SPAWN_R_E:.0f} from centre",fill=(180,220,180))
dp.text((16, 74),f"{N*3} spawn mexes  +  {CTR_MEX_N} contested centre mexes",fill=(200,200,200))
dp.text((16, 94),"Radial roads · outer rim wall · flat centre plaza",fill=(150,200,255))
dp.text((16,114),"Red=spawn  Gold=mex  Blue=centre",fill=(200,200,200))
dp.text((16,134),f"python generate_stellar_crown.py --players {N}",fill=(130,130,130))
prev.save(os.path.join(OUT,"preview.png"))


# ── Validation ────────────────────────────────────────────────────────────────
print(f"\n=== VALIDATION ===")
checks=[("heightmap.png",(HM_SIZE,HM_SIZE),"16-bit PNG"),("metalmap.bmp",(MM_SIZE,MM_SIZE),"8-bit RGB BMP"),
        ("diffuse.bmp",(TX_SIZE,TX_SIZE),"8-bit RGB BMP"),("typemap.bmp",(MM_SIZE,MM_SIZE),"8-bit RGB BMP"),
        ("minimap.bmp",(MINI_SIZE,MINI_SIZE),"8-bit RGB BMP"),("minimap.png",(MINI_SIZE,MINI_SIZE),"RGB PNG"),
        ("grassmap.bmp",(MM_SIZE,MM_SIZE),"8-bit RGB BMP"),("splatmap.png",(SPLAT_SIZE,SPLAT_SIZE),"RGBA PNG"),
        ("specularmap.bmp",(SPEC_SIZE,SPEC_SIZE),"8-bit RGBA BMP")]
ok=True
for fn,exp,desc in checks:
    p=os.path.join(OUT,fn); exists=os.path.exists(p)
    if exists:
        img=Image.open(p); good=img.size==exp
        print(f"  [{'OK' if good else '!!'}] {fn:<24} {str(img.size):<14} ({desc})")
        if not good: print(f"       expected {exp}"); ok=False
    else:
        print(f"  [!!] MISSING  {fn}"); ok=False

print(f"\nSpawn positions:")
for i in range(N):
    x,z=spawn_pos(i); print(f"  [{i:2d}] x={x:.1f}  z={z:.1f}")
print(f"\nResult: {'ALL VALID' if ok else 'ERRORS above'}")
print(f"\nNext: python generate_mapinfo.py --players {N}")
print(f"      python compile_smf.py      --players {N}")
