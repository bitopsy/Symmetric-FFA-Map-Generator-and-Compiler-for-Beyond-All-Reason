#!/usr/bin/env python3
"""
compile_smf.py
==============
Compiles source assets into playable BAR map files and packages them.

Outputs:
  <map>/maps/<map>.smf          binary terrain
  <map>/maps/<map>.smt          DXT1 tile texture atlas
  <map>/maps/<map>_mini.png     lobby preview minimap (PNG)
  <map>/maps/<map>_mini.bmp     lobby preview minimap (BMP, belt-and-suspenders)
  <map>/<map>.sd7               ready-to-install archive
  <map>/<map>.sd7.md5           checksum sidecar

SD7 internal structure:
  mapinfo.lua
  maps/
    <map>.smf
    <map>.smt
    <map>_mini.png
    <map>_mini.bmp

Usage:
  python compile_smf.py                  # 12-player default
  python compile_smf.py --players 2
  python compile_smf.py --players 4
  python compile_smf.py --players 6
  python compile_smf.py --players 8
  python compile_smf.py --players 12
"""

import argparse, hashlib, os, random, shutil, struct, subprocess
import numpy as np
from PIL import Image

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--players", type=int, choices=[2, 4, 6, 8, 12], default=12)
args      = parser.parse_args()
N         = args.players

VARIANT   = {2: dict(mu=8), 4: dict(mu=10), 6: dict(mu=14), 8: dict(mu=18), 12: dict(mu=24)}[N]
MAP_UNITS = VARIANT["mu"]
MAP_NAME  = f"stellar_crown_{N}p"
BASE      = os.path.join(os.path.dirname(os.path.abspath(__file__)), MAP_NAME)
SRC       = os.path.join(BASE, "source")
MAPS_DIR  = os.path.join(BASE, "maps")
os.makedirs(MAPS_DIR, exist_ok=True)

SMF_OUT      = os.path.join(MAPS_DIR, f"{MAP_NAME}.smf")
SMT_OUT      = os.path.join(MAPS_DIR, f"{MAP_NAME}.smt")
MINI_PNG_OUT = os.path.join(MAPS_DIR, f"{MAP_NAME}_mini.png")
MINI_BMP_OUT = os.path.join(MAPS_DIR, f"mini.bmp")
SD7_NAME     = f"{MAP_NAME}.sd7"
SD7_OUT      = os.path.join(BASE, SD7_NAME)
MD5_OUT      = os.path.join(BASE, SD7_NAME + ".md5")
LUA_SRC      = os.path.join(BASE, "mapinfo.lua")

MAPX = MAP_UNITS * 64
MAPY = MAP_UNITS * 64
SQUARE_SIZE = 8
TEXEL_PS    = 8
TILE_SIZE   = 32
MIN_HEIGHT  = -20.0
MAX_HEIGHT  = 500.0
HEADER_SIZE = 80

print(f"Compiling {MAP_NAME}  ({MAPX}x{MAPY} Spring units)")
print(f"  Source : {SRC}")
print(f"  Maps   : {MAPS_DIR}\n")


# ── DXT1 encoder ──────────────────────────────────────────────────────────────
def rgb565(r, g, b):
    return ((int(r)>>3)<<11)|((int(g)>>2)<<5)|(int(b)>>3)

def dxt1_block(px):
    R=[int(p[0]) for p in px]; G=[int(p[1]) for p in px]; B=[int(p[2]) for p in px]
    r0,g0,b0=max(R),max(G),max(B); r1,g1,b1=min(R),min(G),min(B)
    c0=rgb565(r0,g0,b0); c1=rgb565(r1,g1,b1)
    if c0<c1: c0,c1=c1,c0; r0,g0,b0,r1,g1,b1=r1,g1,b1,r0,g0,b0
    if c0==c1: c0=min(c0+1,0xFFFF)
    cr=[r0,r1,(2*r0+r1)//3,(r0+2*r1)//3]; cg=[g0,g1,(2*g0+g1)//3,(g0+2*g1)//3]; cb=[b0,b1,(2*b0+b1)//3,(b0+2*b1)//3]
    idx=0
    for i,(pr,pg,pb) in enumerate(px):
        bd=1<<30; bi=0
        for j in range(4):
            d=(int(pr)-cr[j])**2+(int(pg)-cg[j])**2+(int(pb)-cb[j])**2
            if d<bd: bd=d; bi=j
        idx|=bi<<(i*2)
    return struct.pack('<HHI',c0,c1,idx)

def encode_dxt1(arr, w, h):
    out=bytearray()
    for ty in range(0,h,4):
        for tx in range(0,w,4):
            out+=dxt1_block([tuple(arr[min(ty+dy,h-1),min(tx+dx,w-1)]) for dy in range(4) for dx in range(4)])
    return bytes(out)


# ── 1. Load assets ─────────────────────────────────────────────────────────────
print("[1/8] Loading source assets...")
hm_arr  = np.array(Image.open(os.path.join(SRC,"heightmap.png")), np.uint16)
print(f"      heightmap  {hm_arr.shape}")

mm_img  = Image.open(os.path.join(SRC,"metalmap.bmp")).convert("RGB")
mm_metal= np.array(mm_img.resize((MAPX//2,MAPY//2),Image.LANCZOS),np.uint8)[:,:,0]
print(f"      metalmap   {mm_metal.shape}")

tp_arr  = np.array(Image.open(os.path.join(SRC,"typemap.bmp")).convert("RGB").resize((MAPX//2,MAPY//2),Image.LANCZOS),np.uint8)[:,:,0]
print(f"      typemap    {tp_arr.shape}")

print("      loading diffuse.bmp...")
tx_img  = Image.open(os.path.join(SRC,"diffuse.bmp")).convert("RGB")
TW = (MAPX//4)*TILE_SIZE; TH = (MAPY//4)*TILE_SIZE
if tx_img.size != (TW,TH):
    print(f"      resizing diffuse {tx_img.size}->({TW},{TH})")
    tx_img = tx_img.resize((TW,TH),Image.LANCZOS)
tx_arr  = np.array(tx_img,np.uint8)
print(f"      diffuse    {tx_arr.shape}")

mini_img = Image.open(os.path.join(SRC,"minimap.bmp")).convert("RGB")
if mini_img.size!=(1024,1024): mini_img=mini_img.resize((1024,1024),Image.LANCZOS)
print(f"      minimap    {np.array(mini_img).shape}")


# ── 2. Build SMT ───────────────────────────────────────────────────────────────
print("\n[2/8] Building SMT tile file...")
NTX = MAPX//4; NTY = MAPY//4; NT = NTX*NTY
print(f"      {NTX}x{NTY} = {NT} tiles")
smt_tiles = bytearray()
for ty in range(NTY):
    if ty%(NTY//10)==0: print(f"      {ty*100//NTY}%...",flush=True)
    for tx in range(NTX):
        y0=ty*TILE_SIZE; x0=tx*TILE_SIZE
        smt_tiles+=encode_dxt1(tx_arr[y0:y0+TILE_SIZE,x0:x0+TILE_SIZE],TILE_SIZE,TILE_SIZE)
print("      100% — writing...")
with open(SMT_OUT,'wb') as f:
    f.write(b"spring tilefile\0"+struct.pack('<iiii',1,NT,TILE_SIZE,1))
    f.write(smt_tiles)
print(f"   ✓ {SMT_OUT}  ({os.path.getsize(SMT_OUT)/1024/1024:.1f} MB)")


# ── 3. Minimap DXT1 mipchain ───────────────────────────────────────────────────
print("\n[3/8] Encoding minimap mipchain...")
mini_dxt=bytearray(); mw=mini_img.copy()
for lv in range(9):
    w=max(4,1024>>lv); h=max(4,1024>>lv)
    if lv>0: mw=mw.resize((w,h),Image.LANCZOS)
    mini_dxt+=encode_dxt1(np.array(mw,np.uint8),w,h)
    print(f"      mip{lv}: {w}x{h}")
print(f"      total: {len(mini_dxt)} bytes")


# ── 4. Tile index section ──────────────────────────────────────────────────────
print("\n[4/8] Tile index map...")
smt_fn       = f"{MAP_NAME}.smt\0".encode()
tile_section = struct.pack('<ii',1,NT)+struct.pack('<i',NT)+smt_fn
tile_section += np.arange(NT,dtype=np.uint32).tobytes()
print(f"      {NT} indices")


# ── 5. SMF offsets & write ─────────────────────────────────────────────────────
print("\n[5/8] Writing SMF...")
HM_B  = (MAPY+1)*(MAPX+1)*2
TM_B  = (MAPY//2)*(MAPX//2)
MM_B  = (MAPY//2)*(MAPX//2)
hPtr  = HEADER_SIZE
tPtr  = hPtr+HM_B
tlPtr = tPtr+TM_B
miPtr = tlPtr+len(tile_section)
mmPtr = miPtr+len(mini_dxt)
fPtr  = mmPtr+MM_B

header = (b"spring map file\0" + struct.pack(
    '<i i i i i i i f f i i i i i i i',
    1, random.randint(1,2**31-1), MAPX, MAPY,
    SQUARE_SIZE, TEXEL_PS, TILE_SIZE,
    MIN_HEIGHT, MAX_HEIGHT,
    hPtr, tPtr, tlPtr, miPtr, mmPtr, fPtr, 0))
assert len(header)==HEADER_SIZE

with open(SMF_OUT,'wb') as f:
    f.write(header)
    f.write(hm_arr.astype(np.uint16).tobytes())
    f.write(tp_arr.astype(np.uint8).tobytes())
    f.write(tile_section)
    f.write(mini_dxt)
    f.write(mm_metal.astype(np.uint8).tobytes())
    f.write(struct.pack('<ii',0,0))

with open(SMF_OUT,'rb') as f:
    hdr=struct.unpack('<16s i i i i i i i f f i i i i i i i',f.read(HEADER_SIZE))
assert hdr[0]==b"spring map file\0" and hdr[1]==1 and hdr[3]==MAPX
print(f"   ✓ {SMF_OUT}  ({os.path.getsize(SMF_OUT)/1024/1024:.1f} MB)  header OK")


# ── 6. Minimap PNG + BMP in maps/ folder ─────────────────────────────────────
print("\n[6/8] Writing minimap files into maps/ folder...")
mini_img.save(MINI_PNG_OUT)
mini_img.save(MINI_BMP_OUT, format="BMP")
print(f"   ✓ {MINI_PNG_OUT}  ({os.path.getsize(MINI_PNG_OUT)//1024} KB)")
print(f"   ✓ {MINI_BMP_OUT}  ({os.path.getsize(MINI_BMP_OUT)//1024} KB)")


# ── 7. Package SD7 ────────────────────────────────────────────────────────────
print(f"\n[7/8] Packaging {SD7_NAME}...")

if not os.path.exists(LUA_SRC):
    print("   WARNING: mapinfo.lua not found — run generate_mapinfo.py first")
    raise SystemExit(1)

STAGE = os.path.join(BASE,"_sd7_stage")
shutil.rmtree(STAGE,ignore_errors=True)
os.makedirs(os.path.join(STAGE,"maps"))
shutil.copy(LUA_SRC,     os.path.join(STAGE,"mapinfo.lua"))
shutil.copy(SMF_OUT,     os.path.join(STAGE,"maps",os.path.basename(SMF_OUT)))
shutil.copy(SMT_OUT,     os.path.join(STAGE,"maps",os.path.basename(SMT_OUT)))
shutil.copy(MINI_PNG_OUT,os.path.join(STAGE,"maps",os.path.basename(MINI_PNG_OUT)))
shutil.copy(MINI_BMP_OUT,os.path.join(STAGE,"maps",os.path.basename(MINI_BMP_OUT)))

packed=False
if shutil.which("7z"):
    r=subprocess.run(["7z","a","-t7z","-ms=off","-mx=1",SD7_OUT,"."],cwd=STAGE,capture_output=True)
    if r.returncode==0: packed=True; print("   packed with system 7z (non-solid)")
if not packed:
    try:
        import py7zr
        with py7zr.SevenZipFile(SD7_OUT,'w') as arc:
            for root,dirs,files in os.walk(STAGE):
                for fn in files:
                    full=os.path.join(root,fn); arc.write(full,os.path.relpath(full,STAGE))
        packed=True; print("   packed with py7zr")
    except ImportError: pass
if not packed:
    import zipfile
    with zipfile.ZipFile(SD7_OUT,'w',zipfile.ZIP_STORED) as zf:
        for root,dirs,files in os.walk(STAGE):
            for fn in files:
                full=os.path.join(root,fn); zf.write(full,os.path.relpath(full,STAGE))
    print("   packed with zipfile (rename to .sdz if .sd7 not accepted)")

shutil.rmtree(STAGE,ignore_errors=True)

try:
    import py7zr
    with py7zr.SevenZipFile(SD7_OUT) as z:
        print("   SD7 contents:")
        for fn in sorted(z.getnames()): print(f"     {fn}")
except Exception: pass
print(f"   ✓ {SD7_OUT}  ({os.path.getsize(SD7_OUT)/1024/1024:.1f} MB)")


# ── 8. MD5 checksum ───────────────────────────────────────────────────────────
print(f"\n[8/8] MD5 checksum...")
with open(SD7_OUT,'rb') as f:
    digest=hashlib.md5(f.read()).hexdigest()
with open(MD5_OUT,'w') as f:
    f.write(f"{digest}  {SD7_NAME}\n")
print(f"   MD5 : {digest}")
print(f"   ✓ {MD5_OUT}")


# ── Summary ───────────────────────────────────────────────────────────────────
print(f"""
{'='*58}
  DONE — {MAP_NAME}
{'='*58}
  {SD7_NAME:<44} {os.path.getsize(SD7_OUT)/1024/1024:.1f} MB
  {SD7_NAME+'.md5':<44} (checksum)
{'='*58}

Copy BOTH files to your BAR maps folder:

  Windows : %LOCALAPPDATA%\\Programs\\Beyond All Reason\\data\\maps\\
  Linux   : ~/.local/share/spring/maps/
""")
