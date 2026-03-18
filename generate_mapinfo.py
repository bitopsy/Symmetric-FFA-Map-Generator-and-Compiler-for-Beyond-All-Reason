#!/usr/bin/env python3
"""Generate mapinfo.lua for any Stellar Crown variant."""
import argparse, math, os

parser = argparse.ArgumentParser()
parser.add_argument("--players", type=int, choices=[2, 4, 6, 8, 12], default=12)
args = parser.parse_args()
N = args.players

VARIANT = {
    2:  dict(mu= 8, sr=0.72),
    4:  dict(mu=10, sr=0.72),
    6:  dict(mu=14, sr=0.72),
    8:  dict(mu=18, sr=0.72),
    12: dict(mu=24, sr=0.72),
}[N]

MAP_UNITS = VARIANT["mu"]
SPAWN_R   = VARIANT["sr"]
MAP_ELMOS = MAP_UNITS * 512
cx = cy   = MAP_ELMOS / 2.0
MAP_NAME  = f"stellar_crown_{N}p"

def spawn(i):
    a = (2*math.pi*i/N) - math.pi/2
    r = SPAWN_R * (MAP_ELMOS/2)
    return cx + r*math.cos(a), cy + r*math.sin(a)

teams = ""
for i in range(N):
    x, z = spawn(i)
    teams += f"        [{i}] = {{ startPos = {{ x={x:.1f}, z={z:.1f} }} }},\n"

lua = f"""-- =============================================================
--  Stellar Crown {N}p  |  mapinfo.lua
--  {N}-player FFA symmetrical map for Beyond All Reason
--  {MAP_UNITS}x{MAP_UNITS} Spring map units  ({MAP_ELMOS}x{MAP_ELMOS} elmos)
-- =============================================================

local mapinfo = {{

    name        = "Stellar Crown {N}p",
    shortname   = "{MAP_NAME}",
    description = "{N}-player FFA. {N} commanders on an outer ring, 3 metal spots each. "..
                  "Radial roads converge at the central crown. Perfectly symmetrical.",
    author      = "BAR Community",
    version     = "1",
    modtype     = 3,
    mapfile     = "maps/{MAP_NAME}.smf",
    depend      = {{ "Map Helper v1" }},
    replace     = {{}},

    maphardness     = 300,
    notDeformable   = false,
    gravity         = 130,
    tidalStrength   = 0,
    maxMetal        = 2.0,
    extractorRadius = 500.0,
    voidWater       = false,
    autoShowMetal   = true,

    smf = {{
        minHeight    = -20,
        maxHeight    = 500,
        smtFileName0 = "maps/{MAP_NAME}.smt",
        -- Both PNG and BMP are included in maps/ inside the SD7.
        -- The PNG is referenced here; the BMP covers older engine paths.
        -- Without minimapTex BAR shows "minimap not ready" on the lobby screen.
        minimapTex   = "maps/{MAP_NAME}_mini.png",
    }},

    atmosphere = {{
        minWind      = 5,
        maxWind      = 25,
        fogStart     = 0.55,
        fogEnd       = 1.0,
        fogColor     = {{ 0.50, 0.53, 0.48 }},
        sunColor     = {{ 1.00, 0.96, 0.86 }},
        skyColor     = {{ 0.34, 0.46, 0.60 }},
        cloudDensity = 0.38,
    }},

    lighting = {{
        sunDir          = {{ 0.5, 1.0, 0.5 }},
        groundAmbient   = {{ 0.34, 0.37, 0.31 }},
        groundDiffuse   = {{ 0.70, 0.68, 0.58 }},
        groundSpecular  = {{ 0.10, 0.09, 0.08 }},
        unitAmbient     = {{ 0.34, 0.37, 0.31 }},
        unitDiffuse     = {{ 0.78, 0.76, 0.66 }},
        unitSpecular    = {{ 0.14, 0.13, 0.11 }},
        specularExponent = 24.0,
    }},

    water = {{
        damage        = 0,
        hasWaterPlane = false,
    }},

    grass = {{
        bladeWaveScale = 1.0,
        bladeWidth     = 0.32,
        bladeHeight    = 3.5,
        bladeAngle     = 1.57,
        bladeColor     = {{ 0.60, 0.76, 0.36 }},
    }},

    terrainTypes = {{
        [0] = {{ name="Grass",     hardness=300, tankSpeed=1.00, kbotSpeed=1.00, hoverSpeed=1.0, shipSpeed=1.0 }},
        [1] = {{ name="Dirt Road", hardness=200, tankSpeed=1.10, kbotSpeed=1.10, hoverSpeed=1.0, shipSpeed=1.0 }},
        [2] = {{ name="Rock",      hardness=800, tankSpeed=0.70, kbotSpeed=0.85, hoverSpeed=1.0, shipSpeed=1.0 }},
    }},

    teams = {{
{teams}    }},

}}

return mapinfo
"""

out_dir  = os.path.join(os.path.dirname(os.path.abspath(__file__)), MAP_NAME)
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "mapinfo.lua")
with open(out_path, "w") as f:
    f.write(lua)
print(f"Written: {out_path}")
