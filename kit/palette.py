"""Locked palette for the Nara 2022 film. Nothing else gets used."""

INK = "#170b08"      # warm sepia-black ink
FINE = "#4d140a"     # finest strokes, dark red, slightly see-through
FINE_OP = 0.72

COBALT = "#23478c"   # suits, sky shadows
COBALT_D = "#182f5e" # cobalt in shade (cobalt x ink)
SKIN = "#e8886b"     # warm salmon, whole cast
SKIN_D = "#c46449"   # where something throws shade
SKIN_L = "#f7ad94"   # where fat or bone catches light
CREAM = "#f5ead6"    # pale
CRIMSON = "#b82924"  # accent 1
GOLD = "#d99b26"     # accent 2
LILAC = "#e4dcf0"    # eye whites

SKY = "#9ec5e8"      # daytime sky
SHADOW = "#35447a"   # blue-violet shadow

# derived set tones (mixes of the locked colours only)
def mix(a, b, t):
    a = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join("%02x" % round(a[i] * (1 - t) + b[i] * t) for i in range(3))

OCHRE = mix(CREAM, GOLD, 0.45)       # sunlit stone / ochre
ASPHALT = mix(CREAM, SHADOW, 0.42)   # sunlit asphalt
ASPHALT_D = mix(SHADOW, INK, 0.18)   # asphalt in shade
HAIR = mix(INK, SHADOW, 0.22)        # dark hair
HAIR_HI = mix(SHADOW, CREAM, 0.35)   # hair sheen / grey
HAIR_GREY = mix(CREAM, SHADOW, 0.30) # elderly grey hair
LEAF = mix(GOLD, SHADOW, 0.45)       # sunlit canopy
LEAF_D = SHADOW                      # canopy in shade
MOUTH_IN = mix(INK, CRIMSON, 0.25)   # mouth interior
TONGUE = mix(CRIMSON, SKIN, 0.35)
LIP = SKIN_D
WOOD = mix(GOLD, SKIN_D, 0.35)
WOOD_D = mix(WOOD, SHADOW, 0.5)
MIC = mix(INK, SHADOW, 0.35)
