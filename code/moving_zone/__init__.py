SECTORS = tuple(
    (level, half, side)
    for level in ("apex", "mid", "base")
    for half in ("anterior", "posterior")
    for side in ("left", "right")
)
