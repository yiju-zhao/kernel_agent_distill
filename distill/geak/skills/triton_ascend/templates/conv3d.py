# Conv3d template guidance:
# Add a depth loop and depth program_id to the Conv2d skeleton.
# Keep the accumulator rank low: avoid BLOCK_OD x BLOCK_OH x BLOCK_OW x BLOCK_OC tiles.
# Prefer one output depth row or one output spatial strip per program.
