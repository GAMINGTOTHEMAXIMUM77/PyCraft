"""Biome system for varied terrain generation."""
from opensimplex import OpenSimplex
from minecraft.utils.constants import GRASS, DIRT, STONE, SAND

# Biome noise generator (different seed from terrain noise)
_biome_noise = OpenSimplex(seed=123)
BIOME_NOISE_SCALE = 0.005  # very low frequency for large biome regions


class Biome:
    """Defines terrain generation parameters for a biome."""
    def __init__(self, name, base_height, amplitude, surface_block,
                 subsurface_block, subsurface_depth, noise_scale=0.02):
        self.name = name
        self.base_height = base_height
        self.amplitude = amplitude
        self.surface_block = surface_block
        self.subsurface_block = subsurface_block
        self.subsurface_depth = subsurface_depth
        self.noise_scale = noise_scale


# Biome definitions
PLAINS = Biome(
    name="Plains",
    base_height=8,
    amplitude=5,
    surface_block=GRASS,
    subsurface_block=DIRT,
    subsurface_depth=3,
    noise_scale=0.02,
)

DESERT = Biome(
    name="Desert",
    base_height=8,
    amplitude=3,
    surface_block=SAND,
    subsurface_block=SAND,
    subsurface_depth=4,
    noise_scale=0.015,
)

MOUNTAINS = Biome(
    name="Mountains",
    base_height=11,
    amplitude=4,
    surface_block=STONE,
    subsurface_block=STONE,
    subsurface_depth=1,
    noise_scale=0.03,
)

# All biomes for threshold-based selection
_BIOMES = [DESERT, PLAINS, MOUNTAINS]


def get_biome(world_x, world_z):
    """Determine biome at a world (x, z) position using noise.
    
    Returns a Biome object.
    """
    n = _biome_noise.noise2(world_x * BIOME_NOISE_SCALE,
                            world_z * BIOME_NOISE_SCALE)
    
    if n < -0.25:
        return DESERT
    elif n > 0.25:
        return MOUNTAINS
    else:
        return PLAINS


def get_blended_height_params(world_x, world_z):
    """Get height parameters with smooth blending between biomes.
    
    Returns (base_height, amplitude, noise_scale, biome) tuple.
    Blends height parameters at biome boundaries for smooth transitions.
    """
    n = _biome_noise.noise2(world_x * BIOME_NOISE_SCALE,
                            world_z * BIOME_NOISE_SCALE)
    
    blend_width = 0.15  # width of transition zone
    
    # Desert-Plains boundary at -0.25
    # Plains-Mountains boundary at 0.25
    
    if n < -0.25 - blend_width:
        # Pure desert
        return DESERT.base_height, DESERT.amplitude, DESERT.noise_scale, DESERT
    elif n < -0.25 + blend_width:
        # Desert-Plains blend
        t = (n - (-0.25 - blend_width)) / (2 * blend_width)
        base = DESERT.base_height * (1 - t) + PLAINS.base_height * t
        amp = DESERT.amplitude * (1 - t) + PLAINS.amplitude * t
        ns = DESERT.noise_scale * (1 - t) + PLAINS.noise_scale * t
        biome = PLAINS if t > 0.5 else DESERT
        return base, amp, ns, biome
    elif n < 0.25 - blend_width:
        # Pure plains
        return PLAINS.base_height, PLAINS.amplitude, PLAINS.noise_scale, PLAINS
    elif n < 0.25 + blend_width:
        # Plains-Mountains blend
        t = (n - (0.25 - blend_width)) / (2 * blend_width)
        base = PLAINS.base_height * (1 - t) + MOUNTAINS.base_height * t
        amp = PLAINS.amplitude * (1 - t) + MOUNTAINS.amplitude * t
        ns = PLAINS.noise_scale * (1 - t) + MOUNTAINS.noise_scale * t
        biome = MOUNTAINS if t > 0.5 else PLAINS
        return base, amp, ns, biome
    else:
        # Pure mountains
        return MOUNTAINS.base_height, MOUNTAINS.amplitude, MOUNTAINS.noise_scale, MOUNTAINS
