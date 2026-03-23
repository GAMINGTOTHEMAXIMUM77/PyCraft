# Python Minecraft Clone (Vulkan)

A fully-featured Minecraft clone written in Python using WebGPU (Vulkan backend) for rendering.

## Features

- **Multi-chunk procedural world** with biomes (Plains, Desert, Mountains)
- **Tree generation** in Plains and Mountain biomes (oak-style trees with wood trunks and leaf canopies)
- **9 block types**: Air, Grass, Dirt, Stone, Sand, Water, Wood, Leaves, Cobblestone
- **Textured blocks** with procedural texture atlas (16x16 pixel art)
- **Face-based lighting** with directional shading
- **Water** with transparency, swimming, and underwater fog
- **Distance fog** that blends to sky color
- **Physics engine** with gravity, jumping, and AABB collision detection
- **Block breaking and placing** with raycasting
- **7-slot hotbar** with all placeable block types
- **Block highlight** wireframe around targeted block
- **Save/Load system** - world auto-saves on quit and auto-loads on start
- **Pause menu** - ESC to pause with Resume/Quit buttons
- **Frustum culling** for optimized rendering
- **Greedy meshing** for reduced vertex count
- **Threaded chunk generation** for smooth loading
- **Render distance**: 8 chunks (configurable)

## Controls

| Key | Action |
|-----|--------|
| W/A/S/D | Move forward/left/back/right |
| Mouse | Look around |
| Space | Jump |
| Q/E | Fly up/down (creative fly) |
| Left Click | Break block |
| Right Click | Place block |
| 1-7 | Select block type |
| Scroll Wheel | Cycle through hotbar |
| ESC | Pause menu (when playing) |
| Click Window | Capture mouse |

## Block Types

| Slot | Block | Description |
|------|-------|-------------|
| 1 | Grass | Green top, dirt sides |
| 2 | Dirt | Brown earth |
| 3 | Stone | Grey rock |
| 4 | Sand | Tan/beige |
| 5 | Wood | Log with bark texture |
| 6 | Leaves | Semi-transparent foliage |
| 7 | Cobblestone | Grey cobbled stone |

## Requirements

- Python 3.8+
- GPU with Vulkan support
- Linux (tested on Ubuntu)

## Installation

```bash
pip install -r requirements.txt
```

## Running

```bash
cd minecraft_clone
python -m minecraft
```

## Save System

- **Auto-save**: World automatically saves when you quit (ESC → Quit or close window)
- **Auto-load**: If a save file exists, it loads automatically on start
- Save files are stored in `saves/world.dat`
- Only modified chunks are saved (efficient storage)
- Player position, camera angle, and inventory state are preserved

## Architecture

```
minecraft_clone/
├── minecraft/
│   ├── __init__.py
│   ├── __main__.py          # Entry point
│   ├── app.py               # Main game loop
│   ├── player/
│   │   ├── camera.py        # First-person camera
│   │   ├── player.py        # Physics, movement, interaction
│   │   └── inventory.py     # Hotbar management
│   ├── world/
│   │   ├── block.py         # Block type definitions
│   │   ├── chunk.py         # Chunk meshing (greedy)
│   │   ├── world.py         # Multi-chunk manager
│   │   ├── world_gen.py     # Terrain + tree generation
│   │   └── biomes.py        # Biome system
│   ├── rendering/
│   │   ├── renderer.py      # WebGPU/Vulkan renderer
│   │   ├── textures.py      # Procedural texture atlas
│   │   └── mesh.py          # Mesh utilities
│   ├── ui/
│   │   ├── hud.py           # HUD overlay (crosshair, hotbar, FPS)
│   │   └── pause_menu.py    # Pause menu overlay
│   └── utils/
│       ├── constants.py     # Game constants
│       ├── math_helpers.py  # Vector math, raycasting
│       ├── frustum.py       # View frustum culling
│       └── save_load.py     # World persistence
├── saves/                   # World save files
├── requirements.txt
└── README.md
```

## Performance

- **Frustum culling**: Only visible chunks are rendered
- **Greedy meshing**: Reduces vertex count by merging adjacent faces
- **Threaded generation**: Chunks generate in background threads
- **Mesh caching**: Chunk meshes only rebuild when modified
- **Target**: 80+ FPS with 8-chunk render distance
