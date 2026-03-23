"""Vulkan rendering via wgpu (WebGPU over Vulkan backend).

Supports textured blocks with atlas, face-based lighting, distance fog,
semi-transparent water rendering, and frustum culling.
Leaves use alpha-test (discard) with depth writing for proper opacity.
"""
import numpy as np
import wgpu
from wgpu.backends.wgpu_native._api import GPUCanvasContext

from minecraft.utils.constants import (
    WINDOW_WIDTH, WINDOW_HEIGHT, RENDER_DISTANCE, CHUNK_SIZE,
    FOG_COLOR, FOG_START_FACTOR, FOG_END_FACTOR,
)
from minecraft.rendering.mesh import Mesh
from minecraft.rendering.textures import generate_texture_atlas, NUM_TEXTURES, TEX_SIZE
from minecraft.utils.frustum import Frustum

# ── WGSL Shaders ──────────────────────────────────────────

WORLD_SHADER = """
struct Uniforms {
    mvp: mat4x4<f32>,
    camera_fog: vec4<f32>,
    fog_color: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var atlas_texture: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv_texid: vec3<f32>,
    @location(2) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv_texid: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = uniforms.mvp * vec4<f32>(in.position, 1.0);
    out.uv_texid = in.uv_texid;
    out.normal = in.normal;
    out.world_pos = in.position;
    return out;
}

const NUM_TEX: f32 = """ + str(float(NUM_TEXTURES)) + """;
const FOG_START_FRAC: f32 = """ + str(FOG_START_FACTOR) + """;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex_id = in.uv_texid.z;
    var u = fract(in.uv_texid.x);
    var v = fract(in.uv_texid.y);
    if (in.uv_texid.x > 0.0 && u == 0.0) { u = 1.0; }
    if (in.uv_texid.y > 0.0 && v == 0.0) { v = 1.0; }

    let atlas_u = (tex_id + u) / NUM_TEX;
    let atlas_v = v;

    let tex_color = textureSample(atlas_texture, atlas_sampler, vec2<f32>(atlas_u, atlas_v));

    // Alpha test: discard transparent pixels (leaves gaps, etc.)
    if (tex_color.a < 0.5) {
        discard;
    }

    // Simple directional lighting
    var light: f32;
    let ny = in.normal.y;
    let nx = abs(in.normal.x);
    if (ny > 0.5) {
        light = 1.0;
    } else if (ny < -0.5) {
        light = 0.5;
    } else if (nx > 0.5) {
        light = 0.8;
    } else {
        light = 0.7;
    }

    let lit_color = tex_color.rgb * light;

    let fog_col = uniforms.fog_color.rgb;
    let dist = distance(in.world_pos, uniforms.camera_fog.xyz);
    let fog_end = uniforms.camera_fog.w;
    let fog_start = fog_end * FOG_START_FRAC;
    let fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
    let final_color = mix(lit_color, fog_col, fog_factor);

    return vec4<f32>(final_color, 1.0);
}
"""

WATER_SHADER = """
struct Uniforms {
    mvp: mat4x4<f32>,
    camera_fog: vec4<f32>,
    fog_color: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var atlas_texture: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv_texid: vec3<f32>,
    @location(2) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv_texid: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = uniforms.mvp * vec4<f32>(in.position, 1.0);
    out.uv_texid = in.uv_texid;
    out.normal = in.normal;
    out.world_pos = in.position;
    return out;
}

const NUM_TEX: f32 = """ + str(float(NUM_TEXTURES)) + """;
const FOG_START_FRAC: f32 = """ + str(FOG_START_FACTOR) + """;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex_id = in.uv_texid.z;
    var u = fract(in.uv_texid.x);
    var v = fract(in.uv_texid.y);
    if (in.uv_texid.x > 0.0 && u == 0.0) { u = 1.0; }
    if (in.uv_texid.y > 0.0 && v == 0.0) { v = 1.0; }

    let atlas_u = (tex_id + u) / NUM_TEX;
    let atlas_v = v;

    let tex_color = textureSample(atlas_texture, atlas_sampler, vec2<f32>(atlas_u, atlas_v));

    var light: f32;
    let ny = in.normal.y;
    if (ny > 0.5) {
        light = 1.0;
    } else if (ny < -0.5) {
        light = 0.5;
    } else if (abs(in.normal.x) > 0.5) {
        light = 0.8;
    } else {
        light = 0.7;
    }

    let lit_color = tex_color.rgb * light;

    let fog_col = uniforms.fog_color.rgb;
    let dist = distance(in.world_pos, uniforms.camera_fog.xyz);
    let fog_end = uniforms.camera_fog.w;
    let fog_start = fog_end * FOG_START_FRAC;
    let fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
    let final_color = mix(lit_color, fog_col, fog_factor);

    return vec4<f32>(final_color, tex_color.a);
}
"""

CROSSHAIR_SHADER = """
struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) color: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = vec4<f32>(in.position, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 0.8);
}
"""

HIGHLIGHT_SHADER = """
struct Uniforms {
    mvp: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = uniforms.mvp * vec4<f32>(in.position, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 0.6);
}
"""


class Renderer:
    """Handles all wgpu/Vulkan rendering for multi-chunk world with textures."""

    def __init__(self, present_info, physical_size):
        self.context = GPUCanvasContext(present_info)
        self.context._physical_size = physical_size

        self.adapter = wgpu.gpu.request_adapter_sync(
            power_preference="high-performance"
        )
        self.device = self.adapter.request_device_sync()

        self.format = "bgra8unorm-srgb"

        self.context.configure(
            device=self.device,
            format=self.format,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            alpha_mode="opaque",
        )

        self.depth_texture = self.device.create_texture(
            size=(physical_size[0], physical_size[1], 1),
            format="depth24plus",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        self.depth_view = self.depth_texture.create_view()

        self.uniform_buffer = self.device.create_buffer(
            size=96, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )

        self._create_texture_atlas()

        self._build_world_pipeline()
        self._build_water_pipeline()
        self._build_crosshair_pipeline()
        self._build_highlight_pipeline()

        self.chunk_buffers = {}

        self.highlight_vb = None
        self.highlight_vertex_count = 0

        self.hud_vb = None
        self.hud_vertex_count = 0

        self.fog_end = RENDER_DISTANCE * CHUNK_SIZE * FOG_END_FACTOR

        # Frustum culling
        self.frustum = Frustum()

    def _create_texture_atlas(self):
        atlas_data = generate_texture_atlas()
        atlas_height, atlas_width = atlas_data.shape[0], atlas_data.shape[1]

        self.atlas_texture = self.device.create_texture(
            size=(atlas_width, atlas_height, 1),
            format="rgba8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )

        self.device.queue.write_texture(
            {"texture": self.atlas_texture},
            atlas_data.tobytes(),
            {"bytes_per_row": atlas_width * 4, "rows_per_image": atlas_height},
            (atlas_width, atlas_height, 1),
        )

        self.atlas_view = self.atlas_texture.create_view()

        self.atlas_sampler = self.device.create_sampler(
            mag_filter="nearest",
            min_filter="nearest",
            address_mode_u="clamp-to-edge",
            address_mode_v="clamp-to-edge",
        )

    def _create_bind_group_layout_and_group(self):
        """Shared bind group layout/group for world and water pipelines."""
        bind_group_layout = self.device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                    "buffer": {"type": "uniform"},
                },
                {
                    "binding": 1,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "texture": {"sample_type": "float", "view_dimension": "2d"},
                },
                {
                    "binding": 2,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "sampler": {"type": "filtering"},
                },
            ]
        )

        bind_group = self.device.create_bind_group(
            layout=bind_group_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self.uniform_buffer, "offset": 0, "size": 96}},
                {"binding": 1, "resource": self.atlas_view},
                {"binding": 2, "resource": self.atlas_sampler},
            ]
        )

        return bind_group_layout, bind_group

    _VERTEX_BUFFERS = [{
        "array_stride": 9 * 4,
        "step_mode": "vertex",
        "attributes": [
            {"format": "float32x3", "offset": 0, "shader_location": 0},
            {"format": "float32x3", "offset": 12, "shader_location": 1},
            {"format": "float32x3", "offset": 24, "shader_location": 2},
        ],
    }]

    def _build_world_pipeline(self):
        shader = self.device.create_shader_module(code=WORLD_SHADER)

        bgl, bg = self._create_bind_group_layout_and_group()
        self.world_bind_group = bg

        pipeline_layout = self.device.create_pipeline_layout(
            bind_group_layouts=[bgl]
        )

        self.world_pipeline = self.device.create_render_pipeline(
            layout=pipeline_layout,
            vertex={"module": shader, "entry_point": "vs_main", "buffers": self._VERTEX_BUFFERS},
            primitive={"topology": "triangle-list", "cull_mode": "back", "front_face": "ccw"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": True, "depth_compare": "less"},
            fragment={"module": shader, "entry_point": "fs_main", "targets": [{"format": self.format}]},
        )

    def _build_water_pipeline(self):
        shader = self.device.create_shader_module(code=WATER_SHADER)

        bgl, bg = self._create_bind_group_layout_and_group()
        self.water_bind_group = bg

        pipeline_layout = self.device.create_pipeline_layout(
            bind_group_layouts=[bgl]
        )

        self.water_pipeline = self.device.create_render_pipeline(
            layout=pipeline_layout,
            vertex={"module": shader, "entry_point": "vs_main", "buffers": self._VERTEX_BUFFERS},
            primitive={"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "less"},
            fragment={
                "module": shader,
                "entry_point": "fs_main",
                "targets": [{
                    "format": self.format,
                    "blend": {
                        "color": {
                            "src_factor": "src-alpha",
                            "dst_factor": "one-minus-src-alpha",
                            "operation": "add",
                        },
                        "alpha": {
                            "src_factor": "one",
                            "dst_factor": "zero",
                            "operation": "add",
                        },
                    },
                }],
            },
        )

    def _build_highlight_pipeline(self):
        shader = self.device.create_shader_module(code=HIGHLIGHT_SHADER)

        bind_group_layout = self.device.create_bind_group_layout(
            entries=[{
                "binding": 0,
                "visibility": wgpu.ShaderStage.VERTEX,
                "buffer": {"type": "uniform"},
            }]
        )

        self.highlight_bind_group = self.device.create_bind_group(
            layout=bind_group_layout,
            entries=[{
                "binding": 0,
                "resource": {"buffer": self.uniform_buffer, "offset": 0, "size": 64},
            }]
        )

        pipeline_layout = self.device.create_pipeline_layout(
            bind_group_layouts=[bind_group_layout]
        )

        self.highlight_pipeline = self.device.create_render_pipeline(
            layout=pipeline_layout,
            vertex={
                "module": shader,
                "entry_point": "vs_main",
                "buffers": [{
                    "array_stride": 9 * 4,
                    "step_mode": "vertex",
                    "attributes": [
                        {"format": "float32x3", "offset": 0, "shader_location": 0},
                        {"format": "float32x3", "offset": 12, "shader_location": 1},
                        {"format": "float32x3", "offset": 24, "shader_location": 2},
                    ],
                }],
            },
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "less-equal"},
            fragment={
                "module": shader,
                "entry_point": "fs_main",
                "targets": [{
                    "format": self.format,
                    "blend": {
                        "color": {
                            "src_factor": "src-alpha",
                            "dst_factor": "one-minus-src-alpha",
                            "operation": "add",
                        },
                        "alpha": {
                            "src_factor": "one",
                            "dst_factor": "zero",
                            "operation": "add",
                        },
                    },
                }],
            },
        )

    def _build_crosshair_pipeline(self):
        shader = self.device.create_shader_module(code=CROSSHAIR_SHADER)

        pipeline_layout = self.device.create_pipeline_layout(bind_group_layouts=[])

        self.crosshair_pipeline = self.device.create_render_pipeline(
            layout=pipeline_layout,
            vertex={
                "module": shader,
                "entry_point": "vs_main",
                "buffers": [{
                    "array_stride": 5 * 4,
                    "step_mode": "vertex",
                    "attributes": [
                        {"format": "float32x2", "offset": 0, "shader_location": 0},
                        {"format": "float32x3", "offset": 8, "shader_location": 1},
                    ],
                }],
            },
            primitive={"topology": "triangle-list"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "always"},
            fragment={
                "module": shader,
                "entry_point": "fs_main",
                "targets": [{
                    "format": self.format,
                    "blend": {
                        "color": {
                            "src_factor": "src-alpha",
                            "dst_factor": "one-minus-src-alpha",
                            "operation": "add",
                        },
                        "alpha": {
                            "src_factor": "one",
                            "dst_factor": "zero",
                            "operation": "add",
                        },
                    },
                }],
            },
        )

    def update_chunk_buffer(self, chunk):
        key = (chunk.cx, chunk.cz)

        solid_vb, solid_vc = None, 0
        water_vb, water_vc = None, 0

        if chunk.mesh_vertices is not None and len(chunk.mesh_vertices) > 0:
            data = np.ascontiguousarray(
                chunk.mesh_vertices, dtype=np.float32
            ).flatten().tobytes()
            solid_vb = self.device.create_buffer_with_data(
                data=data, usage=wgpu.BufferUsage.VERTEX,
            )
            solid_vc = (chunk.mesh_vertices.shape[0]
                        if len(chunk.mesh_vertices.shape) == 2 else 0)

        if chunk.water_vertices is not None and len(chunk.water_vertices) > 0:
            data = np.ascontiguousarray(
                chunk.water_vertices, dtype=np.float32
            ).flatten().tobytes()
            water_vb = self.device.create_buffer_with_data(
                data=data, usage=wgpu.BufferUsage.VERTEX,
            )
            water_vc = (chunk.water_vertices.shape[0]
                        if len(chunk.water_vertices.shape) == 2 else 0)

        if solid_vc > 0 or water_vc > 0:
            self.chunk_buffers[key] = (solid_vb, solid_vc, water_vb, water_vc)
        else:
            self.chunk_buffers.pop(key, None)

    def remove_chunk_buffer(self, cx, cz):
        self.chunk_buffers.pop((cx, cz), None)

    def update_hud(self, hud_data):
        if hud_data is None or len(hud_data) == 0:
            self.hud_vertex_count = 0
            return
        self.hud_vb = self.device.create_buffer_with_data(
            data=hud_data.tobytes(),
            usage=wgpu.BufferUsage.VERTEX,
        )
        self.hud_vertex_count = len(hud_data) // 5

    def update_highlight(self, highlight_data):
        if highlight_data is None or len(highlight_data) == 0:
            self.highlight_vertex_count = 0
            return
        self.highlight_vb = self.device.create_buffer_with_data(
            data=highlight_data.tobytes(),
            usage=wgpu.BufferUsage.VERTEX,
        )
        self.highlight_vertex_count = len(highlight_data) // 9

    UNDERWATER_FOG_COLOR = (0.1, 0.25, 0.55)
    UNDERWATER_FOG_END_FACTOR = 0.25

    def render(self, vp_matrix, camera_pos, underwater=False):
        """Render a frame with frustum culling, fog, and water."""
        self.frustum.update(vp_matrix)

        if underwater:
            fog_color = self.UNDERWATER_FOG_COLOR
            fog_end = RENDER_DISTANCE * CHUNK_SIZE * self.UNDERWATER_FOG_END_FACTOR
        else:
            fog_color = FOG_COLOR
            fog_end = self.fog_end

        mvp_data = np.ascontiguousarray(vp_matrix.T, dtype=np.float32)
        camera_fog = np.array([
            camera_pos[0], camera_pos[1], camera_pos[2], fog_end
        ], dtype=np.float32)
        fog_color_data = np.array([
            fog_color[0], fog_color[1], fog_color[2], 0.0
        ], dtype=np.float32)

        uniform_data = np.concatenate([
            mvp_data.flatten(), camera_fog, fog_color_data
        ]).tobytes()
        self.device.queue.write_buffer(self.uniform_buffer, 0, uniform_data)

        try:
            texture = self.context.get_current_texture()
        except Exception:
            return
        texture_view = texture.create_view()

        encoder = self.device.create_command_encoder()

        render_pass = encoder.begin_render_pass(
            color_attachments=[{
                "view": texture_view,
                "load_op": "clear",
                "store_op": "store",
                "clear_value": (fog_color[0], fog_color[1], fog_color[2], 1.0),
            }],
            depth_stencil_attachment={
                "view": self.depth_view,
                "depth_load_op": "clear",
                "depth_store_op": "store",
                "depth_clear_value": 1.0,
            },
        )

        # Pre-filter visible chunks once
        visible_chunks = []
        for key, buffers in list(self.chunk_buffers.items()):
            cx, cz = key
            if self.frustum.is_chunk_visible(cx, cz):
                visible_chunks.append(buffers)

        # 1. Draw solid chunk meshes (includes leaves with alpha test)
        render_pass.set_pipeline(self.world_pipeline)
        render_pass.set_bind_group(0, self.world_bind_group)
        for solid_vb, solid_vc, water_vb, water_vc in visible_chunks:
            if solid_vc > 0 and solid_vb:
                render_pass.set_vertex_buffer(0, solid_vb)
                render_pass.draw(solid_vc)

        # 2. Draw highlight
        if self.highlight_vertex_count > 0 and self.highlight_vb:
            render_pass.set_pipeline(self.highlight_pipeline)
            render_pass.set_bind_group(0, self.highlight_bind_group)
            render_pass.set_vertex_buffer(0, self.highlight_vb)
            render_pass.draw(self.highlight_vertex_count)

        # 3. Draw water (transparent, no depth write)
        render_pass.set_pipeline(self.water_pipeline)
        render_pass.set_bind_group(0, self.water_bind_group)
        for solid_vb, solid_vc, water_vb, water_vc in visible_chunks:
            if water_vc > 0 and water_vb:
                render_pass.set_vertex_buffer(0, water_vb)
                render_pass.draw(water_vc)

        # 4. Draw HUD overlay
        if self.hud_vertex_count > 0 and self.hud_vb:
            render_pass.set_pipeline(self.crosshair_pipeline)
            render_pass.set_vertex_buffer(0, self.hud_vb)
            render_pass.draw(self.hud_vertex_count)

        render_pass.end()
        self.device.queue.submit([encoder.finish()])
        self.context.present()

    def resize(self, width, height):
        if width <= 0 or height <= 0:
            return
        self.context._physical_size = (width, height)
        self.context._configure_screen_real()
        self.depth_texture = self.device.create_texture(
            size=(width, height, 1),
            format="depth24plus",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        self.depth_view = self.depth_texture.create_view()
