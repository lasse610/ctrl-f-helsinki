/**
 * WebGL2 renderers:
 * 1. `AerialCompositor` — GPU-accelerated aerial WebP tile compositor with smooth fade-in
 *    (falls back cleanly to Canvas 2D if WebGL2 is unavailable).
 * 2. `HeatRenderer` — WebGL2 bioluminescent point-splat heatmap over 15k pre-projected points.
 */

import { mercViewportOffset } from './geo.js';
import type { AerialLook, Camera, TileEntry } from './types.js';

export const AERIAL_LOOK_FILTERS: Record<AerialLook, string> = {
  crisp: 'brightness(1.06) contrast(1.08) saturate(1.12)',
  vivid: 'brightness(1.12) contrast(1.12) saturate(1.26)',
  dark: 'brightness(0.76) contrast(1.14) saturate(0.90)',
  raw: 'none',
};

function compileProgram(
  gl: WebGL2RenderingContext,
  vsSource: string,
  fsSource: string,
): WebGLProgram | null {
  const compile = (type: number, src: string): WebGLShader | null => {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  };
  const vs = compile(gl.VERTEX_SHADER, vsSource);
  const fs = compile(gl.FRAGMENT_SHADER, fsSource);
  if (!vs || !fs) return null;

  const prog = gl.createProgram();
  if (!prog) return null;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

export class AerialCompositor {
  private readonly gl: WebGL2RenderingContext | null;
  private readonly ctx2d: CanvasRenderingContext2D | null;
  private readonly prog: WebGLProgram | null = null;
  private readonly quadBuf: WebGLBuffer | null = null;
  private readonly uRect: WebGLUniformLocation | null = null;
  private readonly uAlpha: WebGLUniformLocation | null = null;

  constructor(private readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: false,
      premultipliedAlpha: true,
      powerPreference: 'high-performance',
    });
    if (gl) {
      const prog = compileProgram(
        gl,
        `#version 300 es
         in vec2 a_p;
         uniform vec4 u_rect;
         out vec2 v_uv;
         void main() {
           v_uv = a_p;
           vec2 px = u_rect.xy + a_p * u_rect.zw;
           gl_Position = vec4(px * 2.0 - 1.0, 0.0, 1.0);
           gl_Position.y = -gl_Position.y;
         }`,
        `#version 300 es
         precision mediump float;
         in vec2 v_uv;
         uniform sampler2D u_tex;
         uniform float u_alpha;
         out vec4 o;
         void main() {
           vec4 c = texture(u_tex, v_uv);
           o = vec4(c.rgb * u_alpha, c.a * u_alpha);
         }`,
      );
      if (prog) {
        this.gl = gl;
        this.ctx2d = null;
        this.prog = prog;
        this.quadBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
        gl.bufferData(
          gl.ARRAY_BUFFER,
          new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
          gl.STATIC_DRAW,
        );
        this.uRect = gl.getUniformLocation(prog, 'u_rect');
        this.uAlpha = gl.getUniformLocation(prog, 'u_alpha');
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        return;
      }
    }
    this.gl = null;
    this.ctx2d = canvas.getContext('2d');
  }

  resize(pixelWidth: number, pixelHeight: number, dpr: number): void {
    this.canvas.width = pixelWidth;
    this.canvas.height = pixelHeight;
    if (this.ctx2d) this.ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  setLook(look: AerialLook): void {
    this.canvas.style.filter = AERIAL_LOOK_FILTERS[look];
  }

  beginFrame(): void {
    if (this.gl && this.prog && this.quadBuf) {
      const gl = this.gl;
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(this.prog);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
      const loc = gl.getAttribLocation(this.prog, 'a_p');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    } else if (this.ctx2d) {
      this.ctx2d.clearRect(0, 0, this.canvas.clientWidth, this.canvas.clientHeight);
    }
  }

  drawTile(
    entry: TileEntry,
    sx: number,
    sy: number,
    size: number,
    alpha: number,
    viewWidth: number,
    viewHeight: number,
  ): void {
    if (!entry.ok) return;
    if (this.gl) {
      const gl = this.gl;
      if (!entry.tex) {
        if (!entry.img) return;
        const tex = gl.createTexture();
        if (!tex) return;
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, entry.img);
        entry.tex = tex;
        entry.img.close();
        entry.img = null;
      } else {
        gl.bindTexture(gl.TEXTURE_2D, entry.tex);
      }
      gl.uniform4f(
        this.uRect,
        sx / viewWidth,
        sy / viewHeight,
        (size + 0.5) / viewWidth,
        (size + 0.5) / viewHeight,
      );
      gl.uniform1f(this.uAlpha, alpha);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else if (this.ctx2d && entry.img) {
      this.ctx2d.globalAlpha = alpha;
      this.ctx2d.drawImage(entry.img, sx, sy, size + 0.5, size + 0.5);
      this.ctx2d.globalAlpha = 1;
    }
  }

  releaseTile(entry: TileEntry): void {
    if (entry.tex && this.gl) {
      this.gl.deleteTexture(entry.tex);
      entry.tex = null;
    }
    if (entry.img) {
      entry.img.close();
      entry.img = null;
    }
  }
}

export class HeatRenderer {
  private readonly gl: WebGL2RenderingContext | null;
  private readonly prog: WebGLProgram | null = null;
  private readonly buf: WebGLBuffer | null = null;
  private readonly uniforms: {
    res: WebGLUniformLocation | null;
    vp: WebGLUniformLocation | null;
    th: WebGLUniformLocation | null;
    ps: WebGLUniformLocation | null;
    op: WebGLUniformLocation | null;
  } | null = null;
  private count = 0;

  constructor(private readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: false,
      premultipliedAlpha: true,
    });
    if (!gl) {
      this.gl = null;
      return;
    }
    const prog = compileProgram(
      gl,
      `#version 300 es
       precision highp float;
       in vec3 a_pt;
       uniform vec2 u_res;
       uniform vec3 u_vp;
       uniform float u_th;
       uniform float u_ps;
       out float v_i;
       void main() {
         if (a_pt.z < u_th) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; v_i = 0.0; return; }
         vec2 p = a_pt.xy * u_vp.z + u_vp.xy;
         gl_Position = vec4((p.x / u_res.x) * 2.0 - 1.0, 1.0 - (p.y / u_res.y) * 2.0, 0.0, 1.0);
         v_i = clamp((a_pt.z - u_th) / max(0.05, 1.0 - u_th), 0.12, 1.0);
         gl_PointSize = u_ps * (0.7 + 0.65 * v_i);
       }`,
      `#version 300 es
       precision highp float;
       in float v_i;
       uniform float u_op;
       out vec4 o;
       void main() {
         vec2 d = gl_PointCoord - 0.5;
         float r2 = dot(d, d);
         if (r2 > 0.25) discard;
         float g = exp(-r2 * 15.0) * v_i * u_op;
         vec3 c = mix(vec3(0.05, 0.72, 0.92), vec3(0.24, 0.91, 0.55), smoothstep(0.0, 0.55, v_i));
         c = mix(c, vec3(0.95, 1.0, 0.78), smoothstep(0.65, 1.0, v_i));
         o = vec4(c * g, g);
       }`,
    );
    if (!prog) {
      this.gl = null;
      return;
    }
    this.gl = gl;
    this.prog = prog;
    this.buf = gl.createBuffer();
    this.uniforms = {
      res: gl.getUniformLocation(prog, 'u_res'),
      vp: gl.getUniformLocation(prog, 'u_vp'),
      th: gl.getUniformLocation(prog, 'u_th'),
      ps: gl.getUniformLocation(prog, 'u_ps'),
      op: gl.getUniformLocation(prog, 'u_op'),
    };
  }

  resize(pixelWidth: number, pixelHeight: number): void {
    this.canvas.width = pixelWidth;
    this.canvas.height = pixelHeight;
  }

  upload(data: Float32Array, count: number): void {
    this.count = count;
    if (!this.gl || !this.buf) return;
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.buf);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, data, this.gl.STATIC_DRAW);
  }

  clear(): void {
    this.count = 0;
    if (!this.gl) return;
    this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    this.gl.clearColor(0, 0, 0, 0);
    this.gl.clear(this.gl.COLOR_BUFFER_BIT);
  }

  draw(cam: Camera, threshold: number): void {
    if (!this.gl || !this.prog || !this.buf || !this.uniforms) return;
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (this.count === 0) return;

    const fade = cam.zoom >= 17.6 ? 0.0 : cam.zoom >= 16.0 ? (17.6 - cam.zoom) / 1.6 : 1.0;
    if (fade <= 0.01) return;

    const dpr = window.devicePixelRatio || 1;
    const { worldPx, ox, oy } = mercViewportOffset(cam);
    const pointSize = Math.max(10, Math.min(48, 12 + (cam.zoom - 11) * 4.5)) * dpr;
    const opacity = (cam.zoom < 13.8 ? 0.42 : 0.34) * fade;

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(this.prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    const loc = gl.getAttribLocation(this.prog, 'a_pt');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    gl.uniform2f(this.uniforms.res, cam.width, cam.height);
    gl.uniform3f(this.uniforms.vp, ox, oy, worldPx);
    gl.uniform1f(this.uniforms.th, threshold);
    gl.uniform1f(this.uniforms.ps, pointSize);
    gl.uniform1f(this.uniforms.op, opacity);
    gl.drawArrays(gl.POINTS, 0, this.count);
  }
}
