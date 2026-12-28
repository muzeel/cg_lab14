#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная работа № 14. Освещение.
Python + PyQt5 + PyOpenGL.
Ручной парсинг OBJ (с триангуляцией и нормалями), по-пиксельное освещение в шейдерах:
Phong, Toon Shading, Oren-Nayar.
"""

import sys
import os
import math
import ctypes
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QOpenGLWidget, QWidget, QVBoxLayout,
    QHBoxLayout, QGroupBox, QLabel, QSlider, QDoubleSpinBox, QComboBox,
    QCheckBox, QScrollArea
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QSurfaceFormat

from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image, ImageDraw

# Все сгенерированные .obj и .png кладём строго рядом с этим скриптом
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def res_path(filename):
    return os.path.join(BASE_DIR, filename)


# =============================================================================
# 1. РУЧНОЙ ПАРСЕР OBJ (с поддержкой квадов, отрицательных индексов, без vn)
# =============================================================================

class OBJParser:
    def __init__(self, filename):
        self.vertices = []
        self.normals = []
        self.texcoords = []
        self.faces = []
        self._parse(filename)

    def _resolve_index(self, idx, count):
        if idx < 0:
            return count + idx
        return idx - 1

    def _parse(self, filename):
        with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                tag = parts[0]
                if tag == 'v':
                    self.vertices.append(tuple(map(float, parts[1:4])))
                elif tag == 'vn':
                    self.normals.append(tuple(map(float, parts[1:4])))
                elif tag == 'vt':
                    self.texcoords.append(tuple(map(float, parts[1:3])))
                elif tag == 'f':
                    face = []
                    for token in parts[1:]:
                        indices = token.split('/')
                        v_idx = self._resolve_index(int(indices[0]), len(self.vertices))
                        vt_idx = None
                        vn_idx = None
                        if len(indices) > 1 and indices[1]:
                            vt_idx = self._resolve_index(int(indices[1]), len(self.texcoords))
                        if len(indices) > 2 and indices[2]:
                            vn_idx = self._resolve_index(int(indices[2]), len(self.normals))
                        face.append((v_idx, vt_idx, vn_idx))
                    if len(face) >= 3:
                        # Веерная триангуляция полигона (квады куба, крышки цилиндра и т.д.)
                        for i in range(1, len(face) - 1):
                            self.faces.append([face[0], face[i], face[i + 1]])

    def get_vertex_data(self):
        data = []
        for tri in self.faces:
            # Если в файле нет нормалей, считаем нормаль грани через векторное произведение
            computed_normal = None
            if any(vn_idx is None for _, _, vn_idx in tri):
                p0 = np.array(self.vertices[tri[0][0]], dtype=np.float32)
                p1 = np.array(self.vertices[tri[1][0]], dtype=np.float32)
                p2 = np.array(self.vertices[tri[2][0]], dtype=np.float32)
                n = np.cross(p1 - p0, p2 - p0)
                length = np.linalg.norm(n)
                computed_normal = tuple((n / length).tolist()) if length > 1e-8 else (0.0, 1.0, 0.0)

            for v_idx, vt_idx, vn_idx in tri:
                v = self.vertices[v_idx]
                if vn_idx is not None and vn_idx < len(self.normals):
                    n = self.normals[vn_idx]
                else:
                    n = computed_normal
                t = self.texcoords[vt_idx] if vt_idx is not None and vt_idx < len(self.texcoords) else (0.0, 0.0)
                data.extend(v)
                data.extend(n)
                data.extend(t)
        return np.array(data, dtype=np.float32)


# =============================================================================
# 2. ГЕНЕРАЦИЯ 6 РАЗНЫХ OBJ-МОДЕЛЕЙ (в папке со скриптом)
# =============================================================================

def _write_obj(filename, verts, normals, texcoords, faces):
    with open(filename, 'w', encoding='utf-8') as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for t in texcoords:
            f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        for face in faces:
            f.write("f " + " ".join(f"{a}/{b}/{c}" for a, b, c in face) + "\n")


def generate_all_models():
    # ---------------- 0. ПОЛ / ПОДИУМ ----------------
    pw, ph = 4.0, 4.0
    y_floor = -1.0
    floor_v = [
        (-pw, y_floor,  ph), ( pw, y_floor,  ph),
        ( pw, y_floor, -ph), (-pw, y_floor, -ph),
    ]
    floor_n = [(0.0, 1.0, 0.0)] * 4
    floor_t = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    floor_f = [
        [(1, 1, 1), (2, 2, 2), (3, 3, 3)],
        [(1, 1, 1), (3, 3, 3), (4, 4, 4)],
    ]
    _write_obj(res_path("floor.obj"), floor_v, floor_n, floor_t, floor_f)

    # ---------------- 1. КУБ ----------------
    cube_v = [
        (-0.5, -0.5,  0.5), ( 0.5, -0.5,  0.5), ( 0.5,  0.5,  0.5), (-0.5,  0.5,  0.5),
        ( 0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5,  0.5, -0.5), ( 0.5,  0.5, -0.5),
        ( 0.5, -0.5,  0.5), ( 0.5, -0.5, -0.5), ( 0.5,  0.5, -0.5), ( 0.5,  0.5,  0.5),
        (-0.5, -0.5, -0.5), (-0.5, -0.5,  0.5), (-0.5,  0.5,  0.5), (-0.5,  0.5, -0.5),
        (-0.5,  0.5,  0.5), ( 0.5,  0.5,  0.5), ( 0.5,  0.5, -0.5), (-0.5,  0.5, -0.5),
        (-0.5, -0.5, -0.5), ( 0.5, -0.5, -0.5), ( 0.5, -0.5,  0.5), (-0.5, -0.5,  0.5),
    ]
    cube_n = [
        (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1),
        (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1),
        (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0),
        (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0),
        (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0),
    ]
    cube_t = [(0, 0), (1, 0), (1, 1), (0, 1)] * 6
    cube_f = []
    for i in range(6):
        b = i * 4 + 1
        cube_f.append([(b, b, b), (b + 1, b + 1, b + 1), (b + 2, b + 2, b + 2)])
        cube_f.append([(b, b, b), (b + 2, b + 2, b + 2), (b + 3, b + 3, b + 3)])
    _write_obj(res_path("cube.obj"), cube_v, cube_n, cube_t, cube_f)

    # ---------------- 2. СФЕРА ----------------
    rings, sectors = 16, 24
    sph_v, sph_n, sph_t, sph_f = [], [], [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(sectors + 1):
            theta = 2 * math.pi * s / sectors
            x = math.sin(phi) * math.cos(theta)
            y = math.cos(phi)
            z = math.sin(phi) * math.sin(theta)
            sph_v.append((0.5 * x, 0.5 * y, 0.5 * z))
            sph_n.append((x, y, z))
            sph_t.append((s / sectors, 1.0 - r / rings))
    for r in range(rings):
        for s in range(sectors):
            i1 = r * (sectors + 1) + s + 1
            i2 = i1 + 1
            i3 = i1 + (sectors + 1)
            i4 = i3 + 1
            sph_f.append([(i1, i1, i1), (i2, i2, i2), (i3, i3, i3)])
            sph_f.append([(i2, i2, i2), (i4, i4, i4), (i3, i3, i3)])
    _write_obj(res_path("sphere.obj"), sph_v, sph_n, sph_t, sph_f)

    # ---------------- 3. ТОР ----------------
    R, r = 0.35, 0.15
    rings, sectors = 20, 24
    tor_v, tor_n, tor_t, tor_f = [], [], [], []
    for i in range(rings + 1):
        phi = 2 * math.pi * i / rings
        for j in range(sectors + 1):
            theta = 2 * math.pi * j / sectors
            x = (R + r * math.cos(theta)) * math.cos(phi)
            z = (R + r * math.cos(theta)) * math.sin(phi)
            y = r * math.sin(theta)
            nx = math.cos(theta) * math.cos(phi)
            nz = math.cos(theta) * math.sin(phi)
            ny = math.sin(theta)
            tor_v.append((x, y, z))
            tor_n.append((nx, ny, nz))
            tor_t.append((i / rings * 4, j / sectors))
    for i in range(rings):
        for j in range(sectors):
            i1 = i * (sectors + 1) + j + 1
            i2 = i1 + 1
            i3 = i1 + (sectors + 1)
            i4 = i3 + 1
            tor_f.append([(i1, i1, i1), (i2, i2, i2), (i3, i3, i3)])
            tor_f.append([(i2, i2, i2), (i4, i4, i4), (i3, i3, i3)])
    _write_obj(res_path("torus.obj"), tor_v, tor_n, tor_t, tor_f)

    # ---------------- 4. КОНУС ----------------
    sectors = 24
    R, H = 0.5, 1.0
    nl = math.sqrt(H * H + R * R)
    cone_v, cone_n, cone_t, cone_f = [], [], [], []
    for j in range(sectors + 1):
        theta = 2 * math.pi * j / sectors
        ct, st = math.cos(theta), math.sin(theta)
        cone_v.append((0.0, H / 2, 0.0))
        cone_n.append((H * ct / nl, R / nl, H * st / nl))
        cone_t.append((j / sectors, 1.0))
        cone_v.append((R * ct, -H / 2, R * st))
        cone_n.append((H * ct / nl, R / nl, H * st / nl))
        cone_t.append((j / sectors, 0.0))
    for j in range(sectors):
        a = j * 2 + 1
        b = a + 1
        c = a + 2
        d = a + 3
        cone_f.append([(b, b, b), (a, a, a), (d, d, d)])
        cone_f.append([(d, d, d), (a, a, a), (c, c, c)])
    center_idx = len(cone_v) + 1
    cone_v.append((0.0, -H / 2, 0.0))
    cone_n.append((0.0, -1.0, 0.0))
    cone_t.append((0.5, 0.5))
    base_start = len(cone_v) + 1
    for j in range(sectors + 1):
        theta = 2 * math.pi * j / sectors
        ct, st = math.cos(theta), math.sin(theta)
        cone_v.append((R * ct, -H / 2, R * st))
        cone_n.append((0.0, -1.0, 0.0))
        cone_t.append((0.5 + 0.5 * ct, 0.5 + 0.5 * st))
    for j in range(sectors):
        p0 = base_start + j
        p1 = p0 + 1
        cone_f.append([(center_idx, center_idx, center_idx), (p0, p0, p0), (p1, p1, p1)])
    _write_obj(res_path("cone.obj"), cone_v, cone_n, cone_t, cone_f)

    # ---------------- 5. ЦИЛИНДР ----------------
    sectors = 24
    R, H = 0.4, 1.0
    cyl_v, cyl_n, cyl_t, cyl_f = [], [], [], []
    for j in range(sectors + 1):
        theta = 2 * math.pi * j / sectors
        ct, st = math.cos(theta), math.sin(theta)
        cyl_v.append((R * ct, -H / 2, R * st))
        cyl_n.append((ct, 0.0, st))
        cyl_t.append((j / sectors, 0.0))
        cyl_v.append((R * ct, H / 2, R * st))
        cyl_n.append((ct, 0.0, st))
        cyl_t.append((j / sectors, 1.0))
    for j in range(sectors):
        b0 = j * 2 + 1
        t0 = b0 + 1
        b1 = b0 + 2
        t1 = b0 + 3
        cyl_f.append([(b0, b0, b0), (t0, t0, t0), (b1, b1, b1)])
        cyl_f.append([(b1, b1, b1), (t0, t0, t0), (t1, t1, t1)])
    # Верхняя крышка
    top_center = len(cyl_v) + 1
    cyl_v.append((0.0, H / 2, 0.0))
    cyl_n.append((0.0, 1.0, 0.0))
    cyl_t.append((0.5, 0.5))
    top_start = len(cyl_v) + 1
    for j in range(sectors + 1):
        theta = 2 * math.pi * j / sectors
        ct, st = math.cos(theta), math.sin(theta)
        cyl_v.append((R * ct, H / 2, R * st))
        cyl_n.append((0.0, 1.0, 0.0))
        cyl_t.append((0.5 + 0.5 * ct, 0.5 + 0.5 * st))
    for j in range(sectors):
        p0 = top_start + j
        p1 = p0 + 1
        cyl_f.append([(top_center, top_center, top_center), (p1, p1, p1), (p0, p0, p0)])
    # Нижняя крышка
    bot_center = len(cyl_v) + 1
    cyl_v.append((0.0, -H / 2, 0.0))
    cyl_n.append((0.0, -1.0, 0.0))
    cyl_t.append((0.5, 0.5))
    bot_start = len(cyl_v) + 1
    for j in range(sectors + 1):
        theta = 2 * math.pi * j / sectors
        ct, st = math.cos(theta), math.sin(theta)
        cyl_v.append((R * ct, -H / 2, R * st))
        cyl_n.append((0.0, -1.0, 0.0))
        cyl_t.append((0.5 + 0.5 * ct, 0.5 + 0.5 * st))
    for j in range(sectors):
        p0 = bot_start + j
        p1 = p0 + 1
        cyl_f.append([(bot_center, bot_center, bot_center), (p0, p0, p0), (p1, p1, p1)])
    _write_obj(res_path("cylinder.obj"), cyl_v, cyl_n, cyl_t, cyl_f)


# =============================================================================
# 3. КОНТРАСТНЫЕ ПРОЦЕДУРНЫЕ ТЕКСТУРЫ (всегда перезаписываются рядом со скриптом)
# =============================================================================

def generate_pattern_textures():
    def make_tex(name, drawer):
        img = Image.new("RGB", (128, 128), (240, 240, 240))
        d = ImageDraw.Draw(img)
        drawer(d)
        img.save(res_path(name))

    # Пол: контрастная сетка
    def draw_floor(d):
        for y in range(0, 128, 16):
            for x in range(0, 128, 16):
                col = (90, 95, 110) if ((x // 16 + y // 16) % 2 == 0) else (160, 170, 190)
                d.rectangle([x, y, x + 15, y + 15], fill=col)
        for i in range(0, 128, 16):
            d.line([(i, 0), (i, 127)], fill=(40, 45, 60), width=1)
            d.line([(0, i), (127, i)], fill=(40, 45, 60), width=1)
    make_tex("tex_floor.png", draw_floor)

    # Куб: красно-белая шахматка
    def draw_chess(d):
        for y in range(0, 128, 16):
            for x in range(0, 128, 16):
                col = (230, 40, 40) if ((x // 16 + y // 16) % 2 == 0) else (255, 245, 230)
                d.rectangle([x, y, x + 15, y + 15], fill=col)
    make_tex("tex_red.png", draw_chess)

    # Сфера: зелёные полосы + рамка
    def draw_stripes(d):
        for y in range(0, 128, 16):
            col = (30, 190, 60) if (y // 16) % 2 == 0 else (240, 255, 240)
            d.rectangle([0, y, 128, y + 15], fill=col)
        d.rectangle([0, 0, 127, 127], outline=(10, 70, 20), width=4)
    make_tex("tex_green.png", draw_stripes)

    # Тор: синие кирпичи
    def draw_bricks(d):
        for y in range(0, 128, 32):
            for x in range(0, 128, 64):
                off = 32 if (y // 32) % 2 == 1 else 0
                col = (40, 90, 240) if ((x + off) // 64 + y // 32) % 2 == 0 else (200, 225, 255)
                d.rectangle([x + off - 64, y, x + off + 63, y + 31], fill=col)
                d.rectangle([x + off - 64, y, x + off + 63, y + 31], outline=(10, 30, 110), width=2)
    make_tex("tex_blue.png", draw_bricks)

    # Конус: жёлто-коричневые кольца
    def draw_rings(d):
        for r in range(64, 0, -8):
            col = (255, 215, 30) if (r // 8) % 2 == 0 else (110, 70, 10)
            d.ellipse([64 - r, 64 - r, 64 + r, 64 + r], fill=col)
    make_tex("tex_yellow.png", draw_rings)

    # Цилиндр: фиолетовые горошины
    def draw_dots(d):
        for y in range(0, 128, 16):
            for x in range(0, 128, 16):
                col = (140, 30, 200) if ((x // 16 + y // 16) % 2 == 0) else (245, 210, 255)
                d.ellipse([x + 2, y + 2, x + 13, y + 13], fill=col)
    make_tex("tex_purple.png", draw_dots)


def load_texture(filename):
    img = Image.open(filename).transpose(Image.FLIP_TOP_BOTTOM)
    img_data = np.array(img.convert("RGBA"), dtype=np.uint8)
    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, img.width, img.height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, img_data)
    glGenerateMipmap(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


# =============================================================================
# 4. ШЕЙДЕРЫ
# =============================================================================

VERTEX_SHADER = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vTexCoord;

void main()
{
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = mat3(transpose(inverse(uModel))) * aNormal;
    vTexCoord = aTexCoord;
    gl_Position = uProjection * uView * worldPos;
}
"""

FRAGMENT_SHADER = """
#version 330 core

in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vTexCoord;

out vec4 FragColor;

uniform sampler2D uTexture;
uniform vec3 uViewPos;
uniform int uLightingModel; // 0 = Phong, 1 = Toon, 2 = Oren-Nayar

uniform float uShininess;
uniform float uRoughness;

struct PointLight {
    vec3 position;
    vec3 color;
    float intensity;
};
struct DirLight {
    vec3 direction;
    vec3 color;
    float intensity;
};
struct SpotLight {
    vec3 position;
    vec3 direction;
    vec3 color;
    float intensity;
    float innerCutOff;
    float outerCutOff;
};

uniform PointLight uPointLight;
uniform DirLight uDirLight;
uniform SpotLight uSpotLight;

uniform bool uUsePoint;
uniform bool uUseDir;
uniform bool uUseSpot;

// Возвращает vec2(diffuseFactor, specularFactor) для одного источника
vec2 evalModel(vec3 N, vec3 L, vec3 V)
{
    float NdotL = max(dot(N, L), 0.0);

    if (uLightingModel == 0) {
        // --- Phong ---
        vec3 reflectDir = reflect(-L, N);
        float spec = pow(max(dot(V, reflectDir), 0.0), uShininess);
        return vec2(NdotL, spec);
    }
    else if (uLightingModel == 1) {
        // --- Toon Shading ---
        float d = 0.0;
        if (NdotL > 0.75) d = 1.0;
        else if (NdotL > 0.35) d = 0.55;
        else if (NdotL > 0.05) d = 0.25;

        vec3 reflectDir = reflect(-L, N);
        float s = dot(V, reflectDir);
        float toonSpec = (s > 0.96 && NdotL > 0.2) ? 1.0 : 0.0;
        return vec2(d, toonSpec);
    }
    else {
        // --- Oren-Nayar ---
        if (NdotL <= 0.0) return vec2(0.0, 0.0);
        float NdotV = max(dot(N, V), 0.0);
        float LdotV = max(dot(L, V), 0.0);

        float sigma2 = uRoughness * uRoughness;
        float A = 1.0 - 0.5 * sigma2 / (sigma2 + 0.33);
        float B = 0.45 * sigma2 / (sigma2 + 0.09);

        float s = LdotV - NdotL * NdotV;
        float t = (s > 0.0) ? max(NdotL, NdotV) : 1.0;
        float diff = NdotL * (A + B * s / t);
        return vec2(diff, 0.0);
    }
}

void main()
{
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uViewPos - vWorldPos);

    vec3 diffuseSum = vec3(0.0);
    vec3 specularSum = vec3(0.0);

    if (uUsePoint) {
        vec3 toLight = uPointLight.position - vWorldPos;
        float dist = length(toLight);
        vec3 L = toLight / max(dist, 0.0001);
        float atten = 1.0 / (1.0 + 0.07 * dist + 0.02 * dist * dist);
        vec2 r = evalModel(N, L, V);
        float inten = uPointLight.intensity * atten;
        diffuseSum += r.x * uPointLight.color * inten;
        specularSum += r.y * uPointLight.color * inten;
    }

    if (uUseDir) {
        vec3 L = normalize(-uDirLight.direction);
        vec2 r = evalModel(N, L, V);
        diffuseSum += r.x * uDirLight.color * uDirLight.intensity;
        specularSum += r.y * uDirLight.color * uDirLight.intensity;
    }

    if (uUseSpot) {
        vec3 toLight = uSpotLight.position - vWorldPos;
        float dist = length(toLight);
        vec3 L = toLight / max(dist, 0.0001);
        float theta = dot(L, normalize(-uSpotLight.direction));
        float eps = max(uSpotLight.innerCutOff - uSpotLight.outerCutOff, 0.0001);
        float spotFactor = smoothstep(0.0, 1.0, clamp((theta - uSpotLight.outerCutOff) / eps, 0.0, 1.0));
        float atten = 1.0 / (1.0 + 0.07 * dist + 0.02 * dist * dist);
        vec2 r = evalModel(N, L, V);
        float inten = uSpotLight.intensity * spotFactor * atten;
        diffuseSum += r.x * uSpotLight.color * inten;
        specularSum += r.y * uSpotLight.color * inten;
    }

    vec4 texColor = texture(uTexture, vTexCoord);
    vec3 ambient = texColor.rgb * 0.12;
    vec3 diffuse = texColor.rgb * diffuseSum;
    vec3 finalColor = ambient + diffuse + specularSum;

    // Без tone mapping и гаммы — чтобы чётко читались текстуры и ступени Toon
    FragColor = vec4(clamp(finalColor, 0.0, 1.0), 1.0);
}
"""


# =============================================================================
# 5. ОБЪЕКТ СЦЕНЫ
# =============================================================================

class SceneObject:
    def __init__(self, obj_filename, texture_filename, model_matrix,
                 lighting_model=0, shininess=32.0, roughness=0.5):
        self.lighting_model = lighting_model
        self.shininess = shininess
        self.roughness = roughness

        parser = OBJParser(obj_filename)
        vertex_data = parser.get_vertex_data()
        self.vertex_count = len(vertex_data) // 8

        self.VAO = glGenVertexArrays(1)
        self.VBO = glGenBuffers(1)
        glBindVertexArray(self.VAO)
        glBindBuffer(GL_ARRAY_BUFFER, self.VBO)
        glBufferData(GL_ARRAY_BUFFER, vertex_data.nbytes, vertex_data, GL_STATIC_DRAW)

        stride = 8 * 4
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(6 * 4))
        glEnableVertexAttribArray(2)
        glBindVertexArray(0)

        self.texture = load_texture(texture_filename)
        self.model_matrix = model_matrix

    def draw(self, program):
        glUniformMatrix4fv(glGetUniformLocation(program, "uModel"), 1, GL_TRUE,
                           self.model_matrix.astype(np.float32))
        glUniform1i(glGetUniformLocation(program, "uLightingModel"), self.lighting_model)
        glUniform1f(glGetUniformLocation(program, "uShininess"), self.shininess)
        glUniform1f(glGetUniformLocation(program, "uRoughness"), self.roughness)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glUniform1i(glGetUniformLocation(program, "uTexture"), 0)

        glBindVertexArray(self.VAO)
        glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)
        glBindVertexArray(0)


# =============================================================================
# 6. OPENGL-ВИДЖЕТ
# =============================================================================

class GLWidget(QOpenGLWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.program = None
        self.objects = []

        self.camera_target = np.array([0.0, -0.1, 0.0], dtype=np.float32)
        self.distance = 7.2
        self.rot_x = 0.40
        self.rot_y = 0.15
        self.camera_pos = np.zeros(3, dtype=np.float32)
        self._update_camera()
        self.last_mouse_pos = None

        self.point_light = {
            'pos': np.array([2.6, 2.6, 2.4], dtype=np.float32),
            'color': np.array([1.0, 0.90, 0.75], dtype=np.float32),
            'intensity': 1.3,
            'enabled': True
        }
        self.dir_light = {
            'dir': np.array([-0.4, -1.0, -0.6], dtype=np.float32),
            'color': np.array([0.8, 0.9, 1.0], dtype=np.float32),
            'intensity': 0.55,
            'enabled': True
        }
        self.spot_light = {
            'pos': np.array([0.0, 4.2, 3.2], dtype=np.float32),
            'dir': np.array([0.0, -1.0, -0.7], dtype=np.float32),
            'color': np.array([1.0, 0.95, 0.85], dtype=np.float32),
            'intensity': 1.6,
            'inner': math.cos(math.radians(18)),
            'outer': math.cos(math.radians(32)),
            'enabled': True
        }

    def _update_camera(self):
        cx = self.distance * math.cos(self.rot_x) * math.sin(self.rot_y)
        cy = self.distance * math.sin(self.rot_x)
        cz = self.distance * math.cos(self.rot_x) * math.cos(self.rot_y)
        self.camera_pos = np.array([cx, cy, cz], dtype=np.float32)

    def initializeGL(self):
        glClearColor(0.10, 0.11, 0.15, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)
        glFrontFace(GL_CCW)

        vs = compileShader(VERTEX_SHADER, GL_VERTEX_SHADER)
        fs = compileShader(FRAGMENT_SHADER, GL_FRAGMENT_SHADER)
        self.program = compileProgram(vs, fs)
        glDeleteShader(vs)
        glDeleteShader(fs)

        # Генерируем модели и контрастные текстуры строго в BASE_DIR
        generate_all_models()
        generate_pattern_textures()

        def model_matrix(tx, ty, tz, sx=1.0, sy=1.0, sz=1.0, ry=0.0):
            c, s = math.cos(ry), math.sin(ry)
            rot_y = np.array([
                [c, 0, s, 0],
                [0, 1, 0, 0],
                [-s, 0, c, 0],
                [0, 0, 0, 1]
            ], dtype=np.float32)
            scale = np.diag([sx, sy, sz, 1.0]).astype(np.float32)
            trans = np.eye(4, dtype=np.float32)
            trans[0, 3] = tx
            trans[1, 3] = ty
            trans[2, 3] = tz
            return trans @ rot_y @ scale

        # Осмысленная композиция: 6 объектов (пол + 5 фигур), стоят на полу y = -1.0
        self.objects = [
            # Пол
            SceneObject(res_path("floor.obj"), res_path("tex_floor.png"),
                        model_matrix(0.0, 0.0, 0.0),
                        lighting_model=2, roughness=0.8),

            # Куб (грань на полу: центр куба y = -1.0 + 0.5 = -0.5)
            SceneObject(res_path("cube.obj"), res_path("tex_red.png"),
                        model_matrix(-1.9, -0.5, 0.3, 1.0, 1.0, 1.0, ry=0.45),
                        lighting_model=0, shininess=48.0),

            # Сфера (радиус 0.5, центр y = -0.5)
            SceneObject(res_path("sphere.obj"), res_path("tex_green.png"),
                        model_matrix(0.0, -0.5, 0.2, 1.0, 1.0, 1.0),
                        lighting_model=1, shininess=16.0),

            # Тор (лежит в плоскости XZ, внешний радиус 0.5 -> центр y = -0.35? у тора r=0.15, значит центр y = -0.85)
            SceneObject(res_path("torus.obj"), res_path("tex_blue.png"),
                        model_matrix(1.9, -0.85, 0.3, 1.0, 1.0, 1.0, ry=0.6),
                        lighting_model=2, roughness=0.65),

            # Конус (высота 1.0, центр y = -0.5)
            SceneObject(res_path("cone.obj"), res_path("tex_yellow.png"),
                        model_matrix(-0.95, -0.5, -1.1, 1.0, 1.0, 1.0),
                        lighting_model=0, shininess=64.0),

            # Цилиндр (высота 1.0, центр y = -0.5)
            SceneObject(res_path("cylinder.obj"), res_path("tex_purple.png"),
                        model_matrix(0.95, -0.5, -1.1, 0.95, 1.0, 0.95),
                        lighting_model=1, shininess=24.0),
        ]

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(16)

    def resizeGL(self, w, h):
        glViewport(0, 0, w, h)

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        view = self._look_at(self.camera_pos, self.camera_target, np.array([0.0, 1.0, 0.0]))
        proj = self._perspective(45.0, self.width() / max(self.height(), 1), 0.1, 100.0)

        glUseProgram(self.program)
        glUniformMatrix4fv(glGetUniformLocation(self.program, "uView"), 1, GL_TRUE, view.astype(np.float32))
        glUniformMatrix4fv(glGetUniformLocation(self.program, "uProjection"), 1, GL_TRUE, proj.astype(np.float32))
        glUniform3fv(glGetUniformLocation(self.program, "uViewPos"), 1, self.camera_pos)

        glUniform1i(glGetUniformLocation(self.program, "uUsePoint"), int(self.point_light['enabled']))
        glUniform3fv(glGetUniformLocation(self.program, "uPointLight.position"), 1, self.point_light['pos'])
        glUniform3fv(glGetUniformLocation(self.program, "uPointLight.color"), 1, self.point_light['color'])
        glUniform1f(glGetUniformLocation(self.program, "uPointLight.intensity"), self.point_light['intensity'])

        glUniform1i(glGetUniformLocation(self.program, "uUseDir"), int(self.dir_light['enabled']))
        glUniform3fv(glGetUniformLocation(self.program, "uDirLight.direction"), 1, self.dir_light['dir'])
        glUniform3fv(glGetUniformLocation(self.program, "uDirLight.color"), 1, self.dir_light['color'])
        glUniform1f(glGetUniformLocation(self.program, "uDirLight.intensity"), self.dir_light['intensity'])

        glUniform1i(glGetUniformLocation(self.program, "uUseSpot"), int(self.spot_light['enabled']))
        glUniform3fv(glGetUniformLocation(self.program, "uSpotLight.position"), 1, self.spot_light['pos'])
        glUniform3fv(glGetUniformLocation(self.program, "uSpotLight.direction"), 1, self.spot_light['dir'])
        glUniform3fv(glGetUniformLocation(self.program, "uSpotLight.color"), 1, self.spot_light['color'])
        glUniform1f(glGetUniformLocation(self.program, "uSpotLight.intensity"), self.spot_light['intensity'])
        glUniform1f(glGetUniformLocation(self.program, "uSpotLight.innerCutOff"), self.spot_light['inner'])
        glUniform1f(glGetUniformLocation(self.program, "uSpotLight.outerCutOff"), self.spot_light['outer'])

        for obj in self.objects:
            obj.draw(self.program)

    def _look_at(self, eye, target, up):
        f = target - eye
        f = f / np.linalg.norm(f)
        s = np.cross(f, up)
        s = s / np.linalg.norm(s)
        u = np.cross(s, f)
        m = np.eye(4, dtype=np.float32)
        m[0, 0], m[0, 1], m[0, 2] = s[0], s[1], s[2]
        m[1, 0], m[1, 1], m[1, 2] = u[0], u[1], u[2]
        m[2, 0], m[2, 1], m[2, 2] = -f[0], -f[1], -f[2]
        m[0, 3] = -np.dot(s, eye)
        m[1, 3] = -np.dot(u, eye)
        m[2, 3] = np.dot(f, eye)
        return m

    def _perspective(self, fov, aspect, near, far):
        f = 1.0 / math.tan(math.radians(fov) / 2.0)
        m = np.zeros((4, 4), dtype=np.float32)
        m[0, 0] = f / aspect
        m[1, 1] = f
        m[2, 2] = (far + near) / (near - far)
        m[2, 3] = (2 * far * near) / (near - far)
        m[3, 2] = -1.0
        return m

    def mousePressEvent(self, event):
        self.last_mouse_pos = event.pos()

    def mouseMoveEvent(self, event):
        if self.last_mouse_pos is not None:
            dx = event.x() - self.last_mouse_pos.x()
            dy = event.y() - self.last_mouse_pos.y()
            self.rot_y -= dx * 0.008
            self.rot_x += dy * 0.008
            self.rot_x = max(-1.4, min(1.4, self.rot_x))
            self._update_camera()
            self.last_mouse_pos = event.pos()
            self.update()

    def wheelEvent(self, event):
        self.distance -= event.angleDelta().y() / 1200.0
        self.distance = max(2.5, min(22.0, self.distance))
        self._update_camera()
        self.update()


# =============================================================================
# 7. GUI
# =============================================================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Лабораторная №14 — Освещение (Phong / Toon / Oren-Nayar)")
        self.resize(1320, 860)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        self.gl_widget = GLWidget()
        main_layout.addWidget(self.gl_widget, stretch=3)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumWidth(370)
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        scroll.setWidget(panel)
        main_layout.addWidget(scroll, stretch=1)

        # ---- Точечный ----
        grp_point = QGroupBox("Точечный источник")
        vbox = QVBoxLayout()
        chk = QCheckBox("Включён")
        chk.setChecked(True)
        chk.toggled.connect(lambda v: self._set_light('point', 'enabled', v))
        vbox.addWidget(chk)
        for axis, idx in [('X', 0), ('Y', 1), ('Z', 2)]:
            h = QHBoxLayout()
            h.addWidget(QLabel(f"Позиция {axis}:"))
            sp = QDoubleSpinBox()
            sp.setRange(-10, 10)
            sp.setSingleStep(0.2)
            sp.setValue(float(self.gl_widget.point_light['pos'][idx]))
            sp.valueChanged.connect(lambda v, i=idx: self._set_light_vec('point', 'pos', i, v))
            h.addWidget(sp)
            vbox.addLayout(h)
        vbox.addLayout(self._make_slider_row("Интенсивность:", 130,
                                             lambda v: self._set_light('point', 'intensity', v / 100.0)))
        grp_point.setLayout(vbox)
        panel_layout.addWidget(grp_point)

        # ---- Направленный ----
        grp_dir = QGroupBox("Направленный источник")
        vbox = QVBoxLayout()
        chk = QCheckBox("Включён")
        chk.setChecked(True)
        chk.toggled.connect(lambda v: self._set_light('dir', 'enabled', v))
        vbox.addWidget(chk)
        h = QHBoxLayout()
        h.addWidget(QLabel("Направление:"))
        for idx in range(3):
            sp = QDoubleSpinBox()
            sp.setRange(-2, 2)
            sp.setSingleStep(0.1)
            sp.setValue(float(self.gl_widget.dir_light['dir'][idx]))
            sp.valueChanged.connect(lambda v, i=idx: self._set_light_vec('dir', 'dir', i, v))
            h.addWidget(sp)
        vbox.addLayout(h)
        vbox.addLayout(self._make_slider_row("Интенсивность:", 55,
                                             lambda v: self._set_light('dir', 'intensity', v / 100.0)))
        grp_dir.setLayout(vbox)
        panel_layout.addWidget(grp_dir)

        # ---- Прожектор ----
        grp_spot = QGroupBox("Прожектор")
        vbox = QVBoxLayout()
        chk = QCheckBox("Включён")
        chk.setChecked(True)
        chk.toggled.connect(lambda v: self._set_light('spot', 'enabled', v))
        vbox.addWidget(chk)
        h = QHBoxLayout()
        h.addWidget(QLabel("Позиция:"))
        for idx in range(3):
            sp = QDoubleSpinBox()
            sp.setRange(-10, 10)
            sp.setSingleStep(0.2)
            sp.setValue(float(self.gl_widget.spot_light['pos'][idx]))
            sp.valueChanged.connect(lambda v, i=idx: self._set_light_vec('spot', 'pos', i, v))
            h.addWidget(sp)
        vbox.addLayout(h)
        h = QHBoxLayout()
        h.addWidget(QLabel("Направление:"))
        for idx in range(3):
            sp = QDoubleSpinBox()
            sp.setRange(-2, 2)
            sp.setSingleStep(0.1)
            sp.setValue(float(self.gl_widget.spot_light['dir'][idx]))
            sp.valueChanged.connect(lambda v, i=idx: self._set_light_vec('spot', 'dir', i, v))
            h.addWidget(sp)
        vbox.addLayout(h)
        h = QHBoxLayout()
        h.addWidget(QLabel("Внутр. угол:"))
        sp_in = QDoubleSpinBox()
        sp_in.setRange(2, 80)
        sp_in.setValue(18)
        sp_in.valueChanged.connect(lambda v: self._set_spot_angle(v, True))
        h.addWidget(sp_in)
        h.addWidget(QLabel("Внешн. угол:"))
        sp_out = QDoubleSpinBox()
        sp_out.setRange(2, 89)
        sp_out.setValue(32)
        sp_out.valueChanged.connect(lambda v: self._set_spot_angle(v, False))
        h.addWidget(sp_out)
        vbox.addLayout(h)
        vbox.addLayout(self._make_slider_row("Интенсивность:", 160,
                                             lambda v: self._set_light('spot', 'intensity', v / 100.0)))
        grp_spot.setLayout(vbox)
        panel_layout.addWidget(grp_spot)

        # ---- Модели освещения и материалы объектов ----
        grp_models = QGroupBox("Модель освещения и материалы объектов")
        vbox = QVBoxLayout()

        self.obj_names = ["Пол", "Куб", "Сфера", "Тор", "Конус", "Цилиндр"]
        self.model_combos = []
        for i, name in enumerate(self.obj_names):
            h = QHBoxLayout()
            h.addWidget(QLabel(name + ":"))
            combo = QComboBox()
            combo.addItems(["Phong", "Toon", "Oren-Nayar"])
            # Пол — Oren-Nayar, Куб — Phong, Сфера — Toon, Тор — Oren-Nayar, Конус — Phong, Цилиндр — Toon
            default_model = [2, 0, 1, 2, 0, 1][i]
            combo.setCurrentIndex(default_model)
            combo.currentIndexChanged.connect(lambda idx, oi=i: self._set_object_model(oi, idx))
            h.addWidget(combo)
            vbox.addLayout(h)
            self.model_combos.append(combo)

        # Выбор активного объекта для настройки Shininess / Roughness
        h = QHBoxLayout()
        h.addWidget(QLabel("Настройка материала:"))
        self.mat_combo = QComboBox()
        self.mat_combo.addItems(self.obj_names)
        self.mat_combo.setCurrentIndex(1)  # Куб по умолчанию
        h.addWidget(self.mat_combo)
        vbox.addLayout(h)

        h = QHBoxLayout()
        h.addWidget(QLabel("Shininess:"))
        self.shininess_slider = QSlider(Qt.Horizontal)
        self.shininess_slider.setRange(1, 128)
        self.shininess_slider.setValue(48)
        self.shininess_slider.valueChanged.connect(self._update_material)
        h.addWidget(self.shininess_slider)
        vbox.addLayout(h)

        h = QHBoxLayout()
        h.addWidget(QLabel("Roughness:"))
        self.roughness_slider = QSlider(Qt.Horizontal)
        self.roughness_slider.setRange(0, 100)
        self.roughness_slider.setValue(65)
        self.roughness_slider.valueChanged.connect(self._update_material)
        h.addWidget(self.roughness_slider)
        vbox.addLayout(h)

        self.mat_combo.currentIndexChanged.connect(self._load_material_sliders)

        grp_models.setLayout(vbox)
        panel_layout.addWidget(grp_models)

        info = QLabel(f"Файлы .obj и .png сохраняются рядом со скриптом:\n{BASE_DIR}")
        info.setWordWrap(True)
        panel_layout.addWidget(info)
        panel_layout.addStretch()

    def _make_slider_row(self, title, value, callback):
        h = QHBoxLayout()
        h.addWidget(QLabel(title))
        sl = QSlider(Qt.Horizontal)
        sl.setRange(0, 200)
        sl.setValue(value)
        sl.valueChanged.connect(callback)
        h.addWidget(sl)
        return h

    def _set_light(self, ltype, param, value):
        getattr(self.gl_widget, f"{ltype}_light")[param] = value
        self.gl_widget.update()

    def _set_light_vec(self, ltype, param, idx, value):
        getattr(self.gl_widget, f"{ltype}_light")[param][idx] = value
        self.gl_widget.update()

    def _set_spot_angle(self, deg, inner):
        rad = math.radians(deg)
        if inner:
            self.gl_widget.spot_light['inner'] = math.cos(rad)
        else:
            self.gl_widget.spot_light['outer'] = math.cos(rad)
        self.gl_widget.update()

    def _set_object_model(self, obj_index, model_index):
        if obj_index < len(self.gl_widget.objects):
            self.gl_widget.objects[obj_index].lighting_model = model_index
            self.gl_widget.update()

    def _load_material_sliders(self):
        idx = self.mat_combo.currentIndex()
        if 0 <= idx < len(self.gl_widget.objects):
            obj = self.gl_widget.objects[idx]
            self.shininess_slider.blockSignals(True)
            self.roughness_slider.blockSignals(True)
            self.shininess_slider.setValue(int(obj.shininess))
            self.roughness_slider.setValue(int(obj.roughness * 100))
            self.shininess_slider.blockSignals(False)
            self.roughness_slider.blockSignals(False)

    def _update_material(self):
        idx = self.mat_combo.currentIndex()
        if 0 <= idx < len(self.gl_widget.objects):
            obj = self.gl_widget.objects[idx]
            obj.shininess = float(self.shininess_slider.value())
            obj.roughness = self.roughness_slider.value() / 100.0
            self.gl_widget.update()


# =============================================================================
# 8. ЗАПУСК
# =============================================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())