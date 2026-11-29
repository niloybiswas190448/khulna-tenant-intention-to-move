"""Tiny draw.io-style diagram engine: one spec -> matplotlib render (PNG/PDF, 600 dpi) + editable .drawio file.
Coordinates are draw.io pixels (origin top-left, y down). Font sizes and stroke widths are in draw.io px."""
import html
from xml.sax.saxutils import escape
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Ellipse, Polygon, PathPatch
from matplotlib.path import Path
import pubstyle
PT = 0.72  # px -> pt at 100 px/inch

class Diagram:
    def __init__(self, W, H, name):
        self.W, self.H, self.name = W, H, name; self.nodes = {}; self.order = []; self.edges = []; self.texts = []

    # ---------- spec API
    def node(self, id, x, y, w, h, text='', fill='#FFFFFF', stroke='#9A9A9A', sw=1.2, fs=12, bold=False, color=None,
             align='center', valign='middle', rounded=8, shape='rect', dashed=False, parent=None, italic=False, spacing=6):
        self.nodes[id] = dict(id=id, x=x, y=y, w=w, h=h, text=text, fill=fill, stroke=stroke, sw=sw, fs=fs, bold=bold,
                              color=color or pubstyle.INK, align=align, valign=valign, rounded=rounded, shape=shape,
                              dashed=dashed, parent=parent, italic=italic, spacing=spacing, kind='node')
        self.order.append(id); return id

    def lane(self, id, x, y, w, h, title, header, body, fs=13, hh=32, title_color='#FFFFFF', sw=1.2):
        self.nodes[id] = dict(id=id, x=x, y=y, w=w, h=h, text=title, header=header, body=body, fs=fs, hh=hh,
                              color=title_color, sw=sw, kind='lane')
        self.order.append(id); return id

    def text(self, x, y, s, fs=12, bold=False, color=None, align='center', italic=False, w=None):
        self.texts.append(dict(x=x, y=y, s=s, fs=fs, bold=bold, color=color or pubstyle.INK, align=align, italic=italic, w=w))

    def edge(self, pts, color='#4D4D4D', sw=1.6, dashed=False, label=None, lfs=11, lcolor=None, src=None, dst=None, lpos=None, arrow=True):
        self.edges.append(dict(pts=pts, color=color, sw=sw, dashed=dashed, label=label, lfs=lfs, lcolor=lcolor or color,
                               src=src, dst=dst, lpos=lpos, arrow=arrow))

    # ---------- matplotlib render
    def render(self, out_base):
        fig = plt.figure(figsize=(self.W / 100, self.H / 100)); ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.W); ax.set_ylim(self.H, 0); ax.axis('off')
        for id in self.order:
            n = self.nodes[id]
            if n['kind'] == 'lane': self._lane(ax, n)
            else: self._node(ax, n)
        for e in self.edges: self._edge(ax, e)
        for t in self.texts:
            ax.text(t['x'], t['y'], t['s'], fontsize=t['fs'] * PT, fontweight='bold' if t['bold'] else 'normal',
                    style='italic' if t['italic'] else 'normal', color=t['color'], ha=t['align'], va='center', linespacing=1.25)
        fig.savefig(out_base + '.png', dpi=600, facecolor='white'); fig.savefig(out_base + '.pdf', facecolor='white')
        plt.close(fig)

    def _round(self, ax, x, y, w, h, r, fc, ec, lw, ls='-'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw * PT, ls=ls, joinstyle='round'))

    def _node(self, ax, n):
        ls = (0, (4, 3)) if n['dashed'] else '-'
        if n['shape'] == 'ellipse':
            ax.add_patch(Ellipse((n['x'] + n['w'] / 2, n['y'] + n['h'] / 2), n['w'], n['h'], fc=n['fill'], ec=n['stroke'], lw=n['sw'] * PT))
        elif n['shape'] == 'text':
            pass
        else:
            self._round(ax, n['x'], n['y'], n['w'], n['h'], n['rounded'], n['fill'], n['stroke'] if n['sw'] > 0 else 'none', max(n['sw'], 0.01), ls)
        if n['text']:
            ha = n['align']; tx = {'left': n['x'] + n['spacing'], 'center': n['x'] + n['w'] / 2, 'right': n['x'] + n['w'] - n['spacing']}[ha]
            va = n['valign']; ty = {'top': n['y'] + n['spacing'], 'middle': n['y'] + n['h'] / 2, 'bottom': n['y'] + n['h'] - n['spacing']}[va]
            ax.text(tx, ty, n['text'], fontsize=n['fs'] * PT, fontweight='bold' if n['bold'] else 'normal',
                    style='italic' if n['italic'] else 'normal', color=n['color'], ha=ha,
                    va={'top': 'top', 'middle': 'center', 'bottom': 'bottom'}[va], linespacing=1.25)

    def _lane(self, ax, n):
        x, y, w, h, hh = n['x'], n['y'], n['w'], n['h'], n['hh']
        self._round(ax, x, y, w, h, 9, n['body'], n['header'], n['sw'])
        # header band: rounded top, square bottom
        self._round(ax, x, y, w, hh, 9, n['header'], n['header'], n['sw'])
        ax.add_patch(Rectangle((x, y + hh / 2), w, hh / 2, fc=n['header'], ec='none'))
        ax.plot([x, x + w], [y + hh, y + hh], color=n['header'], lw=n['sw'] * PT)
        ax.text(x + w / 2, y + hh / 2, n['text'], fontsize=n['fs'] * PT, fontweight='bold', color=n['color'],
                ha='center', va='center', linespacing=1.15)

    def _edge(self, ax, e):
        pts = [np.array(p, float) for p in e['pts']]; r = 10
        verts = [pts[0]]; codes = [Path.MOVETO]
        for i in range(1, len(pts) - 1):
            a, b, c = pts[i - 1], pts[i], pts[i + 1]
            d1 = (b - a) / (np.linalg.norm(b - a) + 1e-9); d2 = (c - b) / (np.linalg.norm(c - b) + 1e-9)
            rr = min(r, np.linalg.norm(b - a) / 2, np.linalg.norm(c - b) / 2)
            verts += [b - d1 * rr, b, b + d2 * rr]; codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
        end = pts[-1]; dvec = (pts[-1] - pts[-2]); dvec = dvec / (np.linalg.norm(dvec) + 1e-9)
        L = 9 + e['sw'] * 1.5; Wd = 4.5 + e['sw']
        tip = end; base = end - dvec * L if e['arrow'] else end
        verts.append(base); codes.append(Path.LINETO)
        ls = (0, (5, 3)) if e['dashed'] else '-'
        ax.add_patch(PathPatch(Path(verts, codes), fc='none', ec=e['color'], lw=e['sw'] * PT, ls=ls, capstyle='round', joinstyle='round'))
        if e['arrow']:
            nrm = np.array([-dvec[1], dvec[0]])
            ax.add_patch(Polygon([tip, base + nrm * Wd, base - nrm * Wd], closed=True, fc=e['color'], ec=e['color'], lw=0.3, joinstyle='miter'))
        if e['label']:
            if e['lpos'] is not None: lx, ly = e['lpos']
            else:
                a, b = pts[0], pts[1]; lx, ly = (a + b) / 2
            ax.text(lx, ly, e['label'], fontsize=e['lfs'] * PT, fontweight='bold', color=e['lcolor'], ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.25,rounding_size=0.6', fc='white', ec=e['lcolor'], lw=0.5))

    # ---------- draw.io export
    def drawio(self, path):
        F = pubstyle.FONT; cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
        def v(s, bold=False, italic=False):
            s = html.escape(s).replace('\n', '<br>')
            if bold: s = f'<b>{s}</b>'
            if italic: s = f'<i>{s}</i>'
            return escape(s, {'"': '&quot;'})
        for id in self.order:
            n = self.nodes[id]
            if n['kind'] == 'lane':
                st = (f"swimlane;rounded=1;arcSize=6;startSize={n['hh']};html=1;whiteSpace=wrap;fontFamily={F};fontSize={n['fs']};"
                      f"fontStyle=1;fontColor={n['color']};fillColor={n['header']};swimlaneFillColor={n['body']};strokeColor={n['header']};"
                      f"strokeWidth={n['sw']};swimlaneLine=1;collapsible=0;")
            else:
                shape = {'ellipse': 'ellipse;', 'text': 'text;strokeColor=none;fillColor=none;'}.get(n['shape'], f"rounded=1;arcSize={min(40, int(n['rounded'] * 100 / max(1, min(n['w'], n['h']))))};")
                st = (f"{shape}whiteSpace=wrap;html=1;fontFamily={F};fontSize={n['fs']};fontColor={n['color']};"
                      f"align={n['align']};verticalAlign={n['valign']};spacing={n['spacing']};")
                if n['shape'] != 'text':
                    st += f"fillColor={n['fill']};strokeColor={n['stroke'] if n['sw'] > 0 else 'none'};strokeWidth={max(n['sw'], 0)};"
                    if n['dashed']: st += 'dashed=1;'
            txt = v(n['text'], n.get('bold', False) and n['kind'] != 'lane', n.get('italic', False))
            cells.append(f'<mxCell id="{id}" value="{txt}" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" as="geometry"/></mxCell>')
        for k, t in enumerate(self.texts):
            w = t['w'] or max(60, int(len(t['s'].split('\n')[0]) * t['fs'] * 0.55)); h = int(t['fs'] * 1.45 * (t['s'].count('\n') + 1))
            x = t['x'] - w / 2 if t['align'] == 'center' else (t['x'] if t['align'] == 'left' else t['x'] - w)
            st = f"text;html=1;whiteSpace=wrap;align={t['align']};verticalAlign=middle;fontFamily={F};fontSize={t['fs']};fontColor={t['color']};"
            cells.append(f'<mxCell id="t{k}" value="{v(t["s"], t["bold"], t["italic"])}" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{x:.0f}" y="{t["y"] - h / 2:.0f}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        for k, e in enumerate(self.edges):
            st = (f"edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;strokeColor={e['color']};"
                  f"strokeWidth={e['sw']};endArrow={'block' if e['arrow'] else 'none'};endFill=1;fontFamily={F};fontSize={e['lfs']};"
                  f"fontStyle=1;fontColor={e['lcolor']};labelBackgroundColor=#FFFFFF;labelBorderColor={e['lcolor']};")
            if e['dashed']: st += 'dashed=1;'
            p0, p1 = e['pts'][0], e['pts'][-1]
            mids = ''.join(f'<mxPoint x="{p[0]}" y="{p[1]}"/>' for p in e['pts'][1:-1])
            lab = v(e['label']) if e['label'] else ''
            cells.append(f'<mxCell id="e{k}" value="{lab}" style="{st}" edge="1" parent="1">'
                         f'<mxGeometry relative="1" as="geometry"><mxPoint x="{p0[0]}" y="{p0[1]}" as="sourcePoint"/>'
                         f'<mxPoint x="{p1[0]}" y="{p1[1]}" as="targetPoint"/>'
                         + (f'<Array as="points">{mids}</Array>' if mids else '') + '</mxGeometry></mxCell>')
        xml = (f'<mxfile host="drawio" type="device"><diagram name="{escape(self.name)}" id="d1">'
               f'<mxGraphModel dx="{self.W}" dy="{self.H}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" '
               f'page="1" pageScale="1" pageWidth="{self.W}" pageHeight="{self.H}" math="0" shadow="0"><root>'
               + ''.join(cells) + '</root></mxGraphModel></diagram></mxfile>')
        open(path, 'w', encoding='utf-8').write(xml)
