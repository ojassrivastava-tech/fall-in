"""An eye made of roses, with the same eye inside its pupil.

python rose_eye.py                      the whole loop, as rose_eye.mp4
python rose_eye.py --still 6.8          one frame, as a picture
python rose_eye.py --name @yourname     your name on the code panel
"""

import argparse, os, subprocess, sys
import cv2, imageio_ffmpeg, moderngl, numpy as np
from scipy.interpolate import PchipInterpolator
import garden, sound

if not os.path.exists("garden.npz"):
    garden.build()
W, H, FPS, T = 1080, 1920, 60, 12.0
NEST, GAP = 40.0, 0.6
FOCAL = 1590.0
HORIZ = 0.365  # The next eye is 40 times smaller; HORIZ: where the pupil sits on screen.
TOP = 7.6
key = [
    (0, (TOP + GAP) * NEST),
    (0.8, (7.2 + GAP) * NEST),
    (1.7, (3.6 + GAP) * NEST),
    (2.45, GAP * NEST),
    (3.4, 11.5),
    (4.8, 5.6),
    (6.4, 4.1),
    (8.2, 4.9),
    (10.2, 7.35),
    (T, TOP),
]
RAD = PchipInterpolator([k[0] for k in key], np.log([k[1] for k in key]))
EL = PchipInterpolator([0, 2.5, 3.6, 5.3, 7.0, 8.6, 10.2, 10.9, T], [90, 90, 74, 36, 31, 46, 81, 90, 90])
AZ = PchipInterpolator([0, 2.5, 5.0, 7.4, 10.4, T], [0, 0, -34, 24, 0, 0])


def camera(t):
    r = float(np.exp(RAD(t)))
    e, a = np.radians(EL(t)), np.radians(AZ(t))
    out = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    up = np.array([-np.sin(a) * np.sin(e), np.cos(a) * np.sin(e), np.cos(e)])
    return r, out, up


def matrix(eye, fwd, up, near, far, jx, jy):
    s = np.cross(fwd, up)
    V = np.eye(4)
    V[0, :3] = s
    V[1, :3] = up
    V[2, :3] = -fwd
    V[:3, 3] = -V[:3, :3] @ eye
    Q = np.zeros((4, 4))
    Q[0, 0] = 2 * FOCAL / W
    Q[1, 1] = 2 * FOCAL / H
    Q[2, 2] = -(far + near) / (far - near)
    Q[2, 3] = -2 * far * near / (far - near)
    Q[3, 2] = -1
    Q[0, 2] = -2 * jx / W
    Q[1, 2] = -(1 - 2 * HORIZ) - 2 * jy / H
    return Q @ V


COMMON = """#version 330
uniform mat4 M; uniform vec3 eye; uniform float tau; uniform float front; uniform float fog; uniform float tip;
float lit(vec2 p){ float d=length(p); float w=.35+.12*front; float a=1.-smoothstep(front-w,front+w,d); return a; }
float edge(vec2 p){ float d=length(p)-front; return exp(-d*d/(.05+.03*front))*step(.1,front)*exp(-front*.09); }
"""
BV = (
    COMMON
    + """
in vec3 b; in vec4 g; in vec2 lw; in vec3 c0; in vec3 c1; in vec2 es; out vec3 col; out float side;
const int N=7;
void main(){ int k=gl_VertexID/2; float s=float(gl_VertexID%2)*2.-1.; float U=float(k)/float(N); vec3 p=b; vec3 T=vec3(0,0,1);
 float sway=.07*sin(tau*1.25+b.x*1.6+b.y*1.1+es.y*2.)*(1.-.6*step(.9,es.x));
 float grow=mix(smoothstep(0.,1.,clamp((tau-2.4)/3.6*1.5-es.y*.5,0.,1.)),1.,step(es.x,.01)); float L=lw.x*mix(1.,.25+.75*grow,1.);
 for(int i=0;i<=k;i++){ float u=(float(i)+.5)/float(N); float th=g.y+g.z*u+sway*u, az=g.x+g.w*u; T=vec3(sin(th)*cos(az),sin(th)*sin(az),cos(th)); if(i<k) p+=T*L/float(N);}
 if(tip>.5){ for(int i=k;i<N;i++){ float u=(float(i)+.5)/float(N); float th=g.y+g.z*u+sway*u, az=g.x+g.w*u; T=vec3(sin(th)*cos(az),sin(th)*sin(az),cos(th)); p+=T*L/float(N);} vec3 S0=normalize(cross(T,normalize(eye-p))+1e-5); float t=U*2.-1.; float px0=length(eye-p)/1590.; p+=S0*t*.040+T*(s*max(.0085*sqrt(max(1.-t*t,0.)),px0*.4)); float l=lit(b.xy); col=mix(vec3(1.,.34,.04),vec3(1.5,.78,.22),.5+.5*s)*mix(.30,1.15,max(l,step(.9,es.x)*.8))*grow; side=0.; gl_Position=M*vec4(p,1.); return; }
 vec3 view=normalize(eye-p); vec3 S=normalize(cross(T,view)+1e-5); float w=lw.y*(.35+.65*sin(3.1416*min(U*1.15+.12,1.)))*(1.-pow(U,5.)*.8); float px=length(eye-p)/1590.; float fat=max(w,px*.42); p+=S*s*fat;
 float l=lit(b.xy), e=edge(b.xy); float glow=exp(-length(b.xy)*1.15);
 vec3 c=mix(c0,c1,pow(U,1.25)); float self=es.x; vec3 night=(c*.06+c.r*vec3(.24,.025,.26))+c1*glow*vec3(.34,.40,.62)*1.3;
 vec3 day=c*(1.+.25*glow)+vec3(.20,.35,1.)*glow*.10*U; vec3 sk=mix(night,day,l)+c.r*e*vec3(1.0,.16,1.15);
 float on=mix(.55+.45*smoothstep(-6.,2.5,tau),1.,step(self,.9)); vec3 em=c*mix(max(l,.10)+e*.8,on*1.15,step(.9,self));
 col=mix(sk,em,step(.01,self))*(w/fat); float dist=length(eye-b); col=mix(col,vec3(.006,.008,.030)*mix(.4,1.,l),1.-exp(-pow(dist/fog,2.))); side=s; gl_Position=M*vec4(p,1.); }"""
)
BF = """#version 330
in vec3 col; in float side; out vec4 o; void main(){ o=vec4(col*(1.-.45*side*side),1.); }"""
SV = COMMON + """
in vec3 p; in float size; in vec3 c; in float spin; in float seed; in float lm; out vec3 col; uniform float dust; uniform float sky;
void main(){ float a=spin*tau; vec3 q=vec3(p.x*cos(a)-p.y*sin(a),p.x*sin(a)+p.y*cos(a),p.z); if(lm<.5) q+=.12*vec3(sin(tau*.7+seed*40.),cos(tau*.5+seed*70.),sin(tau*.6+seed*90.)); vec4 h=M*vec4(q,1.); float d=max(h.w,1e-4);
 float s=size*1590./d*2.6; float tw=.72+.28*sin(tau*(1.5+3.*seed)+seed*60.); col=c*tw*min(s*s/9.,1.); if(lm>1.5) col*=sky; else if(lm<.5) col*=dust; else if(length(p.xy)>1.35) col*=max(lit(p.xy),.06); else col*=.6+.4*smoothstep(-6.,2.5,tau);
 gl_PointSize=clamp(s,3.,46.); if(s>46.) col*=.25; gl_Position=h; }"""
SF = """#version 330
in vec3 col; out vec4 o; void main(){ vec2 q=gl_PointCoord*2.-1.; float r=dot(q,q); if(r>1.) discard; o=vec4(col*(exp(-r*7.)+.22*exp(-r*2.2)*(1.-r)),1.); }"""
FV = (
    COMMON
    + """
in vec3 v; in vec3 n; in vec2 uv; in vec3 vc; in float deep; in vec3 at; in vec3 up; in float size; in float spin; in vec3 tint; in float kind; in float seed;
out vec3 P; out vec3 Nn; out vec2 q; out vec3 C; out float D; flat out float K; flat out vec2 at2; out float open_;
void main(){ float l=lit(at.xy); open_=kind>1.5?1.:mix(.62,1.,smoothstep(0.,1.,l)); float a=spin+.05*sin(tau*.9+seed*30.); vec3 Z=normalize(up+.05*vec3(sin(tau*1.2+at.x*1.5),cos(tau*1.1+at.y*1.4),0.)*(kind>1.5?0.:1.)); vec3 X=normalize(cross(vec3(0,1,.01),Z)), Y=cross(Z,X); vec3 w=v; vec3 m=n;
 if(kind<1.5){ float close=1.-open_; w.xy*=1.-close*.75*v.z; w*=size*(.80+.20*open_); } else { float b=.022*sin(tau*1.15+atan(v.y,v.x)*3.)*uv.x; w.z+=b; float g=.62+.38*smoothstep(1.,5.5,tau); w.xy=normalize(v.xy)*mix(.43,length(v.xy),g); }
 w=vec3(w.x*cos(a)-w.y*sin(a),w.x*sin(a)+w.y*cos(a),w.z); m=vec3(m.x*cos(a)-m.y*sin(a),m.x*sin(a)+m.y*cos(a),m.z); if(kind>1.5) P=w; else { P=at+X*w.x+Y*w.y+Z*w.z; m=X*m.x+Y*m.y+Z*m.z; } Nn=m; q=uv; C=tint*vc; D=deep; K=kind; at2=kind>1.5?P.xy:at.xy; gl_Position=M*vec4(P,1.); }"""
)
FF_ = (
    COMMON.replace("uniform mat4 M;", "")
    + """
in vec3 P; in vec3 Nn; in vec2 q; in vec3 C; in float D; flat in float K; flat in vec2 at2; in float open_; out vec4 o;
void main(){ vec3 V=normalize(eye-P), N=normalize(Nn); if(dot(N,V)<0.) N=-N; vec3 L=normalize(vec3(-.45,.62,.64)); float df=clamp(dot(N,L)*.62+.38,0.,1.); float fres=pow(1.-abs(dot(N,V)),2.5); float u=q.x, av=abs(q.y); float px=fwidth(q.x)+fwidth(q.y);
 float lip=smoothstep(.90-px,.985,max(u,av*smoothstep(.15,.5,u))); float vein=pow(.5+.5*cos(q.y*26.+sin(u*7.)*.6),10.)*smoothstep(.0,.4,u)*(1.-lip); float glow=exp(-length(at2)*1.15); vec3 c;
 if(K>1.5){ float on=.55+.45*smoothstep(-6.,2.5,tau); vec3 rim=mix(vec3(.16,.34,1.25),vec3(.42,1.05,1.5),smoothstep(.95,.5,length(P.xy))); c=C*(.10+.62*u)*(.45+.75*df)+C*vein*.45+rim*lip*.95+C*fres*.25; c*=on; }
 else { float root=mix(.05,1.,pow(smoothstep(.10,1.,u),1.5)); float l=lit(at2), e=edge(at2); vec3 base=C*root*(.16+1.05*df)*(K>.5?1.15:mix(.42,1.,D*D)); base+=(K>.5?C*.45:C*.55)*lip*(.30+.70*df)+C*vein*.10+C*fres*.22; float cr=max(C.r,.02); vec3 night=base*.06+base.r*vec3(.80,.085,.92)*(K>.5?vec3(.45,2.4,1.25):vec3(1.)); night+=vec3(.09,.24,.72)*glow*(.25+df)*root*.55; c=mix(night,base+vec3(.05,.14,.5)*glow*.30*root,l)+base.r*e*vec3(1.0,.16,1.15); }
 float d=length(eye-P); if(K<1.5) c*=mix(1.,.40,smoothstep(30.,150.,length(eye))); if(K<1.5) c=mix(c,vec3(.006,.008,.030)*mix(.4,1.,lit(at2)),1.-exp(-pow(d/fog,2.))); o=vec4(c,1.); }"""
)
MV = (
    COMMON
    + """in vec3 p; in vec3 c; out vec3 col; void main(){ float l=lit(p.xy); col=c*mix(.25,1.,l); float dist=length(eye-p); col=mix(col,vec3(.006,.008,.030)*mix(.4,1.,l),1.-exp(-pow(dist/fog,2.))); gl_Position=M*vec4(p,1.); }"""
)
MF = """#version 330
in vec3 col; out vec4 o; void main(){ o=vec4(col,1.); }"""
ROSES = sum(len(np.load("garden.npz")[k]) for k in ("r0_q", "r1_q", "r2_q", "r3_q"))
CODE = """# ---- your iris is one blue flower
def iris(pupil):
    for ring in range(4):
        petals(ring, torn=True, glow=BLUE)
    stamens(84, tip=GOLD)

# ---- your skin is a rose garden
for x, y in scatter(ROSES_N):
    n = normal(lids + brow, x, y)
    rose(x, y, bloom=max(0, n @ light))

for x, y in eye.white:
    daisy(x, y, size=0.07)

for x in linspace(-1, 1, 320):
    lash(lids(x), tip=GOLD)

# ---- what is behind the pupil
def universe(depth):
    eye = iris(PUPIL) + roses + lashes
    eye.pupil = lambda: universe(depth + 1)
    return eye                 # 40x deeper

# i only meant to look once.
# i never found the way out.

while True:
    camera.fall(into=eye.pupil)
    eye = eye.pupil()
""".replace("ROSES_N", f"{ROSES:_}")


def font(size, bold=False):
    from PIL import ImageFont

    for name in (("consolab.ttf",) if bold else ("consola.ttf",)) + (
        "Menlo.ttc",
        "DejaVuSansMono.ttf",
        "LiberationMono-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def handle(name):
    """A name, always in the same place on the panel."""
    from PIL import Image, ImageDraw

    f = font(30, True)
    im = Image.new("RGB", (W, 46))
    d = ImageDraw.Draw(im)
    w = d.textlength(name, font=f)
    d.ellipse((W - 62 - w - 24, 17, W - 62 - w - 12, 29), fill=(240, 60, 85))
    d.text((W - 62 - w, 6), name, font=f, fill=(236, 236, 248))
    return np.float32(im)[..., ::-1] / 255


def strip():
    """The scrolling page under the picture; one full turn per loop."""
    import re
    from PIL import Image, ImageDraw

    f = font(25)
    L = CODE.split("\n")
    lh = 33
    im = Image.new("RGB", (W, lh * len(L)))
    d = ImageDraw.Draw(im)
    cw = d.textlength("0", font=f)
    for i, l in enumerate(L):
        y = i * lh + 3
        d.text((62, y), f"{i+1:>2}", font=f, fill=(66, 62, 84))
        if l.startswith("# ----"):
            d.text((112, y), l, font=f, fill=(120, 112, 150))
            continue
        if l.startswith("#"):
            d.text((112, y), l, font=f, fill=(185, 195, 255))
            continue
        for m in re.finditer(
            r"#.*|\b(def|for|in|return|while|True|lambda)\b|\b[\d_.]+\b|\b[A-Z]{3,}\b|\w+(?=\()|\w+|[^\w\s]+",
            l,
        ):
            t = m.group()
            c = (
                (120, 112, 150)
                if t[0] == "#"
                else (
                    (240, 60, 85)
                    if m.group(1)
                    else (
                        (140, 150, 255)
                        if t[0].isdigit() or (t.isupper() and len(t) > 2)
                        else (140, 165, 255) if l[m.end() : m.end() + 1] == "(" else (206, 202, 222)
                    )
                )
            )
            d.text((112 + m.start() * cw, y), t, font=f, fill=c)
    return np.float32(im)[..., ::-1] / 255


class Film:
    def __init__(s, name):
        s.page = strip()
        s.tag = handle(name)
        s.c = c = moderngl.create_standalone_context()
        z = np.load("garden.npz")
        f = lambda a: c.buffer(a.tobytes())
        s.pb = c.program(vertex_shader=BV, fragment_shader=BF)
        s.ps = c.program(vertex_shader=SV, fragment_shader=SF)
        s.pm = c.program(vertex_shader=MV, fragment_shader=MF)
        s.pf = c.program(vertex_shader=FV, fragment_shader=FF_)
        s.f = [
            c.vertex_array(
                s.pf,
                [
                    (f(z[k + "_v"]), "3f 3f 2f 3f 1f", "v", "n", "uv", "vc", "deep"),
                    (
                        f(z[k + "_q"]),
                        "3f 3f 1f 1f 3f 1f 1f/i",
                        "at",
                        "up",
                        "size",
                        "spin",
                        "tint",
                        "kind",
                        "seed",
                    ),
                ],
                f(z[k + "_i"]),
            )
            for k in ("r0", "r1", "r2", "r3", "w0", "w1", "iris")
        ]
        s.fn = [len(z[k + "_q"]) for k in ("r0", "r1", "r2", "r3", "w0", "w1", "iris")]
        s.t = c.vertex_array(s.pb, [(f(z["stems"]), "3f 4f 2f 3f 3f 2f/i", "b", "g", "lw", "c0", "c1", "es")])
        s.tn = len(z["stems"])
        s.b = c.vertex_array(
            s.pb, [(f(z["blades"]), "3f 4f 2f 3f 3f 2f/i", "b", "g", "lw", "c0", "c1", "es")]
        )
        s.n = len(z["blades"])
        s.s = c.vertex_array(
            s.ps, [(f(z["stars"]), "3f 1f 3f 1f 1f 1f", "p", "size", "c", "spin", "seed", "lm")]
        )
        s.m = c.vertex_array(s.pm, [(f(z["verts"]), "3f 3f", "p", "c")], f(z["index"]))
        s.ms = c.framebuffer(
            [c.renderbuffer((W, H), 4, samples=4, dtype="f2")], c.depth_renderbuffer((W, H), samples=4)
        )
        s.fb = c.framebuffer([c.renderbuffer((W, H), 4, dtype="f2")])
        c.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
        y, x = np.mgrid[:H, :W].astype(np.float32)
        s.x, s.y = x, y

    def put(s, p, **k):
        for n, v in k.items():
            if n in p:
                p[n].value = v

    def level(s, eye, fwd, up, near, far, tau, jit):
        c = s.c
        M = tuple(np.float32(matrix(eye, fwd, up, near, far, *jit)).T.ravel())
        front = 0.0 if tau < 3.7 else float(0.7 + 34 * max((tau - 3.7) / 5.6, 0) ** 2.3)
        low = 1 - abs(float(fwd[2]))
        k = dict(
            M=M,
            eye=tuple(eye),
            tau=tau,
            front=front,
            fog=24.0 + max(np.linalg.norm(eye) - 6, 0) * 1.3,
            dust=float(
                np.clip((far - 20) / 50, 0, 1) * np.clip((tau - 1.5) / 2, 0, 1) * 0.8 + 0.2 * (tau >= T)
            ),
            sky=float(np.clip(low * 2.2, 0, 1)),
        )
        for p in (s.pb, s.ps, s.pm, s.pf):
            s.put(p, **k)
        c.depth_mask = True
        c.blend_func = (moderngl.ONE, moderngl.ZERO)
        s.m.render()
        s.put(s.pb, tip=0.0)
        s.b.render(moderngl.TRIANGLE_STRIP, vertices=16, instances=s.n)
        s.put(s.pb, tip=1.0)
        s.t.render(moderngl.TRIANGLE_STRIP, vertices=16, instances=s.tn)
        [a.render(instances=n) for a, n in zip(s.f, s.fn)]
        s.ms.depth_mask = False
        c.blend_func = (moderngl.ONE, moderngl.ONE)
        s.s.render(moderngl.POINTS)
        s.ms.depth_mask = True

    def shot(s, t, sub=1, span=0.5 / FPS):
        acc = 0
        J = [(0.0, 0.0), (0.25, -0.25), (-0.25, 0.25), (0.3, 0.3)]
        for i in range(sub):
            u = t + span * (i / sub)
            r, out, up = camera(u)
            s.ms.use()
            s.ms.clear(0, 0, 0, 1)
            s.level(out * r, -out, up, max(r * 0.02, 0.02), max(90, r * 2), u, J[i % 4])
            h = r / NEST - GAP
            if h > 0.02 and u < 2.6:  # The world we are leaving, with a hole where its pupil is.
                s.cleardepth()
                s.level(np.array([0, 0, h]), -out, up, 0.012, 95.0, u + T, J[i % 4])
            s.c.copy_framebuffer(s.fb, s.ms)
            a = np.frombuffer(s.fb.read(components=3, dtype="f2"), np.float16).reshape(H, W, 3)[::-1]
            acc = acc + np.float32(a)
        return s.finish(acc / sub, t)

    def cleardepth(s):
        p = getattr(s, "pz", None)
        if p is None:
            s.pz = s.c.program(
                vertex_shader="#version 330\nvoid main(){vec2 v=vec2(gl_VertexID%2,gl_VertexID/2)*4.-1.; gl_Position=vec4(v,1.,1.);}",
                fragment_shader="#version 330\nout vec4 o; void main(){o=vec4(0);}",
            )
            s.vz = s.c.vertex_array(s.pz, [])
        s.c.depth_func = "1"
        s.c.blend_func = (moderngl.ONE, moderngl.ONE)
        s.vz.render(moderngl.TRIANGLES, vertices=3)
        s.c.depth_func = "<"

    def finish(s, a, t):
        r, out, up = camera(t)
        h = r / NEST - GAP
        cy = H * HORIZ
        q = cv2.resize(a, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        br = np.minimum(np.maximum(q - 0.55, 0), 6.0)
        glow = (
            cv2.GaussianBlur(br, (0, 0), 2.5) * 0.40
            + cv2.GaussianBlur(br, (0, 0), 9) * 0.22
            + cv2.GaussianBlur(br, (0, 0), 34) * 0.16
        )
        a = a + cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
        view = h if h > 0 else r
        top = np.clip((out[2] - 0.985) / 0.015, 0, 1) * (
            np.clip((h - 2.5) / 3, 0, 1) if t < 2.6 else np.clip((t - 10.3) / 1.0, 0, 1)
        )
        if top > 0:  # Window light on the wet eye.
            k = FOCAL / view
            x, y = (s.x - W / 2) / k, -(s.y - cy) / k
            gx, gy = x + 0.27, y - 0.29
            rr = gx * gx + gy * gy
            ray = lambda p, q: np.exp(-np.abs(p) / 0.055) * np.exp(-((q / 0.0075) ** 2))
            d1, d2 = (gx + gy) * 0.7071, (gx - gy) * 0.7071
            g = (
                1.9 * np.exp(-rr / 0.0016)
                + 0.85 * (ray(gx, gy) + ray(gy, gx))
                + 0.35 * (ray(d1 * 1.6, d2) + ray(d2 * 1.6, d1))
                + 0.16 * np.exp(-rr / 0.012)
                + 0.95 * np.exp(-((x + 0.165) ** 2 + (y - 0.185) ** 2) / 0.00045)
            )
            a = a + (g * top * 1.25)[..., None] * np.float32((0.86, 0.94, 1.0))
        a = (
            a
            * np.clip(1.08 - 0.42 * (((s.x - W / 2) / W * 2) ** 2 * 0.7 + ((s.y - cy) / H * 1.6) ** 2), 0, 1)[
                ..., None
            ]
        )
        a = a * 1.18
        a = np.clip((a * (2.51 * a + 0.03)) / (a * (2.43 * a + 0.59) + 0.14), 0, 1) ** (1 / 1.18)
        a = a[..., ::-1]
        if s.page is not None:
            y0, y1 = 1330, 1890
            fade = np.clip((1310 - np.arange(H)) / 150, 0, 1) ** 1.4
            a = a * fade[:, None, None]
            n = len(s.page)
            off = (t / T * n) % n
            rows = (np.arange(y1 - y0) + off) % n
            k = rows.astype(int)
            w = (rows - k)[:, None, None]
            g = np.clip(np.minimum(np.arange(y1 - y0) / 110, (y1 - y0 - np.arange(y1 - y0)) / 130), 0, 1)[
                :, None, None
            ]
            a[y0:y1] += (s.page[k] * (1 - w) + s.page[(k + 1) % n] * w) * g
            a[1322:1368] += s.tag
        return np.clip(a, 0, 1)


def part(film, out, first, last):
    """Render frames first..last to a silent video."""
    ff = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "13",
            "-maxrate",
            "90M",
            "-bufsize",
            "120M",
            "-pix_fmt",
            "yuv420p",
            out,
        ],
        stdin=subprocess.PIPE,
    )
    g = np.random.default_rng(first)
    for i in range(first, last):
        grain = g.uniform(0, 1, (H, W, 1)).astype(np.float32)  # Keeps the dark parts free of banding.
        ff.stdin.write(np.uint8(np.clip(film.shot(i / FPS, 2) * 255 + grain, 0, 255)).tobytes())
        if (i - first) % 60 == 59:
            print(f"{out}: {i-first+1}/{last-first} frames", flush=True)
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")


def main():
    a = argparse.ArgumentParser(description="An eye made of roses, with the same eye inside its pupil.")
    a.add_argument("out", nargs="?", default="rose_eye.mp4")
    a.add_argument("--name", default="@ojasgotbugs", help="text on the code panel")
    a.add_argument("--still", type=float, metavar="SECONDS", help="save one frame as a PNG instead")
    a.add_argument("--seconds", type=float, default=T, help="render only the first part of the loop")
    a = a.parse_args()
    film = Film(a.name)
    if a.still is not None:
        out = os.path.splitext(a.out)[0] + ".png"
        cv2.imwrite(out, np.uint8(film.shot(a.still % T, 2) * 255))
        print("saved", out)
        return
    silent = os.path.splitext(a.out)[0] + "_silent.mp4"
    part(film, silent, 0, int(min(a.seconds, T) * FPS))
    sound.make("sound.wav")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-v",
            "error",
            "-i",
            silent,
            "-i",
            "sound.wav",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-shortest",
            "-movflags",
            "+faststart",
            a.out,
        ],
        check=True,
    )
    os.remove(silent)
    print("saved", a.out)


if __name__ == "__main__":
    main()
