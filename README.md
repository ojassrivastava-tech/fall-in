# rose-eye

![the loop](docs/loop.gif)

An eye made of flowers. The camera falls into the pupil, finds the same eye waiting inside, and ends exactly where it started, so the video loops forever.

There is no footage and no 3D software behind it. Every petal is placed by Python and drawn on the graphics card.

It's the code behind my reel on [@ojasgotbugs](https://www.instagram.com/ojasgotbugs).

![front and side](docs/frames.jpg)

## Running it

You need Python 3.10 or newer and a graphics card that supports OpenGL 3.3. Built-in laptop graphics are fine.

```bash
git clone https://github.com/ojassrivastava-tech/rose-eye.git
cd rose-eye
pip install -r requirements.txt
python rose_eye.py
```

That saves the full loop as `rose_eye.mp4`: 12 seconds, 1080x1920, 60 fps, with sound. The render can take a while, so try a single frame first:

```bash
python rose_eye.py --still 6.8
```

Put your own name on the code panel:

```bash
python rose_eye.py --name @yourname
```

## How it works

- **The face is a landscape.** Eyelids, crease and brow are one height function, `ground(x, y)`. Around 11,000 roses are scattered over it, each keeping its distance from the next.
- **The flowers are real shapes.** A rose is a spiral of curved petals. The iris is four rings of torn petals, and the white of the eye is about 400 small flowers.
- **The loop is a trick of scale.** A second copy of the world, 40 times smaller, sits inside the pupil. By the time the camera reaches it, it fills the screen just like the first one did.
- **The roses open with the light.** A wave of light spreads out from the iris, and each rose blooms when it arrives.

| File | What it does |
| --- | --- |
| `garden.py` | Places every petal, lash and star |
| `rose_eye.py` | Camera, light, shaders and video |
| `sound.py` | Makes the soundtrack from sine waves and noise |

The code scrolling in the video is a short version written to be read. The code that runs is in these files.

## Things to change

- Colours of the roses: `garden()` in `garden.py`
- Colours of the iris: `great()` in `garden.py`
- Camera path: `key`, `EL` and `AZ` at the top of `rose_eye.py`

Delete `garden.npz` after editing `garden.py`, otherwise the old garden is used.

## Credit

The idea of falling into an eye made of flowers came from another creator's reel. The code here is my own version of it.

## License

MIT
