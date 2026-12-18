#!/usr/bin/env python3
"""
aether 1.0.1 - crt electron scan-beam & rgb convergence terminal startup banner
pure python3 stdlib, zero third-party dependencies, 100% lowercase.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import signal
import sys
import time

# signature exp3 crt phosphor palette
C_BONE = (255, 246, 223)     # #fff6df white-hot electron beam / cathode rim
C_BEAM_BG = (52, 34, 12)     # warm phosphor beam halo background
C_TRAIL_BG = (26, 18, 10)    # faint scanline afterglow background
C_GOLD_HI = (255, 214, 108)  # even scanline bright phosphor gold
C_GOLD_LO = (232, 144, 0)    # odd scanline rich hermes amber
C_GOLD_DIM = (136, 92, 32)   # crt bezel amber
C_EMER_HI = (158, 240, 182)  # bright green phosphor gun
C_EMER = (72, 184, 104)      # #48b868 emerald phosphor gun
C_EMER_LO = (48, 142, 76)    # odd scanline emerald
C_CRIM = (224, 60, 50)       # #e03c32 crimson phosphor gun
C_CRIM_DIM = (138, 34, 30)   # decaying crimson ghost
C_EMER_DIM = (38, 110, 62)   # decaying emerald ghost
C_TRAIL_1 = (112, 72, 22)    # phosphor persistence trail 1
C_TRAIL_2 = (64, 42, 16)     # phosphor persistence trail 2
C_ASH = (106, 102, 118)      # subtle crt reticle ash

# bespoke 7-row lowercase phosphor raster glyphs (rows 0..1 ascender, rows 2..6 x-height)
GLYPHS_WORD = {
    "a": [
        "       ",
        "       ",
        " █████ ",
        "     ██",
        " ██████",
        "██   ██",
        " ██████",
    ],
    "e": [
        "       ",
        "       ",
        " █████ ",
        "██   ██",
        "███████",
        "██     ",
        " ██████",
    ],
    "t": [
        "  ██   ",
        "  ██   ",
        "██████ ",
        "  ██   ",
        "  ██   ",
        "  ██   ",
        "   ███ ",
    ],
    "h": [
        "██     ",
        "██     ",
        "██ ███ ",
        "███  ██",
        "██   ██",
        "██   ██",
        "██   ██",
    ],
    "r": [
        "      ",
        "      ",
        "██ ███",
        "███   ",
        "██    ",
        "██    ",
        "██    ",
    ],
}

GLYPHS_VER = {
    "0": [
        "     ",
        "     ",
        " ███ ",
        "██ ██",
        "██ ██",
        "██ ██",
        " ███ ",
    ],
    "1": [
        "    ",
        "    ",
        " ██ ",
        "███ ",
        " ██ ",
        " ██ ",
        "████",
    ],
    "2": [
        "     ",
        "     ",
        "████ ",
        "   ██",
        " ███ ",
        "██   ",
        "█████",
    ],
    "3": [
        "     ",
        "     ",
        "████ ",
        "   ██",
        " ███ ",
        "   ██",
        "████ ",
    ],
    "4": [
        "     ",
        "     ",
        "██ ██",
        "██ ██",
        "█████",
        "   ██",
        "   ██",
    ],
    "5": [
        "     ",
        "     ",
        "█████",
        "██   ",
        "████ ",
        "   ██",
        "████ ",
    ],
    "6": [
        "     ",
        "     ",
        " ███ ",
        "██   ",
        "████ ",
        "██ ██",
        " ███ ",
    ],
    "7": [
        "     ",
        "     ",
        "█████",
        "   ██",
        "  ██ ",
        " ██  ",
        " ██  ",
    ],
    "8": [
        "     ",
        "     ",
        " ███ ",
        "██ ██",
        " ███ ",
        "██ ██",
        " ███ ",
    ],
    "9": [
        "     ",
        "     ",
        " ███ ",
        "██ ██",
        " ████",
        "   ██",
        " ███ ",
    ],
    ".": [
        "  ",
        "  ",
        "  ",
        "  ",
        "  ",
        "  ",
        "██",
    ],
}


def _rgb_to_256(r: int, g: int, b: int) -> int:
    return 16 + 36 * round(r / 255 * 5) + 6 * round(g / 255 * 5) + round(b / 255 * 5)


def _use_truecolor() -> bool:
    ct = os.environ.get("COLORTERM", "").lower()
    if ct in ("truecolor", "24bit"):
        return True
    term = os.environ.get("TERM", "").lower()
    return "256color" not in term


TRUECOLOR = _use_truecolor()


def fg(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    if TRUECOLOR:
        return f"\033[38;2;{r};{g};{b}m"
    return f"\033[38;5;{_rgb_to_256(r, g, b)}m"


def bg(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    if TRUECOLOR:
        return f"\033[48;2;{r};{g};{b}m"
    return f"\033[48;5;{_rgb_to_256(r, g, b)}m"


def lerp_rgb(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def build_crt_target(version: str, width: int) -> tuple[list[str], int]:
    word_parts = [GLYPHS_WORD[c] for c in "aether"]
    ver_parts = [GLYPHS_VER[c] for c in version if c in GLYPHS_VER]

    glyph_lines: list[str] = []
    word_end_col = 0
    for r in range(7):
        w_str = "  ".join(g[r] for g in word_parts)
        v_str = " ".join(g[r] for g in ver_parts)
        word_end_col = 4 + len(w_str)
        line = ("    " + w_str + "    " + v_str).ljust(width)[:width]
        glyph_lines.append(line)

    inner_w = width - 6
    top_hdr = "── crt.sm_70 ── phosphor raster 60hz ── dual v100 32gb "
    top_line = f"  ╭{top_hdr}{'─' * max(0, inner_w - len(top_hdr))}╮".ljust(width)[:width]

    bot_hdr = f"── aether {version} ── fast long-context local ai for dual v100 32gb "
    bot_line = f"  ╰{bot_hdr}{'─' * max(0, inner_w - len(bot_hdr))}╯".ljust(width)[:width]

    status = "    rgb convergence [locked]  ·  64gb unified hbm2  ·  volta tensor core".ljust(width)[:width]

    return [top_line] + glyph_lines + [bot_line, status], word_end_col


def render_static_plain(version: str, width: int) -> str:
    lines, _ = build_crt_target(version, width)
    return "\n".join(line.rstrip() for line in lines) + "\n"


def _converged_glyph_color(
    r: int,
    c: int,
    lines: list[str],
    word_end_col: int,
    flash: float,
) -> tuple[int, int, int]:
    above_empty = (r == 1) or (lines[r - 1][c] != "█")
    even_scan = (r % 2) == 0
    if c < word_end_col:
        if above_empty and r <= 3:
            base = C_BONE
        else:
            base = C_GOLD_HI if even_scan else C_GOLD_LO
    else:
        if above_empty and r <= 3:
            base = C_EMER_HI
        else:
            base = C_EMER if even_scan else C_EMER_LO
    if flash > 0.01:
        return lerp_rgb(base, C_BONE, flash)
    return base


def _style_bezel_line(line: str, r: int, width: int, flash: float, version: str) -> str:
    b0 = line.find("[") if r == 9 else -1
    b1 = line.find("]", b0 + 1) if b0 != -1 else -1
    is_aligning = "aligning" in line
    title_end = 6 + len(f"aether {version}")
    buf: list[str] = []
    cur_fg: tuple[int, int, int] | None = None
    for c in range(width):
        ch = line[c]
        if ch == " ":
            buf.append(" ")
            continue
        if ch in ("╭", "╮", "╰", "╯", "─"):
            col = C_GOLD_DIM
        elif ch in ("[", "]", "·"):
            col = C_ASH
        elif r == 9 and b0 != -1 and b0 < c < b1:
            col = C_GOLD_HI if is_aligning else C_EMER
        elif r == 8 and 6 <= c < title_end:
            col = C_GOLD_HI
        else:
            col = C_GOLD_LO if r == 0 else C_GOLD_DIM
        if flash > 0.01:
            col = lerp_rgb(col, C_BONE, flash * 0.75)
        if col != cur_fg:
            buf.append(fg(col))
            cur_fg = col
        buf.append(ch)
    buf.append("\033[0m")
    return "".join(buf)


def render_frame(
    f: int,
    lines: list[str],
    word_end_col: int,
    width: int,
    version: str,
) -> list[str]:
    height = len(lines)  # 10 rows (0..9)
    out: list[str] = []

    # phase a (f=0..17): electron scan-beam sweeps down from y=-0.3 to y=10.2
    # phase b (f=18..23): damped magnetic degauss convergence (-2/+2 -> -1/+1 -> +1/-1 -> 0 + flash)
    # phase c (f=24..29): razor-sharp converged amber-gold & emerald phosphor raster
    if f <= 17:
        beam_y = -0.3 + (f / 17.0) * 10.5
        rgb_shift = 2
        ghost_fade = 1.0
        conv_flash = 0.0
    elif f == 18:
        beam_y = 99.0
        rgb_shift = 2
        ghost_fade = 0.85
        conv_flash = 0.0
    elif f == 19:
        beam_y = 99.0
        rgb_shift = 1
        ghost_fade = 0.70
        conv_flash = 0.10
    elif f == 20:
        beam_y = 99.0
        rgb_shift = -1
        ghost_fade = 0.55
        conv_flash = 0.25
    elif f == 21:
        beam_y = 99.0
        rgb_shift = 0
        ghost_fade = 0.0
        conv_flash = 0.80
    elif f == 22:
        beam_y = 99.0
        rgb_shift = 0
        ghost_fade = 0.0
        conv_flash = 0.40
    elif f == 23:
        beam_y = 99.0
        rgb_shift = 0
        ghost_fade = 0.0
        conv_flash = 0.15
    else:
        beam_y = 99.0
        rgb_shift = 0
        ghost_fade = 0.0
        conv_flash = 0.0

    for r in range(height):
        dy = beam_y - r
        if dy < -0.55:
            if r in (0, 8):
                dim_line = [" "] * width
                dim_line[2] = "·"
                dim_line[width - 3] = "·"
                out.append(fg(C_ASH) + "".join(dim_line) + "\033[0m")
            else:
                out.append(" " * width)
            continue

        if abs(dy) <= 0.55:
            buf = [bg(C_BEAM_BG), fg(C_BONE)]
            src = lines[r]
            for c in range(width):
                if c < 2 or c >= width - 2:
                    buf.append("\033[49m ")
                    if c == 1:
                        buf.append(bg(C_BEAM_BG) + fg(C_BONE))
                elif src[c] == "█":
                    buf.append("█")
                else:
                    buf.append("━" if (c % 2 == 0) else "═")
            buf.append("\033[0m")
            out.append("".join(buf))
            continue

        if r in (0, 8, 9):
            bezel_flash = max(conv_flash, 0.65 if dy < 1.5 else 0.0)
            if r == 9 and rgb_shift != 0:
                probing = "    rgb convergence [aligning...]  ·  degauss coil active".ljust(width)[:width]
                out.append(_style_bezel_line(probing, r, width, bezel_flash, version))
            else:
                out.append(_style_bezel_line(lines[r], r, width, bezel_flash, version))
            continue

        src = lines[r]
        trail_level = 2 if dy < 1.6 else (1 if dy < 2.8 else 0)

        row_buf: list[str] = []
        cur_fg: tuple[int, int, int] | None = None
        cur_bg: tuple[int, int, int] | None = None

        for c in range(width):
            has_core = src[c] == "█"
            r_col = c + rgb_shift
            g_col = c - rgb_shift
            has_red = (rgb_shift != 0) and (0 <= r_col < width) and (src[r_col] == "█")
            has_grn = (rgb_shift != 0) and (0 <= g_col < width) and (src[g_col] == "█")

            cell_bg: tuple[int, int, int] | None = C_TRAIL_BG if (trail_level == 2 and 2 <= c <= width - 3) else None
            ch = " "
            col = C_GOLD_HI

            if rgb_shift == 0:
                if has_core:
                    ch = "█"
                    col = _converged_glyph_color(r, c, lines, word_end_col, conv_flash)
            else:
                if has_core and (has_red or has_grn):
                    ch = "█"
                    col = C_BONE if (has_red and has_grn) else _converged_glyph_color(r, c, lines, word_end_col, 0.25)
                elif has_core:
                    ch = "▓" if abs(rgb_shift) == 2 else "█"
                    col = _converged_glyph_color(r, c, lines, word_end_col, 0.0)
                elif has_red and has_grn:
                    ch = "▒"
                    col = C_GOLD_HI
                elif has_red:
                    ch = "▓" if (trail_level >= 1 and abs(rgb_shift) == 2) else ("▒" if ghost_fade > 0.6 else "░")
                    col = C_CRIM if ghost_fade > 0.6 else C_CRIM_DIM
                elif has_grn:
                    ch = "▓" if (trail_level >= 1 and abs(rgb_shift) == 2) else ("▒" if ghost_fade > 0.6 else "░")
                    col = C_EMER if ghost_fade > 0.6 else C_EMER_DIM
                elif trail_level == 2 and 2 <= c <= width - 3:
                    ch = "▒" if (c % 3 == 0) else "░"
                    col = C_TRAIL_1
                elif trail_level == 1 and 2 <= c <= width - 3 and (c + r) % 2 == 0:
                    ch = "░"
                    col = C_TRAIL_2

            if ch == " " and cell_bg is None:
                if cur_bg is not None:
                    row_buf.append("\033[49m")
                    cur_bg = None
                row_buf.append(" ")
            else:
                if cell_bg != cur_bg:
                    row_buf.append("\033[49m" if cell_bg is None else bg(cell_bg))
                    cur_bg = cell_bg
                if col != cur_fg:
                    row_buf.append(fg(col))
                    cur_fg = col
                row_buf.append(ch)

        row_buf.append("\033[0m")
        out.append("".join(row_buf))

    return out


def _default_version() -> str:
    vfile = pathlib.Path(__file__).resolve().parent.parent / "version"
    try:
        val = vfile.read_text(encoding="utf-8").strip().lower()
        if val:
            return val
    except OSError:
        pass
    return "1.0.1"


def parse_args(argv: list[str]) -> tuple[str, bool]:
    version = _default_version()
    static = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--non-interactive", "--static"):
            static = True
        elif arg == "--version" and i + 1 < len(argv):
            version = argv[i + 1].strip().lower()
            i += 1
        elif not arg.startswith("-") and arg.strip():
            version = arg.strip().lower()
        i += 1
    return version, static


def main() -> int:
    version, force_static = parse_args(sys.argv[1:])
    term_cols = shutil.get_terminal_size((88, 20)).columns
    width = max(76, min(86, term_cols - 2))

    is_tty = sys.stdout.isatty() and os.environ.get("TERM", "") not in ("", "dumb")
    if force_static or not is_tty or "NO_COLOR" in os.environ or term_cols < 76:
        sys.stdout.write(render_static_plain(version, min(width, 84)))
        sys.stdout.flush()
        return 0

    lines, word_end_col = build_crt_target(version, width)
    height = len(lines)
    total_frames = 30
    dt = 0.045

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum: int, _frame: object) -> None:
        sys.stdout.write("\033[0m\033[?25h\n")
        sys.stdout.flush()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        t0 = time.monotonic()
        for f in range(total_frames):
            rendered = render_frame(f, lines, word_end_col, width, version)
            if f == 0:
                buf = "\033[?25l" + "\n".join(row + "\033[K" for row in rendered) + "\n"
            else:
                buf = f"\033[{height}A\r" + "\n".join(row + "\033[K" for row in rendered) + "\n"
            sys.stdout.write(buf)
            sys.stdout.flush()

            if f + 1 < total_frames:
                deadline = t0 + (f + 1) * dt
                rem = deadline - time.monotonic()
                if rem > 0:
                    time.sleep(rem)
    finally:
        sys.stdout.write("\033[0m\033[?25h")
        sys.stdout.flush()
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
