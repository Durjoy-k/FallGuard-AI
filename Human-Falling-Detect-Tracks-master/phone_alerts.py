import json
import os
import socket
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Pure-Python QR Code Generator (ISO/IEC 18004, Byte Mode, EC Level M, V1-V6)
# ---------------------------------------------------------------------------
# Total data codewords & EC codewords per block for Level M (Versions 1..6)
_QR_VERSIONS_M: Dict[int, Tuple[int, int, int]] = {
    # version: (total_data_cw, ec_cw_per_block, num_blocks)
    1: (16, 10, 1),
    2: (28, 16, 1),
    3: (44, 26, 1),
    4: (64, 18, 2),
    5: (86, 24, 2),
    6: (108, 16, 4),
}

_ALIGNMENT_POSITIONS: Dict[int, List[int]] = {
    1: [],
    2: [6, 18],
    3: [6, 22],
    4: [6, 26],
    5: [6, 30],
    6: [6, 34],
}

# GF(256) with primitive polynomial 0x11D
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(deg: int) -> List[int]:
    poly = [1]
    for i in range(deg):
        nxt = [0] * (len(poly) + 1)
        root = _GF_EXP[i]
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        poly = nxt
    return poly


def _rs_encode(data: List[int], ec_len: int) -> List[int]:
    gen = _rs_generator_poly(ec_len)
    res = list(data) + [0] * ec_len
    for i in range(len(data)):
        coef = res[i]
        if coef != 0:
            for j in range(1, len(gen)):
                res[i + j] ^= _gf_mul(gen[j], coef)
    return res[len(data):]


def _encode_qr_codewords(payload: bytes) -> Tuple[int, List[int]]:
    n = len(payload)
    chosen_ver = None
    for ver in range(1, 7):
        total_data_cw = _QR_VERSIONS_M[ver][0]
        # Mode (4 bits) + char count (8 bits for V1-V9) + data (8*n bits)
        if 4 + 8 + 8 * n <= total_data_cw * 8:
            chosen_ver = ver
            break
    if chosen_ver is None:
        raise ValueError("Payload too long for QR V1-V6")

    total_data_cw, ec_cw_per_block, num_blocks = _QR_VERSIONS_M[chosen_ver]

    bits: List[int] = []

    def _push(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    _push(0b0100, 4)  # Byte mode
    _push(n, 8)
    for b in payload:
        _push(b, 8)

    max_bits = total_data_cw * 8
    terminator = min(4, max_bits - len(bits))
    _push(0, terminator)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_cws: List[int] = []
    for i in range(0, len(bits), 8):
        val = 0
        for j in range(8):
            val = (val << 1) | bits[i + j]
        data_cws.append(val)

    pad_bytes = (0xEC, 0x11)
    pad_idx = 0
    while len(data_cws) < total_data_cw:
        data_cws.append(pad_bytes[pad_idx & 1])
        pad_idx += 1

    # Split into blocks and interleave
    block_size = total_data_cw // num_blocks
    extra_blocks = total_data_cw % num_blocks
    data_blocks: List[List[int]] = []
    ec_blocks: List[List[int]] = []
    offset = 0
    for b_idx in range(num_blocks):
        sz = block_size + (1 if b_idx >= num_blocks - extra_blocks else 0)
        blk = data_cws[offset : offset + sz]
        offset += sz
        data_blocks.append(blk)
        ec_blocks.append(_rs_encode(blk, ec_cw_per_block))

    final_cws: List[int] = []
    max_data_len = max(len(b) for b in data_blocks)
    for i in range(max_data_len):
        for blk in data_blocks:
            if i < len(blk):
                final_cws.append(blk[i])
    for i in range(ec_cw_per_block):
        for ec in ec_blocks:
            final_cws.append(ec[i])

    return chosen_ver, final_cws


def _place_finder(grid: List[List[Optional[bool]]], reserved: List[List[bool]], r0: int, c0: int) -> None:
    size = len(grid)
    for dr in range(-1, 8):
        for dc in range(-1, 8):
            r, c = r0 + dr, c0 + dc
            if not (0 <= r < size and 0 <= c < size):
                continue
            if 0 <= dr <= 6 and 0 <= dc <= 6:
                dark = (
                    dr in (0, 6)
                    or dc in (0, 6)
                    or (2 <= dr <= 4 and 2 <= dc <= 4)
                )
            else:
                dark = False
            grid[r][c] = dark
            reserved[r][c] = True


def _place_alignment(grid: List[List[Optional[bool]]], reserved: List[List[bool]], cr: int, cc: int) -> None:
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            r, c = cr + dr, cc + dc
            dark = max(abs(dr), abs(dc)) in (0, 2)
            grid[r][c] = dark
            reserved[r][c] = True


def _compute_format_bits(ec_level_bits: int, mask_id: int) -> int:
    data = (ec_level_bits << 3) | mask_id
    rem = data << 10
    gen = 0b10100110111
    for shift in range(14, 9, -1):
        if (rem >> shift) & 1:
            rem ^= gen << (shift - 10)
    return ((data << 10) | rem) ^ 0b101010000010010


def _apply_format_bits(grid: List[List[bool]], mask_id: int) -> None:
    size = len(grid)
    # EC Level M = 0b00; fmt has bit 14 as MSB and bit 0 as LSB
    fmt = _compute_format_bits(0b00, mask_id)

    # First copy around top-left finder: bit 14 at (8,0) .. bit 0 at (0,8)
    tl_coords = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    for idx, (r, c) in enumerate(tl_coords):
        grid[r][c] = bool((fmt >> (14 - idx)) & 1)

    # Second copy: bits 14..8 along bottom-left col 8, bits 7..0 along top-right row 8
    br_coords = [
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
        (size - 5, 8), (size - 6, 8), (size - 7, 8),
        (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
        (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
    ]
    for idx, (r, c) in enumerate(br_coords):
        grid[r][c] = bool((fmt >> (14 - idx)) & 1)


def _mask_condition(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2) + ((r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0


def _penalty_score(grid: List[List[bool]]) -> int:
    size = len(grid)
    score = 0

    # Rule 1: 5+ consecutive same-color modules in rows/cols
    for r in range(size):
        run_len = 1
        for c in range(1, size):
            if grid[r][c] == grid[r][c - 1]:
                run_len += 1
            else:
                if run_len >= 5:
                    score += 3 + (run_len - 5)
                run_len = 1
        if run_len >= 5:
            score += 3 + (run_len - 5)

    for c in range(size):
        run_len = 1
        for r in range(1, size):
            if grid[r][c] == grid[r - 1][c]:
                run_len += 1
            else:
                if run_len >= 5:
                    score += 3 + (run_len - 5)
                run_len = 1
        if run_len >= 5:
            score += 3 + (run_len - 5)

    # Rule 2: 2x2 blocks
    for r in range(size - 1):
        for c in range(size - 1):
            v = grid[r][c]
            if grid[r][c + 1] == v and grid[r + 1][c] == v and grid[r + 1][c + 1] == v:
                score += 3

    # Rule 3: Finder-like pattern 1011101 with 4 light modules
    pat1 = [True, False, True, True, True, False, True, False, False, False, False]
    pat2 = [False, False, False, False, True, False, True, True, True, False, True]
    for r in range(size):
        for c in range(size - 10):
            seg = grid[r][c : c + 11]
            if seg == pat1 or seg == pat2:
                score += 40
    for c in range(size):
        for r in range(size - 10):
            seg = [grid[r + k][c] for k in range(11)]
            if seg == pat1 or seg == pat2:
                score += 40

    # Rule 4: Dark ratio
    dark = sum(1 for row in grid for cell in row if cell)
    pct = (dark * 100) / (size * size)
    score += (abs(int(pct) - 50) // 5) * 10
    return score


def generate_qr_matrix(text: str) -> List[List[bool]]:
    """Generate a QR code boolean matrix (True = dark) for the given text."""
    payload = text.encode("utf-8")
    ver, codewords = _encode_qr_codewords(payload)
    size = 17 + 4 * ver

    grid: List[List[Optional[bool]]] = [[None] * size for _ in range(size)]
    reserved: List[List[bool]] = [[False] * size for _ in range(size)]

    _place_finder(grid, reserved, 0, 0)
    _place_finder(grid, reserved, 0, size - 7)
    _place_finder(grid, reserved, size - 7, 0)

    # Alignment patterns
    pos = _ALIGNMENT_POSITIONS[ver]
    for r in pos:
        for c in pos:
            if not reserved[r][c]:
                _place_alignment(grid, reserved, r, c)

    # Timing patterns
    for i in range(8, size - 8):
        dark = (i % 2 == 0)
        if not reserved[6][i]:
            grid[6][i] = dark
            reserved[6][i] = True
        if not reserved[i][6]:
            grid[i][6] = dark
            reserved[i][6] = True

    # Dark module + reserve format areas
    grid[size - 8][8] = True
    reserved[size - 8][8] = True
    for i in range(9):
        if not reserved[8][i]:
            reserved[8][i] = True
        if not reserved[i][8]:
            reserved[i][8] = True
    for i in range(size - 8, size):
        reserved[8][i] = True
    for i in range(size - 7, size):
        reserved[i][8] = True

    # Place data bits in zigzag
    bit_stream: List[int] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            bit_stream.append((cw >> shift) & 1)

    bit_idx = 0
    col = size - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[r][c]:
                    b = bool(bit_stream[bit_idx]) if bit_idx < len(bit_stream) else False
                    bit_idx += 1
                    grid[r][c] = b
        upward = not upward
        col -= 2

    # Evaluate non-stripe mask patterns (100% ISO-18004 compliant, avoids horizontal/vertical scanner artifacts)
    best_grid: Optional[List[List[bool]]] = None
    best_score = 10 ** 9
    for mask_id in (0, 3, 4, 5, 6, 7):
        cand: List[List[bool]] = [[False] * size for _ in range(size)]
        for r in range(size):
            for c in range(size):
                val = bool(grid[r][c])
                if not reserved[r][c] and _mask_condition(mask_id, r, c):
                    val = not val
                cand[r][c] = val
        _apply_format_bits(cand, mask_id)
        sc = _penalty_score(cand)
        if sc < best_score:
            best_score = sc
            best_grid = cand

    assert best_grid is not None
    return best_grid


def generate_qr_svg(text: str, box_size: int = 8, border: int = 5) -> str:
    """Render a crisp standalone SVG QR code for the provided URL/text."""
    matrix = generate_qr_matrix(text)
    n = len(matrix)
    dim = (n + 2 * border) * box_size
    rects: List[str] = []
    for r, row in enumerate(matrix):
        for c, dark in enumerate(row):
            if dark:
                x = (c + border) * box_size
                y = (r + border) * box_size
                rects.append(f'<rect x="{x}" y="{y}" width="{box_size}" height="{box_size}"/>')
    body = "".join(rects)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {dim} {dim}" '
        f'width="{dim}" height="{dim}" shape-rendering="crispEdges">'
        f'<rect width="100%" height="100%" fill="#FFFFFF"/>'
        f'<g fill="#17191D">{body}</g>'
        f'</svg>'
    )


# ---------------------------------------------------------------------------
# LAN IP Discovery & Optional Push Notification Helper
# ---------------------------------------------------------------------------
def get_lan_ips() -> List[str]:
    """Return non-loopback LAN IPv4 addresses, preferring the primary outbound interface."""
    ips: List[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        primary = s.getsockname()[0]
        s.close()
        if primary and not primary.startswith("127.") and not primary.startswith("169.254."):
            ips.append(primary)
    except Exception:
        pass

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass

    if not ips:
        ips.append("127.0.0.1")
    return ips


class PhoneNotifier:
    """Manages optional external push notifications (ntfy.sh) alongside local WebSocket alerts."""

    CONFIG_FILE = os.path.join(BASE_DIR, "phone_config.json")

    def __init__(self) -> None:
        self.ntfy_topic = self._load_topic()
        self.last_push_ts = 0.0
        self.last_push_error: Optional[str] = None

    def _load_topic(self) -> str:
        try:
            if os.path.isfile(self.CONFIG_FILE):
                with open(self.CONFIG_FILE, "r", encoding="utf-8") as f:
                    return str(json.load(f).get("ntfy_topic", "")).strip()
        except Exception:
            pass
        return ""

    def set_topic(self, topic: str) -> str:
        clean = topic.strip().replace("https://ntfy.sh/", "").replace("http://ntfy.sh/", "").strip("/")
        self.ntfy_topic = clean
        try:
            with open(self.CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump({"ntfy_topic": clean}, f)
        except Exception:
            pass
        return clean

    def send_push_async(self, title: str, message: str, cooldown: float = 6.0) -> bool:
        topic = self.ntfy_topic
        if not topic:
            return False
        now = time.time()
        if cooldown > 0 and (now - self.last_push_ts < cooldown):
            return False
        self.last_push_ts = now

        def _post() -> None:
            try:
                req = urllib.request.Request(
                    f"https://ntfy.sh/{topic}",
                    data=message.encode("utf-8"),
                    headers={
                        "Title": title,
                        "Priority": "urgent",
                        "Tags": "rotating_light,warning",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=4.0):
                    pass
                self.last_push_error = None
            except Exception as exc:
                self.last_push_error = str(exc)

        threading.Thread(target=_post, daemon=True).start()
        return True
