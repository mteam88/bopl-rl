"""Read only the H01 crash specimen. No core dump bytes are saved or printed."""
import hashlib
from pathlib import Path
import struct
import subprocess


CORE = Path('/var/lib/systemd/coredump/core.python.1000.263512e586394aa789bc773742c1f6f8.3814411.1797087503000000.zst')
SHA = '458b6f0dd517cfe8733e9fad3debd9b3b9d355032aa7cc0d955179b7d6b27dab'
WORLD = 0x7FAEDC39A1D0
STACK_PC = 0x7FAE44B87960 - 13144  # stale unwinder data, not a live frame
LIB = 0x7FB002000000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def extract(stream):
    header = stream.read(64)
    require(header[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<Q', header, 32)[0] == 64,
            'expected the original little-endian ELF64 core')
    stride, count = struct.unpack_from('<HH', header, 54)
    require(stride == 56, 'unexpected program-header size')
    headers = [struct.unpack('<IIQQQQQQ', stream.read(stride)) for _ in range(count)]
    pos = 64 + count * stride

    def read_at(address, size):
        nonlocal pos
        entry = next(h for h in headers if h[0] == 1 and h[3] <= address and address + size <= h[3] + h[5])
        offset = entry[2] + address - entry[3]
        require(offset >= pos, 'out of order core slice')
        while pos < offset:
            chunk = stream.read(min(offset - pos, 1 << 20))
            require(chunk, 'short core')
            pos += len(chunk)
        value = stream.read(size)
        require(len(value) == size, 'short core')
        pos += size
        return value

    pc = struct.unpack('<Q', read_at(STACK_PC, 8))[0] - LIB
    # The node vector precedes the world in this particular compressed dump.
    nodes_ptr = 0x7FAEDC332330
    nodes = read_at(nodes_ptr, 3 * 0x1F8)
    world = read_at(WORLD, 0x2EBE0)
    require(struct.unpack_from('<QQ', world, 0x11A8) == (nodes_ptr, 3), 'wrong Tesla vector')
    require(world[0x2E9C0:].startswith(b'sim panic: fixed division by zero: DivisionByZero;'), 'wrong world')
    cfg = struct.unpack_from('<20I', world, 0x2E910)
    warmup, limit, tick, elapsed = struct.unpack_from('<4I', world, 0x2EBD0)
    require(cfg[6:8] == (warmup, limit) and tick == elapsed + warmup, 'wrong tick counters')
    print(f'PC clue={pc:#x}; config={cfg[:8]}, kits={cfg[11:14]}/{cfg[17:20]}, tick={tick}, elapsed={elapsed}')
    queue = []
    for i in range(3):
        row = nodes[0x1F8*i:0x1F8*(i+1)]
        has_child, child, has_parent, parent, has_line, _ = struct.unpack_from('<6Q', row, 0x28)
        extents = struct.unpack_from('<dd', row, 0x190)
        base, appended = struct.unpack_from('<II', row, 0x1DC)
        active, carried, connected = struct.unpack_from('<3B', row, 0x1EC)
        print(f'node={i} active={active} carried={carried} connected={connected} '
              f'child={child if has_child else None} parent={parent if has_parent else None} '
              f'has_line_entity={has_line} base={base} appended={appended} extents={extents}')
        # Reconstruct the Tesla subset only. This is not the original Vec, which unwound.
        if not carried and connected and has_child and active and not has_line and appended <= tick:
            queue.append((100_000_000 + base, i, extents))
    queue.sort()
    print('Inferred pending Tesla lines (hierarchy, node, extents):', queue)
    require(queue and queue[0] == (100_000_000, 1, (0.0, 0.0)), 'unexpected leading line')


if __name__ == '__main__':
    with CORE.open('rb') as core:
        require(hashlib.file_digest(core, 'sha256').hexdigest() == SHA, 'wrong compressed specimen')
    with subprocess.Popen(['zstd', '-qdc', str(CORE)], stdout=subprocess.PIPE) as process:
        try:
            extract(process.stdout)
        finally:
            process.terminate()  # The remainder has no bearing on this diagnostic.
