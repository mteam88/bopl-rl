"""Exploratory test after pilot: isolate attribution from event timing."""
import ctypes as C
import tempfile
from probe import Environment, games, LIB, REWARD, style_compile, STYLE

LIB.fixture.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_float)]
LIB.fixture.restype = C.c_int
program = style_compile.compile_files([STYLE]).data
with tempfile.TemporaryDirectory(prefix='pay-fixture-') as tmp:
    games.configure(tmp)
    for creator_only in (0, 1):
        with Environment(seed=81272999, map_id=3, delay=0, reward=REWARD, limit=10800) as env:
            for i in range(2):
                env.set_layout(i, 4, ablate=112)
            assert env.install_style(program) == 1
            values = (C.c_float*2)()
            assert LIB.fixture(env.handle, creator_only, values) == 0
            print('creator_only', creator_only, 'kill', values[0], 'style', values[1])
            assert abs(values[0]-.288)<2e-6 and abs(values[1]-.6*(1-creator_only))<2e-6
