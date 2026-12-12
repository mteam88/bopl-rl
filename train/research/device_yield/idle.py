"""Only at evaluation block boundaries. Never release a block while another job is present."""
from pathlib import Path
import re
import time

SOURCE = Path(__file__).resolve()
_BUSY = re.compile(r'other GPU compute job or unknown utilization: [1-9][0-9]*, /[^,\n]+, [0-9]+')


def check(preflight, *, allow_self=False):
    if not allow_self:
        return preflight()  # no queue on initial reservation
    until = time.monotonic() + 120
    while True:
        try:
            preflight(allow_self=True)  # includes current pauses, disk and free-memory vetoes
        except ValueError as error:
            if not _BUSY.fullmatch(str(error)):
                raise
            if time.monotonic() + 2 >= until:
                raise TimeoutError('GPU did not clear at block boundary') from error
            print('GPU busy; yielding before next block', flush=True)
            time.sleep(2)
            continue
        if time.monotonic() >= until:
            raise TimeoutError('GPU check deadline')
        return
