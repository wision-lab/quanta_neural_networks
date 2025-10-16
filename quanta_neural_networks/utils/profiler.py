"""
Usage:

Just @profile any function to benchmark
"""
import atexit
from functools import wraps
from typing import Optional

from line_profiler import LineProfiler


# Makes the line profiler decorator
# available
# See: https://lothiraldan.github.io/2018-02-18-python-line-profiler-without-magic/


class ResettableProfiler:
    def __init__(self):
        self.functions: list[list] = []
        self.line_profiler: Optional[LineProfiler] = None

    def __call__(self, func):
        index = len(self.functions)

        @wraps(func)
        def wrap(*args, **kw):
            return self.functions[index][1](*args, **kw)

        self.functions.append([func, func])
        return wrap

    def start(self):
        self.line_profiler = LineProfiler()
        for f in self.functions:
            f[1] = self.line_profiler(f[0])

    def stop(self, *, print: bool = True):
        for f in self.functions:
            f[1] = f[0]
        if self.line_profiler and print:
            self.line_profiler.print_stats()

    def reset(self):
        self.stop(print=False)
        self.start()


profiler = LineProfiler()
resettable_profiler = ResettableProfiler()

# Before exiting print stats
atexit.register(profiler.print_stats)
