#!/usr/bin/env python3
"""Time from a key press to the finished result on the screen, the same way for each program.
live.py FILE ROUNDS NAME=PROGRAM... : programs take turns; prints medians in ms."""
import os, pty, sys, time, select, fcntl, termios, struct, signal, statistics, subprocess, re, pyte
FILE, ROUNDS = sys.argv[1], int(sys.argv[2]); PROGS = [a.split('=', 1) for a in sys.argv[3:]]
TOTAL = sum(b.count(b'\n') for b in iter(lambda f=open(FILE, 'rb'): f.read(1 << 24), b''))
QUERIES = [('a',), ('s', 'r', 'c'), tuple('chrbrowsui'), tuple('webkitlayouttest'), tuple('zzzzqqq')]
ENV = {k: v for k, v in os.environ.items() if not k.startswith(('FZF_', 'FZR_'))} | {'TERM': 'xterm-256color', 'SHELL': '/bin/sh'}

def count(query):
    out = subprocess.run([PROGS[0][1], '--filter', query], stdin=open(FILE), stdout=subprocess.PIPE, env=ENV).stdout
    return out.count(b'\n')

class Session:
    def __init__(self, program):
        self.start = time.perf_counter()
        self.fd, tty = pty.openpty()
        fcntl.ioctl(tty, termios.TIOCSWINSZ, struct.pack('HHHH', 40, 120, 0, 0))
        self.pid = os.fork()
        if self.pid == 0:
            os.login_tty(tty)
            os.dup2(os.open(FILE, os.O_RDONLY), 0)
            # What is chosen must not end up among the drawing.
            os.dup2(os.open('/dev/null', os.O_WRONLY), 1)
            os.execve(program, [program, '--no-separator', '--no-scrollbar'], ENV)
        os.close(tty)
        # A model of the screen, as programs may write only what has changed.
        self.screen = pyte.Screen(120, 40); self.stream = pyte.ByteStream(self.screen)
    def counter(self):
        for row in reversed(self.screen.display):
            if m := re.match(r'\s*(\d+/\d+)( \(\d+%\))?\s*$', row): return m[1]
    def wait(self, text, since, limit=float(os.environ.get('LIMIT', 30))):
        """Time until the counter shows `text`: when those bytes came, not when we were done with them."""
        while True:
            left = since + limit - time.perf_counter()
            if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                raise SystemExit(f'never saw {text}; the screen is\n' + '\n'.join(self.screen.display[-5:]))
            # Reads until 1 ms of silence before it looks at anything, so that slow
            # interpreting does not hold up a program that writes more.
            pieces = []
            while select.select([self.fd], [], [], 0.001)[0]:
                data = os.read(self.fd, 1 << 16); pieces.append((time.perf_counter(), data))
                # As a terminal does: an answer to each question, in order.
                for q in re.findall(rb'\x1b\[(6n|0?c|\?2004\$p)', data):
                    os.write(self.fd, {b'6': b'\x1b[1;1R', b'?': b'\x1b[?2004;2$y'}.get(q[:1], b'\x1b[?62c'))
            for now, data in pieces:
                if os.environ.get('TRACE'): print(f'{(now - since) * 1000:8.1f} {data[:150]!r}')
                self.stream.feed(re.sub(rb'\x1b\[[?>=][0-9;]*(\$p|u|q|m)', b'', data))
                if self.counter() == text: found = now; break
            else: continue
            for _, data in pieces[pieces.index((now, data)) + 1:]: self.stream.feed(data)
            return (found - since) * 1000
    def keys(self, keys, text):
        while select.select([self.fd], [], [], 0)[0]: self.stream.feed(os.read(self.fd, 1 << 16))
        since = time.perf_counter(); os.write(self.fd, keys)
        return self.wait(text, since)
    def end(self):
        os.write(self.fd, b'\x1b'); t = time.perf_counter() + 5
        while time.perf_counter() < t:
            if os.waitpid(self.pid, os.WNOHANG)[0]: break
            if select.select([self.fd], [], [], 0.02)[0]:
                try: os.read(self.fd, 1 << 16)
                except OSError: pass
        else: os.kill(self.pid, signal.SIGKILL); os.waitpid(self.pid, 0)
        os.close(self.fd)

counts = {q[:i + 1]: count(''.join(q[:i + 1])) for q in QUERIES for i in range(len(q))}
rows = {}
for r in range(ROUNDS):
    for name, program in PROGS[r % len(PROGS):] + PROGS[:r % len(PROGS)]:
        s = Session(program); full = f'{TOTAL}/{TOTAL}'
        rows.setdefault(('all items loaded and shown', name), []).append(s.wait(full, s.start))
        for q in QUERIES:
            time.sleep(0.25)
            # The whole query at once, as when pasted; then cleared, then key by key, each after the last is done.
            rows.setdefault((f'{"".join(q)!r} at once', name), []).append(s.keys(''.join(q).encode(), f'{counts[q]}/{TOTAL}'))
            s.keys(b'\x15', full); time.sleep(0.25)
            worst = 0
            for i, key in enumerate(q):
                n = counts[q[:i + 1]]
                if i and n == counts[q[:i]]:  # the count would not change on the screen
                    os.write(s.fd, key.encode()); time.sleep(0.3); continue
                worst = max(worst, s.keys(key.encode(), f'{n}/{TOTAL}'))
            rows.setdefault((f'{"".join(q)!r} typed, slowest key', name), []).append(worst)
            s.keys(b'\x15', full)
        s.end()
names = [n for n, _ in PROGS]
print(f'{"":42}' + ''.join(f'{n:>12}' for n in names) + '       ratio')
for what in dict.fromkeys(k[0] for k in rows):
    m = [statistics.median(rows[what, n]) for n in names]
    print(f'{what:42}' + ''.join(f'{x:10.1f}ms' for x in m) + f'{m[-1] / m[0]:10.1f}x')
