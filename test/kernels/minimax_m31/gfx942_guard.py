# SPDX-License-Identifier: Apache-2.0
"""Guard bytes around what a gfx942 launch writes: did it write outside its buffers?

A kernel test compares what a launch left in its buffers with SGLang's bytes. A store
past the end of a buffer that lands in an alignment gap, in a region no test reads or
behind the allocation does not show there. Here a buffer is the middle of a larger
block whose two ends (``GUARD`` bytes each) hold a pattern, the gaps a scratch layout
leaves between its regions hold it too, and the pattern is looked at after every
launch:

    fence = Fence(device)
    out = fence.block("out", (rows, n), torch.bfloat16)       # an output, a pool
    runner.scratch[s] = fence.scratch("scratch", nbytes, layout, rank)
    fence.planted()                           # ahead of the runner's first launch
    fence.announce(led, looks)                # with the check's other records
    with fence.around(
        "layer 3",
        lambda: {"scratch": runner.scratch[s].data_ptr(), "out": out.data_ptr()},
        {"scratch": [layout["pflag"]]},
    ):
        launch(...)
    fence.settle(led)                         # the run's two records

Caught: after a launch a guard's byte is not the pattern. The record names the buffer,
the side (before its start, past its end, in the gap after a region), the bytes
changed, the nearest one's distance from the buffer (in a gap: the first one's from
the region before it and the last one's to the region after it) and the look it
follows; the guard is refilled and the run goes on (``first``: the look the first one
followed).

All clean says no more than this: on these inputs nothing was written within GUARD
bytes of these buffers or into these gaps, as seen after each launch. The record
lists the guarded buffers no look's launch took: nothing was to write those.

Not checked (a failed record, never a pass): the self-proof (``planted``) did not run
ahead of the look, does not cover a guard registered since, or did not find a byte it
spoilt as the one byte it is, in its place; no address was given for the launch, or
an address the launch takes is not its guarded buffer's, ahead of the launch or after
it; a scratch's flags are what they were before the launch (every launch tags them
anew); a look compared another count of bytes than the guards were registered with;
the launch raised (no look is made after it and the exception goes on; the next
launch has its look, and a store the raising one made outside shows there, after
that launch); the run made another count of looks than its check announced from its
plan.

Not seen: a store further than GUARD bytes from every buffer; one into another
buffer's own bytes (the tests' comparisons see the buffers they compare; the scratch
regions no test reads stay unseen); one whose value is the pattern's at that place;
one made and undone within a launch; the peer buffers (the other ranks map them
whole: no room around them); loads; the launches of a step or of a graph replay one
by one (they are seen after the step, after the replay); a launch inside a graph
capture (it does not run there: ``around`` does not look); the addresses a graph
recorded at its capture (around a replay the addresses asked are the runner's of
now; that the replay wrote this scratch shows in its flags, no more); a buffer a
launch writes that its look does not name; a server's memory layout.

Not in a fence at all, of the draft's checks (``gfx942_draft.py``, the first to use
it): the fail-stop worker (``--check stall``: its process is ended on purpose); the
KV write as a candidate of ``check_gfx942.py --segment draft_kv`` (it runs on that
program's buffers); the peer buffer the ranks exchange their partials through.

A look first waits for the device (``torch.cuda.synchronize``: every stream of the
process on it, the current one the MiniMax runners launch on among them); ``sync``,
where a fence is given one, is called instead.

    python test/kernels/minimax_m31/gfx942_guard.py --selftest      (no card)

runs the same registering, spoiling, looking, refilling and recording on CPU tensors
with a stand-in for the launches: it proves the fence's own counts and reports,
nothing about device memory.
"""

import contextlib
import sys

import torch

GUARD = 2 << 20  # bytes of pattern on each side of a buffer: an uncached granule
_C1 = 0x9E3779B97F4A7C15 - (1 << 64)
_C2 = 0xD1B54A32D192ED03


def pattern(sid: int, nbytes: int, device) -> torch.Tensor:
    """Guard ``sid``'s bytes: 8 a group, group i the int64 ``(i + 1) C1 + (sid + 1)
    C2``, wrapping. C1 and C2 are odd: no two groups of a guard are alike, nor two
    guards' groups at the same place, so a guard moved within itself or copied onto
    another guard's start does not match there."""
    add = ((sid + 1) * _C2 + (1 << 63)) % (1 << 64) - (1 << 63)
    groups = torch.arange(1, -(-nbytes // 8) + 1, dtype=torch.int64, device=device)
    return (groups * _C1 + add).view(torch.uint8)[:nbytes].clone()


class Fence:
    """The guarded buffers of one process, the looks at their guards and the records
    they come to."""

    def __init__(self, device, guard: int = GUARD, sync=None):
        self.device, self.guard = torch.device(device), guard
        self.blocks = {}  # name -> (the whole u8 block, its payload's bytes, owner)
        # (buffer, side, first byte, past the last, pattern, how its distances are
        # said: ``head`` from the guard's start, ``tail`` to its end)
        self.guards = []
        self.total = 0  # bytes of guard registered
        self.proven = 0  # guards the self-proof covers
        self.proof = None  # (ok, text) of the self-proof
        self.looks = []  # (ok, text) of every look around a launch
        self.taken = set()  # buffers the launch of a look took
        self.planned = None  # looks the check announced
        self.first = None  # the look the first changed guard followed
        self._sync, self._open, self._led, self._key = sync, None, None, "guard"

    # ------------------------------------------------------------ registering
    def _guard(self, name, lo, hi, side, how):
        assert hi > lo, f"{name}: no byte of guard {side}"
        whole = self.blocks[name][0]
        want = pattern(len(self.guards), hi - lo, whole.device)
        whole[lo:hi] = want
        self.guards.append((name, side, lo, hi, want, how))
        self.total += hi - lo

    def _add(self, name, whole, nbytes, owner=None):
        g = self.guard
        assert name not in self.blocks and whole.numel() == nbytes + 2 * g, name
        self.blocks[name] = (whole, nbytes, owner)
        how, end = "the nearest {} byte(s) from the buffer", g + nbytes
        self._guard(name, 0, g, "before its start", how.format("{tail}"))
        self._guard(name, end, end + g, "past its end", how.format("{head}"))
        return whole[g:end]

    def block(self, name, shape, dtype) -> torch.Tensor:
        """A tensor of ``shape`` and ``dtype``, uninitialized, in a guarded block."""
        nbytes = torch.empty((), dtype=dtype).element_size()
        for s in shape:
            nbytes *= int(s)
        size = nbytes + 2 * self.guard
        whole = torch.empty(size, dtype=torch.uint8, device=self.device)
        return self._add(name, whole, nbytes).view(dtype).view(*shape)

    def scratch(self, name, nbytes, layout, rank=None) -> torch.Tensor:
        """``nbytes`` of zeroed scratch in a guarded block; the gaps that ``layout``
        (region -> (byte offset, bytes)) leaves between its regions are guards too.
        ``rank``: allocated as a runner allocates its hand-off regions (an uncached
        ``PeerBuffer`` of that rank); None: as any tensor (``torch.zeros``)."""
        size, owner = nbytes + 2 * self.guard, None
        if rank is None:
            whole = torch.zeros(size, dtype=torch.uint8, device=self.device)
        else:
            from sgl_amd_mono.common.peer import PeerBuffer

            owner = PeerBuffer(size, None, rank, 1, self.device)
            whole = owner.bytes
        view = self._add(name, whole, nbytes, owner)
        view.zero_()
        end, last, ahead = 0, None, self.total
        for region, (off, n) in sorted(layout.items(), key=lambda kv: kv[1]):
            assert off >= end, f"{name}: {region} starts inside {last}"
            if off > end:
                assert last is not None, f"{name}: no region at its start"
                lo = self.guard + end
                how = (
                    f"the nearest {{head}} byte(s) past {last}, the last {{tail}} "
                    f"byte(s) ahead of {region}"
                )
                self._guard(name, lo, lo + off - end, f"in the gap after {last}", how)
            end, last = off + n, region
        assert end == nbytes, f"{name}: the layout ends at {end}, not at {nbytes}"
        # the gaps' guards: every byte of the scratch that is no region's
        gaps = nbytes - sum(n for _, n in layout.values())
        assert self.total - ahead == gaps, (name, self.total - ahead, gaps)
        return view

    def ptr(self, name) -> int:
        """The address of the buffer ``name`` (its payload's first byte)."""
        return self.blocks[name][0].data_ptr() + self.guard

    def close(self) -> None:
        for _, _, owner in self.blocks.values():
            if owner is not None:
                owner.close()
        self.blocks, self.guards, self.total, self.proven = {}, [], 0, 0

    # ------------------------------------------------------------ looking
    def look(self, only=None):
        """(bytes of guard compared, [(buffer, side, bytes changed, the first one's
        distance from what the guard follows, the last one's to what follows the
        guard, how they are said)]) once the device is idle; ``only``: one buffer's
        guards. A changed guard is refilled."""
        if self._sync is not None:
            self._sync()
        elif self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        mine = [g for g in self.guards if only is None or g[0] == only]
        compared, bad = 0, 0
        for name, _, lo, hi, want, _ in mine:
            seg = self.blocks[name][0][lo:hi]
            compared += seg.numel()
            bad = bad + (seg != want).sum()  # a device scalar: one transfer a look
        found = []
        if int(bad):
            for name, side, lo, hi, want, how in mine:
                seg = self.blocks[name][0][lo:hi]
                at = torch.nonzero(seg != want).flatten()
                if at.numel():
                    head, tail = int(at.min()) + 1, hi - lo - int(at.max())
                    found.append((name, side, int(at.numel()), head, tail, how))
                    seg.copy_(want)
        return compared, found

    @staticmethod
    def _words(found) -> str:
        return "; ".join(
            f"{name}: {n} byte(s) {side}, " + how.format(head=head, tail=tail)
            for name, side, n, head, tail, how in found
        )

    def planted(self):
        """The self-proof, ahead of the first launch: of every guard the byte next to
        the buffer and the furthest one are spoilt in turn; each must be found as
        that one byte, in its place, and the guards must be whole after. -> (ok,
        text), kept as ``proof``."""
        self.proven, self.proof = 0, self._planted()
        if self.proof[0]:
            self.proven = len(self.guards)
        return self.proof

    def _planted(self):
        if not self.guards:
            return False, "NOT RUN: no guard is registered"
        spoilt = 0
        for name, side, lo, hi, _, how in list(self.guards):
            whole = self.blocks[name][0]
            mine = sum(g[3] - g[2] for g in self.guards if g[0] == name)
            for j in sorted({0, hi - lo - 1}):
                whole[lo + j] = int(whole[lo + j]) ^ 0xFF
                one = [(name, side, 1, j + 1, hi - lo - j, how)]
                compared, found = self.look(name)
                if compared != mine or found != one:
                    return False, (
                        f"NOT RUN: one byte spoilt ({self._words(one)}); the look "
                        f"({compared} of {mine} bytes) found "
                        f"{self._words(found) or 'nothing'}"
                    )
                spoilt += 1
        compared, found = self.look()
        if compared != self.total or found:
            return False, (
                f"NOT RUN: after the self-proof {compared} of {self.total} bytes "
                f"compared; found {self._words(found) or 'nothing'}"
            )
        return True, (
            f"{spoilt} spoilt bytes of {len(self.guards)} guards ({self.total} bytes, "
            f"{len(self.blocks)} buffers) found one by one; the guards whole after"
        )

    def _wrong(self, using, when, named=None) -> list:
        taken = using() if using else {}
        if not taken:  # said once a look
            return ["no address the launch takes was given"] * (when != "after")
        out = []
        for name, p in taken.items():
            if name not in self.blocks:
                out.append(f"{name}, at {p:#x} {when} the launch, is no guarded buffer")
                continue
            if named is not None:
                named.add(name)
            if p != self.ptr(name):
                out.append(
                    f"{name} is at {p:#x} {when} the launch, its guarded buffer at "
                    f"{self.ptr(name):#x}"
                )
        return out

    def _flags(self, name, off, n) -> torch.Tensor:
        return self.blocks[name][0][self.guard + off : self.guard + off + n]

    def before(self, launch: str, using, flags=None, idle=False) -> None:
        """Ahead of the launch ``launch``. ``using()``: buffer -> the address the launch
        takes for it now (asked again after the launch); ``flags``: scratch -> [(byte
        offset, bytes)] of regions every such launch tags (its mailbox pairs): each
        must differ after it. ``idle``: a launch that runs nothing (a warm-up's): its
        buffers do not count as taken."""
        assert self._open is None, f"{self._open[0]}: no look after it"
        kept = [
            (name, off, n, self._flags(name, off, n).clone())
            for name, ranges in (flags or {}).items()
            for off, n in ranges
        ]
        self._open = (launch, using, kept, self._wrong(using, "ahead of"), idle)

    def after(self):
        """After the launch ``before`` named: (ok, text)."""
        launch, using, kept, wrong, idle = self._open
        self._open = None
        compared, found = self.look()
        wrong = wrong + self._wrong(using, "after", None if idle else self.taken)
        same = sorted(
            {
                name
                for name, off, n, was in kept
                if bool((self._flags(name, off, n) == was).all())
            }
        )
        if same:
            wrong.append(f"flags of {', '.join(same)} are what they were before it")
        if compared != self.total or not compared:
            wrong.append(f"{compared} bytes of guard compared, {self.total} registered")
        if self.proven != len(self.guards):
            n = len(self.guards)
            wrong.append(f"the self-proof covers {self.proven} of {n} guards")
        if found and self.first is None:
            self.first = launch
        outside = f"WROTE OUTSIDE, seen after {launch}: {self._words(found)}"
        if wrong:
            text = f"NOT CHECKED after {launch}: " + "; ".join(wrong)
            return False, text + (f"; {outside}" if found else "")
        if found:
            return False, outside
        n = len(self.guards)
        return True, f"after {launch}: {compared} bytes of {n} guards as they were"

    # ------------------------------------------------------------ the records
    def announce(self, led, looks: int, key: str = "guard") -> None:
        """With a check's other announcements, ahead of its launches: the run's two
        records in the ledger ``led`` (``gfx942_judge.Ledger``) and the looks the
        check's plan comes to, one a launch (a step, a replay) ``around`` wraps."""
        self._led, self._key, self.planned = led, key, looks
        led.expect(f"{key}.planted")
        led.expect(f"{key}.looks")
        led.note(f"{key}: {looks} looks announced")

    def _keep(self, ok: bool, text: str) -> None:
        """A look's verdict: counted, and said at once where it is no pass."""
        self.looks.append((ok, text))
        if not ok and self._led is not None:
            self._led.note(f"{self._key}: {text}")
        elif not ok:
            print(f"GUARD {text}", flush=True)

    @contextlib.contextmanager
    def around(self, launch: str, using, flags=None, idle=False):
        """The looks of ``before`` and ``after`` around a launch (a step, a replay):
        counted, kept in ``looks``, and said at once where it is no pass. Inside a
        graph capture the launch does not run: no look, none counted. A launch that
        raises has no look after it: it is kept as one that was not checked, the
        exception goes on, and the fence is ready for the next launch's look."""
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            yield
            return
        self.before(f"look {len(self.looks) + 1} ({launch})", using, flags, idle)
        try:
            yield
        except BaseException as e:
            if self._open is not None:  # (still open: no look was made after it)
                what, self._open = self._open[0], None
                raised = type(e).__name__
                self._keep(
                    False, f"NOT CHECKED after {what}: the launch raised {raised}"
                )
            raise
        self._keep(*self.after())

    def settle(self, led) -> None:
        """The run's two records: the self-proof; every look clean, and as many looks
        as the check announced. The second lists the guarded buffers no look's launch
        took (a buffer a launch writes and its look does not name would be among
        them)."""
        ok, text = self.proof or (False, "NOT RUN: no self-proof ahead of the launches")
        led.claim(f"{self._key}.planted", ok, text)
        bad = [text for ok, text in self.looks if not ok]
        n = len(self.looks)
        if bad:
            ok, text = False, f"{len(bad)} of {n} looks failed; the first: {bad[0]}"
        elif not n or n != self.planned:
            ok, text = False, f"NOT CHECKED: {n} looks, {self.planned} announced"
        else:
            ok, text = (
                True,
                (
                    f"{n} looks, as announced; after each, {self.total} bytes of "
                    f"{len(self.guards)} guards as they were"
                ),
            )
        spare = sorted(set(self.blocks) - self.taken)
        if spare:
            text += f"; guarded, and taken by no look's launch: {', '.join(spare)}"
        led.claim(f"{self._key}.looks", ok, text)


# ---------------------------------------------------------------- the self-test
def _selftest() -> int:
    """On CPU tensors, launches that are a function writing where it is told."""
    import io

    import gfx942_judge as J

    bad = []

    def want(ok, what, said=""):
        tail = f": {said}" if said != "" else ""
        print(f"GUARD {'ok  ' if ok else 'FAIL'} {what}{tail}")
        if not ok:
            bad.append(what)

    g = 64
    layout = {"flag": (0, 16), "a": (256, 100), "b": (512, 300)}

    def scene():
        fence = Fence("cpu", guard=g)
        out = fence.block("out", (4, 6), torch.int16)
        res = fence.block("res", (3, 8), torch.float32)
        scr = fence.scratch("scratch", 812, layout)

        def here():
            return {"out": out.data_ptr(), "scratch": scr.data_ptr()}

        def run(name, write=None, using=here, tag=True, idle=False):
            """A launch: it fills its outputs, tags its flags, and may write where
            ``write`` (block, byte of the whole block, bytes) says."""
            with fence.around(name, using, {"scratch": [layout["flag"]]}, idle):
                out.fill_(7)
                res.fill_(1.5)
                if tag:
                    scr[:16] += 1
                if write is not None:
                    block, at, n = write
                    fence.blocks[block][0][at : at + n] ^= 0xFF
            return fence.looks[-1]

        return fence, out, run

    fence, out, run = scene()
    want(fence.total == 6 * g + 240 + 156, "the bytes of guard registered", fence.total)
    heads = {bytes(guard[4][:8].tolist()) for guard in fence.guards}
    want(len(heads) == len(fence.guards), "no two guards start alike", len(heads))
    ok, text = run("ahead of the self-proof")
    hit = text.startswith("NOT CHECKED") and "the self-proof covers 0 of 8" in text
    want(not ok and hit, "a look ahead of the self-proof is not checked", text)
    ok, text = fence.planted()
    want(ok and fence.proven == 8, "the self-proof", text)
    ok, text = run("inside")
    want(ok, "a launch that stays inside is clean", text)
    ok, text = run("past res", ("res", g + 96 + 4, 2))
    hit = "res: 2 byte(s) past its end, the nearest 5 byte(s)" in text
    want(not ok and hit and "(past res)" in text, "two bytes past the end of res", text)
    ok, text = run("before out", ("out", g - 3, 1))
    hit = "out: 1 byte(s) before its start, the nearest 3 byte(s)" in text
    want(not ok and hit, "a byte before the start of out", text)
    ok, text = run("gap", ("scratch", g + 356 + 10, 1))
    hit = "scratch: 1 byte(s) in the gap after a, the nearest 11 byte(s) past a" in text
    hit = hit and "the last 146 byte(s) ahead of b" in text
    want(not ok and hit, "a byte in the gap after a, by both its ends", text)
    hit = fence.first is not None and "(past res)" in fence.first
    want(hit, "the first look that saw a write outside", fence.first)
    ok, text = run("inside again")
    want(ok, "clean again: the guards were refilled", text)
    ok, text = run("elsewhere", using=lambda: {"out": out.data_ptr() + 2})
    hit = "ahead of the launch" in text and "after the launch" in text
    want(
        not ok and text.startswith("NOT CHECKED") and hit,
        "a launch on another buffer is not checked",
        text,
    )
    ok, text = run("unnamed", using=None)
    hit = text.startswith("NOT CHECKED") and "no address the launch takes" in text
    want(not ok and hit, "a launch with no address is not checked", text)
    ok, text = run("stranger", using=lambda: {"other": 4096})
    hit = text.startswith("NOT CHECKED") and "is no guarded buffer" in text
    want(not ok and hit, "a launch on a buffer of no name is not checked", text)
    ok, text = run("untagged", tag=False)
    hit = text.startswith("NOT CHECKED") and "flags of scratch" in text
    want(not ok and hit, "a launch that tags nothing is not checked", text)
    fence.block("late", (2,), torch.int64)
    ok, text = run("a buffer since the self-proof")
    hit = text.startswith("NOT CHECKED") and "the self-proof covers 8 of 10" in text
    want(not ok and hit, "a guard registered after the self-proof is not checked", text)
    ok, text = fence.planted()
    want(ok and fence.proven == 10, "the self-proof again", text)
    ok, text = run("inside, proven again")
    want(ok, "clean once every guard is in the self-proof", text)
    name, side, lo, hi, pat, how = fence.guards[0]
    fence.guards[0] = (name, side, lo, hi - 1, pat[:-1], how)
    ok, text = run("short")
    hit = text.startswith("NOT CHECKED") and "bytes of guard compared" in text
    want(not ok and hit, "a guard compared short is not checked", text)
    # a launch that raises: kept as a look that was not checked, the exception goes
    # on, and the next launch has its look
    fence, out, run = scene()
    fence.planted()
    raised = None
    try:
        with fence.around("raising", lambda: {"out": out.data_ptr()}):
            raise RuntimeError("the launch failed")
    except RuntimeError as e:
        raised = e
    kept = fence.looks[-1] if fence.looks else (True, "no look was kept")
    said = "NOT CHECKED after look 1 (raising): the launch raised RuntimeError"
    hit = raised is not None and kept == (False, said)
    ok, text = run("after it")
    hit = hit and ok and len(fence.looks) == 2 and "look 2 (after it)" in text
    want(hit, "a launch that raised is not checked, and the next has its look", kept[1])

    def ledger(looks, runs, proof=True, write=None, settle=True, idle=False):
        fence, _, run = scene()
        led = J.Ledger("guard self-test", out=io.StringIO())
        if proof:
            fence.planted()
        fence.announce(led, looks)
        for n in range(runs):
            run(f"launch {n}", write if n == 1 else None, idle=idle)
        if settle:
            fence.settle(led)
        return led, {r["key"]: (r["status"], r["detail"]) for r in led.records}

    led, recs = ledger(3, 3)
    hit = [recs[k][0] for k in ("guard.planted", "guard.looks")] == ["PASS", "PASS"]
    want(led.passed() and hit, "three clean looks of three announced pass", recs)
    spare = "guarded, and taken by no look's launch: "
    hit = recs["guard.looks"][1].endswith(spare + "res")
    want(hit, "the buffer no launch took is listed", recs["guard.looks"][1])
    led, recs = ledger(3, 3, idle=True)
    hit = recs["guard.looks"][1].endswith(spare + "out, res, scratch")
    want(led.passed() and hit, "an idle launch takes no buffer", recs["guard.looks"][1])
    led, recs = ledger(3, 2)
    hit = recs["guard.looks"][1].startswith("NOT CHECKED: 2 looks, 3 announced")
    want(not led.passed() and hit, "fewer looks than announced fail", recs)
    led, recs = ledger(2, 3)
    hit = recs["guard.looks"][1].startswith("NOT CHECKED: 3 looks, 2 announced")
    want(not led.passed() and hit, "more looks than announced fail", recs)
    led, recs = ledger(3, 3, write=("res", g + 96, 1))
    hit = "1 of 3 looks failed" in recs["guard.looks"][1]
    hit = hit and "WROTE OUTSIDE" in recs["guard.looks"][1]
    want(not led.passed() and hit, "a write outside fails the run", recs)
    led, recs = ledger(3, 3, proof=False)
    hit = recs["guard.planted"][1].startswith("NOT RUN")
    hit = hit and recs["guard.looks"][0] == "FAIL"
    want(not led.passed() and hit, "no self-proof fails the run", recs)
    led, recs = ledger(3, 3, settle=False)
    want(len(led.missing()) == 2, "an unsettled run misses its records", led.missing())
    print(f"GUARD SELFTEST {'FAIL: ' + '; '.join(bad) if bad else 'PASS'}")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:] != ["--selftest"]:
        sys.exit(__doc__)
    sys.exit(_selftest())
