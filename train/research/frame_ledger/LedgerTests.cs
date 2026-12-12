using System;
using System.Diagnostics;
using Fault = RlFrameLedger.Fault;
using Report = RlFrameLedger.Report;

static class LedgerTests
{
    private static long time;
    private static int checks;
    private static RlFrameLedger New(int capacity = 512)
    {
        time = 1000000000000000000L; // retain small deltas against a large epoch
        return new RlFrameLedger(() => time, 60000, capacity);
    }
    private static void Check(bool ok, string name)
    {
        if (!ok) throw new Exception(name);
        checks++;
    }
    private static void Reject(Report r, Fault error)
    {
        Check(r != null && !r.Valid && (r.Errors & error) == error, "missing fault: " + error);
    }
    private static void Cadence()
    {
        var l = New();
        l.Frame(39); time += 60000; // idle frame is excluded
        l.Frame(40); Check(l.Begin(2, 40) == null, "fresh");
        int n = 0;
        for (int i = 0; i < 120; i++) {
            if (i % 2 == 0) { l.Tick(40 + i, n, n % 4 == 0); n++; }
            time += 500;
            Check(l.Frame(41 + i) == null, "don't close early");
        }
        // Two hitstop-only frames (no ticks), then six ticks in one catch-up
        // including decisions 60 and 64. Budget equality must NOT count as over.
        time += 1000; l.Frame(161);
        time += 2000; l.Frame(162);
        for (; n < 66; n++) l.Tick(162, n, n % 4 == 0);
        time += 3000; l.Frame(163);
        l.Tick(163, 66, false);
        Check(l.End(163, 67, 17), "terminal");
        time += 6000;
        var r = l.Frame(164);
        Check(r.Valid && r.Round == 2 && r.FirstFrame == 40 && r.TerminalFrame == 163 && r.ClosingFrame == 164, "frame bounds");
        Check(r.Frames == 124 && r.Ticks == 67 && r.Decisions == 17 && r.ZeroTickFrames == 62, "120 Hz denominator");
        Check(r.MultiTickFrames == 1 && r.MultiDecisionFrames == 1 && r.MaxTicksPerFrame == 6 && r.MaxDecisionsPerFrame == 2, "catch-up");
        Check(r.Over60Hz == 3 && r.Over30Hz == 2 && r.MaxMs == 100 && r.TerminalMs == 100, "strict thresholds + terminal stall");
        Check(r.P50Ms == 1000.0 / 120 && r.P95Ms == r.P50Ms && r.P99Ms == 50, "ordered percentiles");
        for (int i = 0; i < 120; i++) {
            var s = r.At(i);
            Check(s.Frame == i + 40 && s.Elapsed == 500 && s.Ticks == 1 - i % 2 && s.Decisions == (i % 8 == 0 ? 1 : 0), "trace");
        }
        Check(r.At(122).Elapsed == 3000 && r.At(122).Ticks == 6 && r.At(122).Decisions == 2, "stall joined to correct frame");
        Check(l.Stop() == null, "no duplicate reports");
        Check(l.Begin(3, 164) == null, "next round can start on closing boundary");
        l.Tick(164, 0, true); l.End(164, 1, 1); time += 1000;
        var next = l.Frame(165);
        Check(next.Valid && next.Round == 3 && next.Frames == 1 && next.Ticks == 1 && next.Over60Hz == 0, "one-frame round");
        Check(r.At(0).Elapsed == 500 && r.Round == 2, "previous trace isolated");
    }
    private static RlFrameLedger Started(int frame = 9, int capacity = 8)
    {
        var l = New(capacity);
        l.Frame(frame); l.Begin(1, frame); l.Tick(frame, 0, true);
        return l;
    }
    private static void Broken()
    {
        foreach (int frame in new[] {8, 9, 11}) {
            var l = Started(); l.End(9, 1, 1); time += 10;
            Reject(l.Frame(frame), Fault.FrameSequence);
        }
        foreach (int delta in new[] {0, -1000}) {
            var l = Started(); l.End(9, 1, 1); time += delta;
            Reject(l.Frame(10), Fault.Clock);
        }
        var a = Started(); a.End(9, 1, 1); var quit = a.Stop();
        Reject(quit, Fault.MissingClose);
        Check(quit.Frames == 0 && !quit.ClosingFrame.HasValue && !quit.TerminalMs.HasValue, "never estimate missing interval");
        Check(!a.Tick(10, 0, true) && !a.End(10, 1, 1), "inactive callbacks");
        a = Started(); a.End(9, 1, 1); Reject(a.Begin(2, 9), Fault.MissingClose);
        a.Tick(9, 0, true); a.End(9, 1, 1); time += 1000;
        Reject(a.Frame(10), Fault.Overlap);
        a = Started(); time += 1000; a.Frame(10);
        Reject(a.Begin(2, 10), Fault.Interrupted | Fault.MissingClose);
        a.Tick(10, 0, true); a.End(10, 1, 1); time += 1000;
        Check(a.Frame(11).Valid, "clean restart after interrupted round");
        a = Started(); a.Discontinuity(); a.End(9, 1, 1); time += 1000;
        Reject(a.Frame(10), Fault.Interrupted);
        a = Started(); a.Tick(10, 1, false); a.End(10, 2, 1); time += 1000;
        Reject(a.Frame(10), Fault.WrongFrame);
        a = New(); a.Begin(1, 9); a.Tick(9, 0, true); a.End(9, 1, 1); time += 1000;
        Reject(a.Frame(10), Fault.WrongFrame);
        a = Started(); a.Tick(9, 2, false); a.End(9, 2, 1); time += 1000;
        Reject(a.Frame(10), Fault.TickSequence);
        a = Started(); a.End(9, 2, 1); time += 1000;
        Reject(a.Frame(10), Fault.Totals);
        a = Started(); a.End(9, 1, 2); time += 1000;
        Reject(a.Frame(10), Fault.Totals);
        a = Started(); // same totals, second decision one tick too early
        for (int i = 1; i <= 4; i++) a.Tick(9, i, i == 3);
        a.End(9, 5, 2); time += 1000;
        Reject(a.Frame(10), Fault.DecisionPhase);
        a = Started(); a.End(9, 1, 1);
        Check(!a.End(9, 1, 1) && !a.Tick(9, 1, false), "post-terminal reentry");
        time += 1000; Reject(a.Frame(10), Fault.EndSequence);
        a = Started(); time += 1000; a.Frame(10); a.End(10, 1, 1); time += 1000;
        Reject(a.Frame(11), Fault.EndSequence);
        a = Started(9, 1); time += 1000; a.Frame(10); a.Tick(10, 1, false); a.End(10, 2, 1); time += 1000;
        Reject(a.Frame(11), Fault.Capacity | Fault.Totals);
        a = Started(int.MaxValue); a.End(int.MaxValue, 1, 1); time += 1000;
        Check(a.Frame(int.MinValue).Valid, "contiguous signed frame counter rollover");
    }
    private static void RealClock()
    {
        var l = new RlFrameLedger();
        long before = Stopwatch.GetTimestamp();
        l.Frame(1); l.Begin(0, 1); l.Tick(1, 0, true); l.End(1, 1, 1);
        long from = Stopwatch.GetTimestamp();
        // Bounded work, not a latency measurement or a sleep-based threshold.
        System.Threading.Thread.SpinWait(10000);
        long to = Stopwatch.GetTimestamp();
        var r = l.Frame(2);
        long after = Stopwatch.GetTimestamp();
        Check(r.Valid && r.Frequency == Stopwatch.Frequency && r.At(0).Elapsed >= to - from && r.At(0).Elapsed <= after - before, "real monotonic bracket");
    }
    public static void Main()
    {
        Cadence(); Broken(); RealClock();
        Console.WriteLine("Frame ledger: " + checks + " checks passed");
    }
}
