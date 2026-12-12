using System;
using System.Diagnostics;

// Single-threaded, one D0/repeat-4 duel at a time. Frame is called BEFORE
// simulation on every player-loop frame, even if no simulation work is due.
// No Unity dependency. See README for the boundary and result-join contract.
internal sealed class RlFrameLedger
{
    [Flags]
    public enum Fault
    {
        None = 0, FrameSequence = 1, Clock = 2, WrongFrame = 4, TickSequence = 8,
        DecisionPhase = 16, Totals = 32, EndSequence = 64, Interrupted = 128,
        MissingClose = 256, Capacity = 512, Overlap = 1024
    }

    public readonly struct Sample
    {
        public readonly int Frame, Ticks, Decisions;
        public readonly long Elapsed;
        internal Sample(int frame, int ticks, int decisions, long elapsed)
        {
            Frame = frame; Ticks = ticks; Decisions = decisions; Elapsed = elapsed;
        }
    }

    public sealed class Report
    {
        public readonly int Round, FirstFrame;
        public readonly long Frequency;
        public int? TerminalFrame { get; internal set; }
        public int? ClosingFrame { get; internal set; }
        public Fault Errors { get; internal set; }
        public bool Valid => Errors == Fault.None && ClosingFrame.HasValue;
        public int Ticks { get; internal set; }
        public int Decisions { get; internal set; }
        public int Frames { get; private set; }
        public int ZeroTickFrames { get; private set; }
        public int MultiTickFrames { get; private set; }
        public int MultiDecisionFrames { get; private set; }
        public int MaxTicksPerFrame { get; private set; }
        public int MaxDecisionsPerFrame { get; private set; }
        public int Over60Hz { get; private set; }
        public int Over30Hz { get; private set; }
        public double? TerminalMs { get; private set; }
        public double? P50Ms { get; private set; }
        public double? P95Ms { get; private set; }
        public double? P99Ms { get; private set; }
        public double? MaxMs { get; private set; }

        // Deliberately not a property: don't put the full trace in summary JSON.
        private Sample[] samples;
        public Sample At(int index) => samples[index];

        internal Report(int round, int firstFrame, long frequency)
        {
            Round = round; FirstFrame = firstFrame; Frequency = frequency;
        }

        internal void Finish(Sample[] buffer, int count)
        {
            Frames = count;
            samples = new Sample[count];
            Array.Copy(buffer, samples, count);
            if (count == 0) return;
            var ms = new double[count];
            int ticks = 0, decisions = 0;
            for (int i = 0; i < count; i++) {
                var s = samples[i];
                ticks += s.Ticks; decisions += s.Decisions;
                if (s.Ticks == 0) ZeroTickFrames++;
                if (s.Ticks > 1) MultiTickFrames++;
                if (s.Decisions > 1) MultiDecisionFrames++;
                MaxTicksPerFrame = Math.Max(MaxTicksPerFrame, s.Ticks);
                MaxDecisionsPerFrame = Math.Max(MaxDecisionsPerFrame, s.Decisions);
                // Strictly over budget. Integer division avoids rounding at equality.
                if (s.Elapsed > Frequency / 60) Over60Hz++;
                if (s.Elapsed > Frequency / 30) Over30Hz++;
                ms[i] = 1000.0 * s.Elapsed / Frequency;
            }
            if (ticks != Ticks || decisions != Decisions) Errors |= Fault.Totals;
            if (ClosingFrame.HasValue && samples[count - 1].Frame == TerminalFrame) TerminalMs = ms[count - 1];
            Array.Sort(ms);
            // Same nearest-index convention as RlAgent.Percentile.
            P50Ms = ms[(int)((count - 1) * 0.50 + 0.5)];
            P95Ms = ms[(int)((count - 1) * 0.95 + 0.5)];
            P99Ms = ms[(int)((count - 1) * 0.99 + 0.5)];
            MaxMs = ms[count - 1];
        }
    }

    private readonly Func<long> now;
    private readonly long frequency;
    private readonly bool clockFallback;
    private readonly Sample[] buffer;
    private Report active;
    private int frame, ticks, decisions, count;
    private long start;
    private bool haveFrame, usedFrame;
    private Fault boundary;

    public RlFrameLedger() : this(Stopwatch.GetTimestamp, Stopwatch.Frequency, 65536)
    {
        // Older runtimes may fall back to wall-clock ticks. Do not certify them.
        clockFallback = !Stopwatch.IsHighResolution;
    }
    internal RlFrameLedger(Func<long> clock, long frequency, int capacity)
    {
        if (frequency <= 0 || capacity <= 0) throw new ArgumentOutOfRangeException();
        now = clock ?? throw new ArgumentNullException(nameof(clock));
        this.frequency = frequency;
        buffer = new Sample[capacity];
    }

    // Returns the previous round only on the boundary after End. The frame
    // containing the terminal tick is timed, the next frame is not counted.
    public Report Frame(int frameId)
    {
        long stamp = now();
        boundary = Fault.None;
        if (haveFrame && frameId != unchecked(frame + 1)) boundary |= Fault.FrameSequence;
        if (clockFallback || stamp < 0 || (haveFrame && (start < 0 || stamp <= start))) boundary |= Fault.Clock;
        Report closed = null;
        if (active != null) {
            active.Errors |= boundary;
            if (active.Ticks == 0) active.Errors |= Fault.TickSequence;
            if (count == buffer.Length) active.Errors |= Fault.Capacity;
            else if (haveFrame && boundary == Fault.None) buffer[count++] = new Sample(frame, ticks, decisions, stamp - start);
            if (active.TerminalFrame.HasValue) {
                active.ClosingFrame = frameId;
                closed = Finish();
            }
        }
        frame = frameId; start = stamp; haveFrame = true; usedFrame = false;
        ticks = decisions = 0;
        return closed;
    }

    // Call immediately before the FIRST active tick, after neutral warmup.
    // An unfinished preceding round is returned as invalid, never discarded.
    public Report Begin(int round, int frameId)
    {
        Report interrupted = Stop();
        active = new Report(round, frameId, frequency);
        active.Errors = boundary;
        if (usedFrame) active.Errors |= Fault.Overlap;
        CheckFrame(frameId);
        return interrupted;
    }

    private void CheckFrame(int frameId)
    {
        if (!haveFrame || frameId != frame) active.Errors |= Fault.WrongFrame;
    }

    // episodeTick is the zero-based pre-tick index. decided is observed, not inferred.
    public bool Tick(int frameId, int episodeTick, bool decided)
    {
        if (active == null) return false;
        CheckFrame(frameId);
        if (active.TerminalFrame.HasValue) { active.Errors |= Fault.EndSequence; return false; }
        if (episodeTick != active.Ticks) active.Errors |= Fault.TickSequence;
        if (decided != (episodeTick % 4 == 0)) active.Errors |= Fault.DecisionPhase;
        usedFrame = true;
        ticks++; active.Ticks++;
        if (decided) { decisions++; active.Decisions++; }
        return true;
    }

    // Terminal post-tick counts, from the game and native handle independently.
    public bool End(int frameId, int episodeTicks, int nativeDecisions)
    {
        if (active == null) return false;
        CheckFrame(frameId);
        if (active.TerminalFrame.HasValue) { active.Errors |= Fault.EndSequence; return false; }
        if (ticks == 0 || episodeTicks <= 0) active.Errors |= Fault.EndSequence;
        if (episodeTicks != active.Ticks || nativeDecisions != active.Decisions ||
            (episodeTicks + 3L) / 4 != nativeDecisions) active.Errors |= Fault.Totals;
        active.TerminalFrame = frameId;
        return true;
    }

    // Lost focus/pause: keep collecting, but don't certify uninterrupted timing.
    public void Discontinuity() { if (active != null) active.Errors |= Fault.Interrupted; }

    public Report Stop()
    {
        if (active == null) return null;
        active.Errors |= Fault.MissingClose;
        if (!active.TerminalFrame.HasValue) active.Errors |= Fault.Interrupted;
        return Finish();
    }

    private Report Finish()
    {
        var report = active;
        report.Finish(buffer, count);
        active = null;
        ticks = decisions = count = 0;
        return report;
    }
}
