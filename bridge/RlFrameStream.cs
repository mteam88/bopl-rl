using System;
using System.IO;
using System.Text;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

// Optional local-duel side stream. Keep the result journal synchronous and
// untouched: its terminal interval isn't known until the following Update.
[DefaultExecutionOrder(-32000)]
public sealed class RlFrameStream : MonoBehaviour
{
    private static readonly bool requested = Environment.GetEnvironmentVariable("BOPL_AGENT_FRAMES") == "1";
    private static RlFrameStream instance;
    private static bool failed;
    private readonly RlFrameLedger ledger = new RlFrameLedger();
    private StreamWriter output;
    private string session;
    private Updater owner;
    private int round, level, botIndex;
    private uint seed;
    private bool pending, focused, capture;

    internal static RlFrameStream Open(string resultsPath, Updater updater, int round, uint seed, int level, int botIndex)
    {
        if (!requested || failed) return null;
        try {
            if (instance == null) {
                if (string.IsNullOrEmpty(resultsPath)) throw new InvalidOperationException("BOPL_AGENT_RESULTS required");
                var go = new GameObject("RlFrameStream");
                DontDestroyOnLoad(go);
                instance = go.AddComponent<RlFrameStream>();
                string name = Path.GetFileNameWithoutExtension(resultsPath);
                instance.session = name.StartsWith(".session-", StringComparison.Ordinal) ? name.Substring(9) : name;
                instance.output = new StreamWriter(new FileStream(resultsPath + ".frames.jsonl", FileMode.CreateNew,
                    FileAccess.Write, FileShare.Read), new UTF8Encoding(false));
            }
            instance.StartRound(updater, round, seed, level, botIndex);
            return instance;
        } catch (Exception e) { Fail(e); return null; }
    }

    private static void Fail(Exception error)
    {
        failed = true;
        Debug.LogError("BOPL_AGENT_FRAMES: disabled: " + error);
    }

    private void StartRound(Updater updater, int id, uint samplerSeed, int map, int index)
    {
        Abort("replaced");
        owner = updater; round = id; seed = samplerSeed; level = map; botIndex = index;
        pending = true;
        focused = Application.isFocused;
        capture = Time.captureFramerate != 0;
        Write("start", null, null); // includes rounds that never get past warmup
    }

    private void Update()
    {
        if (failed) return;
        var report = ledger.Frame(Time.frameCount);
        if (!pending) return;
        focused &= Application.isFocused;
        capture |= Time.captureFramerate != 0;
        if (report != null) Write("frames", report, null);
        else if (owner == null) Abort("scene_unloaded");
    }

    internal void Tick(int episodeTick, bool decided)
    {
        if (!pending || failed) return;
        int frame = Time.frameCount;
        if (episodeTick == 0 && ledger.Begin(round, frame) != null) { Abort("duplicate_begin"); return; }
        if (!ledger.Tick(frame, episodeTick, decided)) Abort("unexpected_tick");
    }

    internal void End(int episodeTicks, int decisions)
    {
        if (pending && !failed && !ledger.End(Time.frameCount, episodeTicks, decisions)) Abort("unexpected_end");
    }

    private void OnApplicationFocus(bool focus)
    {
        if (pending && !focus) { focused = false; ledger.Discontinuity(); }
    }

    private void OnApplicationPause(bool paused)
    {
        if (paused) OnApplicationFocus(false);
    }

    private void Abort(string reason)
    {
        if (pending && !failed) Write("abort", ledger.Stop(), reason);
    }

    private void OnApplicationQuit() { Abort("quit"); }
    private void OnDestroy()
    {
        Abort("destroyed");
        try { output?.Dispose(); } catch (Exception e) { Fail(e); }
    }

    private void Write(string kind, RlFrameLedger.Report report, string reason)
    {
        if (kind != "start") pending = false;
        try {
            // A batched write after close, never per-tick disk I/O. Each trace
            // row is [frame ID, elapsed Stopwatch units, ticks, decisions].
            using (var w = new JsonTextWriter(output) { CloseOutput = false }) {
                w.WriteStartObject();
                w.WritePropertyName("kind"); w.WriteValue(kind);
                w.WritePropertyName("session"); w.WriteValue(session);
                w.WritePropertyName("round"); w.WriteValue(round);
                w.WritePropertyName("seed"); w.WriteValue(seed);
                w.WritePropertyName("level"); w.WriteValue(level);
                w.WritePropertyName("agent_index"); w.WriteValue(botIndex);
                w.WritePropertyName("batch"); w.WriteValue(Application.isBatchMode);
                w.WritePropertyName("capture"); w.WriteValue(capture);
                w.WritePropertyName("focused"); w.WriteValue(focused);
                if (reason != null) { w.WritePropertyName("reason"); w.WriteValue(reason); }
                if (report != null) {
                    w.WritePropertyName("ledger"); JObject.FromObject(report).WriteTo(w);
                    w.WritePropertyName("errors"); w.WriteValue(report.Errors.ToString());
                    w.WritePropertyName("trace"); w.WriteStartArray();
                    for (int i = 0; i < report.Frames; i++) {
                        var s = report.At(i);
                        w.WriteStartArray(); w.WriteValue(s.Frame); w.WriteValue(s.Elapsed);
                        w.WriteValue(s.Ticks); w.WriteValue(s.Decisions); w.WriteEndArray();
                    }
                    w.WriteEndArray();
                }
                w.WriteEndObject();
            }
            output.WriteLine(); output.Flush();
        } catch (Exception e) { Fail(e); }
    }
}
