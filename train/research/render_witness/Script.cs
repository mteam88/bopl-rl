// Synthetic local inputs only. The probe is not a controller and measures no latency.
using System;
using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.SceneManagement;

static class SeatProbe
{
    static readonly string dir = Environment.GetEnvironmentVariable("BOPL_RENDER_WITNESS");
    static readonly int caster = int.Parse(Environment.GetEnvironmentVariable("BOPL_AGENT_SEAT")) - 1;
    static readonly bool hidden = Environment.GetEnvironmentVariable("FADE") == "1";
    static readonly bool drill = Environment.GetEnvironmentVariable("BOPL_AGENT_KIT") == "19,26,2";
    static readonly int[] samples = drill ? new[] {280, 332, 344, 360, 408} : new[] {24, 120, 128, 192, 204, 236};
    static int quitAt = int.MaxValue;
    public static void Start()
    {
        Time.captureFramerate = 60;
        if (Keyboard.current == null) InputSystem.AddDevice<Keyboard>();
        if (Mouse.current == null) InputSystem.AddDevice<Mouse>();
        Debug.Log("RW renderer=" + SystemInfo.graphicsDeviceName);
    }
    public static void Frame()
    {
        if (Time.frameCount == 30) {
            Application.targetFrameRate = -1;
            SceneManager.LoadScene("CharacterSelect");
        }
        if (Time.frameCount >= quitAt) Application.Quit();
        if (Time.frameCount > 1800) Application.Quit(4);
    }
    public static PlayerInit Human()
    {
        Settings.Get().NumberOfAbilities = 3;
        Settings.Get().Stocks = 0;
        return new PlayerInit { team=1, color=0, ability0=19, ability1=drill ? 26 : 4,
            ability2=drill ? 2 : 14, inputDevice=InputSystem.AddDevice<Gamepad>(), usesKeyboardMouse=false };
    }
    public static ushort Buttons(int t, int seat)
    {
        if (caster != seat) return 0;
        int fade = drill ? 288 : 32;
        if (hidden && t >= fade && t < fade + 4) return 2;
        if (t >= (drill ? 336 : 124) && t < (drill ? 408 : 192)) return 4;
        return 0;
    }
    public static void After(int t, int status, uint compared, ReplayArchive replay)
    {
        Debug.Log($"RW t={t} frame={Time.frameCount} sim={Updater.SimulationTicks} status={status} compared={compared}");
        if (status != 1 || compared != t || GameLobby.isOnlineGame) { Application.Quit(5); return; }
        if (Array.IndexOf(samples, t) >= 0) RenderWitness.Sample(t, caster, hidden);
        if (t == samples[samples.Length - 1] + 2) {
            File.WriteAllBytes(Path.Combine(dir, "script.rep"), replay.Encode());
            quitAt = Time.frameCount + 1;
        }
    }
}
