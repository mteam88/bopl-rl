// Compiled into a disposable Linux player by probe.py; never part of game sources.
using System;
using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.LowLevel;
using UnityEngine.SceneManagement;

static class SeatProbe {
    static bool started;
    static int ticks;
    static Gamepad pad;
    static readonly bool keyboard = Environment.GetEnvironmentVariable("PROBE_DEVICE") == "keyboard";
    static string result = Environment.GetEnvironmentVariable("BOPL_AGENT_RESULTS");
    public static void Start() {
        Time.captureFramerate = 60;
        if (Keyboard.current == null) InputSystem.AddDevice<Keyboard>();
        if (Mouse.current == null) InputSystem.AddDevice<Mouse>();
        Debug.Log("PROBE boot " + SceneManager.GetActiveScene().name);
    }
    public static void Frame() {
        if (!started && Time.frameCount >= 30) {
            started = true;
            Application.targetFrameRate = -1;
            Debug.Log("PROBE opening select from " + SceneManager.GetActiveScene().name);
            SceneManager.LoadScene("CharacterSelect");
        }
        if (keyboard && ticks >= 160) {
            InputSystem.QueueStateEvent(Keyboard.current, ticks < 260 ? new KeyboardState(Key.Space, Key.D) : new KeyboardState(Key.A));
        } else if (pad != null && ticks >= 160) {
            var state = new GamepadState { leftStick = ticks < 260 ? Vector2.right : Vector2.left };
            if (ticks < 260) state = state.WithButton(GamepadButton.South);
            InputSystem.QueueStateEvent(pad, state);
        }
        if (File.Exists(result)) Application.Quit();
        if (Time.frameCount > 11000) Application.Quit(4);
    }
    public static PlayerInit Human() {
        Settings.Get().NumberOfAbilities = 3;
        Settings.Get().Stocks = 0;
        if (!keyboard) pad = InputSystem.AddDevice<Gamepad>();
        return new PlayerInit { team=1, color=0, ability0=4, ability1=14, ability2=2, inputDevice=pad, usesKeyboardMouse=keyboard };
    }
    public static void Tick() {
        ++ticks;
        if (ticks != 215 && ticks != 241 && ticks != 280) return;
        var p = PlayerHandler.Get().PlayerList().Find(x => !x.IsAgent);
        var raw = p.GetRawInputProfile();
        Debug.Log($"PROBE tick={ticks} P{p.Id} bound={p.inputDevice==pad && p.UsesKeyboardAndMouse==keyboard} raw={raw.joystickAngleByte},{raw.jumpButton_IS_DOWN} edge={p.jumpButton_PressedThisFrame()}");
    }
}
