// CPU-only. The test inserts the real selection and witness fragments here.
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine.SceneManagement;
using Env = System.Environment;

namespace UnityEngine {
    static class Random {
        public static int calls;
        public static int Range(int a, int b) { calls++; return a; }
    }
    static class Debug { public static void Log(string s) => System.Console.WriteLine(s); }
}
namespace UnityEngine.SceneManagement {
    enum LoadSceneMode { Single }
    static class SceneManager {
        public static string[] names = File.ReadAllLines("scenes");
        public static int sceneCountInBuildSettings = names.Length;
        public static int index;
        public static void LoadScene(string s) { index = System.Array.IndexOf(names, s); }
        public static void LoadScene(int i, LoadSceneMode mode) { index = i; }
        public static (int buildIndex, string name, string path) GetActiveScene() => (index, names[index], paths[index]);
        public static string[] paths = File.ReadAllLines("paths");
    }
}
static class Updater { public static int SimulationTicks = 1; }
static class GameSessionHandler { public static bool GameIsPaused; }
class Player { public int Team; public bool IsAgent; }
static class Test {
    static List<Player> list = new List<Player> { new Player { Team=1 }, new Player { Team=5, IsAgent=true } };
    static int ticks;
    static void Start() {
        // INSERT SELECT
    }
    // INSERT TICK
    static void Check(bool ok) { if (!ok) throw new System.Exception("check failed"); }
    static void Prepare(string enable, string level, string force=null) {
        Env.SetEnvironmentVariable("PROBE_FIRST_MAP", enable);
        Env.SetEnvironmentVariable("BOPL_LEVEL_SET", level);
        Env.SetEnvironmentVariable("BOPL_FORCE_LEVEL", force);
        SceneManager.index = -1;
        UnityEngine.Random.calls = 0;
        ticks = 0;
    }
    static void Reject(string level, string enable="1", string force=null) {
        Prepare(enable, level, force);
        try { Start(); } catch (System.InvalidOperationException) {
            Check(SceneManager.index == -1 && UnityEngine.Random.calls == 0); return;
        }
        throw new System.Exception("allowed invalid probe");
    }
    static void Expect(int level) {
        Start();
        Check(SceneManager.index == 6 + level && GameSession.CurrentLevel() == level);
        Check(GameSession.IsInAbilitySelect() == (level != 0));
        Check(UnityEngine.Random.calls == 0);
        Tick(); Tick();
    }
    static void Main() {
        for (int i=0; i<124; i++) {
            if (i == 62) list.Reverse();
            Prepare("1", i.ToString()); Expect(i);
            for (int k=0; k<3; k++) Check(GameSession.RandomBagLevel() == i);
        }
        Prepare(null, "3"); Expect(0); Check(GameSession.RandomBagLevel() == 3);
        Prepare(null, "3,4"); Expect(0); Check(GameSession.RandomBagLevel() == 3);
        Prepare(null, null); Expect(0); Check(GameSession.RandomBagLevel() == 1);
        GameLobby.isOnlineGame = true; Prepare("1", "3"); Expect(0); GameLobby.isOnlineGame = false;
        GameLobby.isPlayingAReplay = true; Prepare("1", "3"); Expect(0); GameLobby.isPlayingAReplay = false;
        foreach (string level in new string[]{ null, "3,4", "3,3", "3,foo", "-1", "+3", "03", "3 ", "124", "256" }) Reject(level);
        Reject("3", "0"); Reject("3", "1", "3"); Reject("3", "1", "bad");
        list[1].Team = list[0].Team; Reject("3"); list[1].Team = 1;
        list[1].IsAgent = true; Reject("3"); list[1].IsAgent = false;
        list.Add(new Player()); Reject("3"); list.RemoveAt(2);
        SceneManager.sceneCountInBuildSettings--; Reject("3");
    }
}
