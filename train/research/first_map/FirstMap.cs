// Only compiled into the disposable seat probe. No changes to GameSession or RNG.
using System;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
using UnityEngine.SceneManagement;

static class FirstMap
{
    static bool applied;

    public static bool TryLoad(List<Player> players)
    {
        applied = false;
        if (GameLobby.isOnlineGame || GameLobby.isPlayingAReplay) return false;
        string enable = Environment.GetEnvironmentVariable("PROBE_FIRST_MAP");
        if (enable == null) return false;
        string level = Environment.GetEnvironmentVariable("BOPL_LEVEL_SET");
        if (enable != "1" || Environment.GetEnvironmentVariable("BOPL_FORCE_LEVEL") != null
            || players.Count != 2 || players[0].IsAgent == players[1].IsAgent || players[0].Team == players[1].Team
            || SceneManager.sceneCountInBuildSettings != 6 + 124
            || !byte.TryParse(level, NumberStyles.None, CultureInfo.InvariantCulture, out byte selected)
            || selected >= 124 || selected.ToString(CultureInfo.InvariantCulture) != level)
            throw new InvalidOperationException("Invalid offline first-map probe");

        GameSession.SetCurrentLevel(selected);
        if (GameSession.CurrentLevel() != selected) throw new InvalidOperationException("First-map level drift");
        applied = true;
        SceneManager.LoadScene(6 + selected, LoadSceneMode.Single);
        return true;
    }

    // Scene loading is deferred. Observe the active scene at tick 1, not on the load call.
    public static void Observe()
    {
        var scene = SceneManager.GetActiveScene();
        string opt = Environment.GetEnvironmentVariable("PROBE_FIRST_MAP") ?? "unset";
        string bag = Environment.GetEnvironmentVariable("BOPL_LEVEL_SET") ?? "unset";
        bool forced = Environment.GetEnvironmentVariable("BOPL_FORCE_LEVEL") != null;
        Debug.Log($"FIRST_MAP tick={Updater.SimulationTicks} applied={applied} level={GameSession.CurrentLevel()} build={scene.buildIndex} scene={scene.name} path={scene.path} opt={opt} bag={bag} forced={forced}");
    }
}
