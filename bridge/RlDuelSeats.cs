using System;
using System.Collections.Generic;

// Opt-in, local 1v1 only. A native handle is bound to its PlayerList index
// for the entire match; a return leg starts at character select, NOT next round.
internal sealed class RlDuelSeats
{
    private readonly Random draw;
    private int first;
    public int Matches { get; private set; }

    public RlDuelSeats(uint seed)
    {
        // Never consume the kit or shim streams to assign a seat.
        draw = new Random(unchecked((int)(seed ^ 0xAC91B47Du)));
        first = draw.Next(1, 3);
    }

    // One-based seat for the bot; 0 means leave the ordinary picker alone.
    // Planning never consumes a match, even if the shim then fails to open.
    public int Plan(string request, List<Player> humans, int bots, int team)
    {
        if (humans.Count != 1 || bots != 1 || humans[0].IsAgent || humans[0].Id != 1 || humans[0].Team == team) return 0;
        if (request == "1") return 1;
        if (request == "2") return 2;
        if (request == "random") return Matches % 2 == 0 ? first : 3 - first;
        return 0;
    }

    public void Insert(List<Player> players, Player bot, int seat)
    {
        var human = players[0];
        // GameSessionHandler.DifferentTeams sorts IDs. Swapping only player
        // numbers would leave both on the same team spawns as before.
        if ((bot.Team < human.Team) != (seat == 1)) {
            int t = human.Team; human.Team = bot.Team; bot.Team = t;
        }
        human.Id = 3 - seat;
        bot.Id = seat;
        players.Insert(seat - 1, bot);
        Matches++;
        if (Matches % 2 == 0) first = draw.Next(1, 3);
    }
}
