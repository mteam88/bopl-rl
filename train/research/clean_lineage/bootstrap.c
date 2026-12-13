/* Offline ABI probe, no trainer, observation encoder or policy. */
#include "bopl_rl.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "probe failed: %s\n", #expr); exit(1); } } while (0)
#define WRITE(ptr, count) do { if ((count) != 0) { CHECK((ptr) != NULL); \
    CHECK(fwrite(ptr, sizeof(*(ptr)), count, stdout) == (count)); } } while (0)

static void record(BoplRl *world, unsigned step) {
    const BoplRlState *s = bopl_rl_state(world);
    CHECK(s && s->header.player_count == 2 && s->header.episode_ticks == step*4);
    CHECK(s->header.version == 3 && s->header.warmup_ticks == 240);
    CHECK(!(s->header.flags & (BOPL_RL_FAILED | BOPL_RL_TERMINAL | BOPL_RL_TRUNCATED)));
    WRITE(&s->header, 1);
    WRITE(s->players, 6);
    WRITE(s->entities, s->header.entity_count);
    WRITE(s->slimes, s->header.slime_count);
    WRITE(s->telemetry, 6);
    uint32_t n = 0;
    const BoplRlEvent *events = bopl_rl_events(world, &n);
    WRITE(&n, 1);
    WRITE(events, n);
}

int main(void) {
    const char *lib = getenv("BOPL_RL_GAME"), *bootstrap = getenv("BOPL_RL_BOOTSTRAP");
    const char *log = getenv("PROBE_LOG");
    CHECK(lib && bopl_rl_in_process(lib) && bootstrap && log);
    const char *path = getenv("PROBE_CONTROL");
    CHECK(path);
    FILE *control = fopen(path, "rb");
    CHECK(control && fgetc(control) == '!' && fclose(control) == 0);
    /* Separate detector calibration, never in a measurement process. */
    if (getenv("PROBE_CALIBRATE")) {
        FILE *file = fopen(bootstrap, "rb");
        if (file) { CHECK(fgetc(file) == '?' && fclose(file) == 0); }
        else { CHECK(errno == ENOENT); }
    }
    char error[512] = {0};
    CHECK(!bopl_rl_open(lib, "relative.rep", log, 30000, error, sizeof(error)));
    CHECK(strstr(error, "Absolute executable/replay/log paths"));
    BoplRl *world = bopl_rl_open(lib, bootstrap, log, 30000, error, sizeof(error));
    CHECK(world && bopl_rl_event_support(world) && bopl_rl_map_count(world) == 124);
    const BoplRlAction neutral[2] = {0};
    for (unsigned map = 0; map < 124; map++) {
        BoplRlConfig cfg;
        bopl_rl_default_config(&cfg, 2);
        cfg.map = map;
        cfg.max_episode_ticks = 10800;
        CHECK(cfg.seed == 37 && cfg.warmup_ticks == 240);
        CHECK(bopl_rl_reset_begin(world, &cfg) == 0 && bopl_rl_reset_finish(world) == 0);
        record(world, 0);
        for (unsigned step = 1; step <= 8; step++) {
            CHECK(bopl_rl_step(world, neutral, 2, 4) == 0);
            record(world, step);
        }
    }
    bopl_rl_close(world);
    CHECK(fflush(stdout) == 0);
    return 0;
}
