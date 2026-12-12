// Private diagnostic only: compile into the disposable Linux player, never the agent.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
using UnityEngine;
using UnityEngine.UI;
using U = UnityEngine.Object;

internal static class RenderWitness
{
    [Serializable] sealed class Record
    {
        public int tick, caster, frame, simTick, requestedFrame, requestedSimTick, width, height, mainCamera;
        public bool hidden, graphics, online;
        public string phase, png = "", sha256 = "", error = "";
        public List<Seat> players = new List<Seat>();
        public List<View> cameras = new List<View>();
        public List<Visual> renderers = new List<Visual>(), hud = new List<Visual>();
        public List<Box> drillBoxes = new List<Box>();
    }
    [Serializable] sealed class Seat
    {
        public int seat, id, team;
        public bool local, alive, invisible;
        public float timeSpentInvisible, timeSinceEnteredAbility;
        public Vector3 position, screen;
        public List<string> activeAbilities = new List<string>();
    }
    [Serializable] sealed class Box
    {
        public int seat, slot, layer, index;
        public bool active;
        public Vector3 position, screen;
    }
    [Serializable] sealed class View
    {
        public int id, mask, targetDisplay;
        public string path, target;
        public bool enabled, active, ortho;
        public float size, aspect, depth, fov, near, far;
        public Rect pixelRect, viewport;
        public Vector3 position, rotation;
    }
    [Serializable] sealed class Visual
    {
        public int seat = -1, slot = -1, id, layer, sortingOrder, particleCount = -1;
        public string role, path, kind, sprite, primary, sortingLayer, shader, material;
        public bool enabled, activeSelf, active, forceOff, isVisible, inMask, propertyBlock, culled;
        public Vector3 position, screen, center, extents;
        public float alpha = -1, materialAlpha = -1, percentDone = -1, circleAlpha = -1, canvasAlpha = -1;
    }

    static string PathTo(Transform t)
    {
        string s = t.name;
        while ((t = t.parent) != null) s = t.name + "/" + s;
        return s;
    }
    static Vector3 Project(Camera c, Vector3 p) => c ? c.WorldToScreenPoint(p) : Vector3.zero;
    static T Field<T>(Component c, string name) where T : class =>
        (T)c.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic).GetValue(c);

    static Visual Describe(Component r, Camera camera, string role, int seat, int slot)
    {
        GameObject go = r.gameObject;
        Vector3 p = r.transform.position;
        return new Visual { id = r.GetInstanceID(), kind = r.GetType().Name, path = PathTo(r.transform),
            role = role, seat = seat, slot = slot, position = p, screen = Project(camera, p),
            activeSelf = go.activeSelf, active = go.activeInHierarchy, layer = go.layer,
            inMask = camera && (camera.cullingMask & (1 << go.layer)) != 0 };
    }

    static void Inspect(Record row, Camera main)
    {
        row.mainCamera = main ? main.GetInstanceID() : 0;
        foreach (var c in U.FindObjectsOfType<Camera>(true))
            row.cameras.Add(new View { id = c.GetInstanceID(), path = PathTo(c.transform),
                enabled = c.enabled, active = c.gameObject.activeInHierarchy, position = c.transform.position,
                rotation = c.transform.eulerAngles, mask = c.cullingMask, ortho = c.orthographic,
                size = c.orthographicSize, aspect = c.aspect, depth = c.depth, fov = c.fieldOfView,
                near = c.nearClipPlane, far = c.farClipPlane, viewport = c.rect, pixelRect = c.pixelRect,
                target = c.targetTexture ? c.targetTexture.name : "", targetDisplay = c.targetDisplay });

        var seen = new HashSet<int>();
        void Add(Renderer r, string role, int seat = -1, int slot = -1, bool hud = false, Sprite primary = null)
        {
            if (!r || !seen.Add(r.GetInstanceID())) return;
            var v = Describe(r, main, role, seat, slot);
            v.enabled = r.enabled;
            v.forceOff = r.forceRenderingOff;
            v.isVisible = r.isVisible;
            v.sortingLayer = r.sortingLayerName;
            v.sortingOrder = r.sortingOrder;
            v.center = r.bounds.center;
            v.extents = r.bounds.extents;
            v.propertyBlock = r.HasPropertyBlock();
            if (r is SpriteRenderer sr)
            {
                v.sprite = sr.sprite ? sr.sprite.name : "";
                v.alpha = sr.color.a;
                v.primary = primary ? primary.name : "";
            }
            if (r is ParticleSystemRenderer && r.TryGetComponent<ParticleSystem>(out var ps))
                v.particleCount = ps.particleCount;
            var m = r.sharedMaterial; // Renderer.material would instantiate a private copy.
            if (m)
            {
                v.material = m.name;
                v.shader = m.shader ? m.shader.name : "";
                if (m.HasProperty("_Color")) v.materialAlpha = m.GetColor("_Color").a;
                if (m.HasProperty("_PercentDone")) v.percentDone = m.GetFloat("_PercentDone");
                if (m.HasProperty("_CircleColor")) v.circleAlpha = m.GetColor("_CircleColor").a;
            }
            (hud ? row.hud : row.renderers).Add(v);
        }
        void Tree(Component root, string role, int seat, int slot, bool hud = false)
        {
            if (root) foreach (var r in root.GetComponentsInChildren<Renderer>(true))
                Add(r, role, seat, slot, hud);
        }

        var roster = PlayerHandler.Get().PlayerList();
        for (int i = 0; i < roster.Count; ++i)
        {
            var p = roster[i];
            var pos = new Vector3((float)p.Position.x, (float)p.Position.y, 0);
            row.players.Add(new Seat { seat = i, id = p.Id, team = p.Team, local = p.IsLocalPlayer,
                alive = p.IsAlive, invisible = p.isInvisible, position = pos, screen = Project(main, pos),
                timeSpentInvisible = (float)p.timeSpentInvisible,
                timeSinceEnteredAbility = (float)p.timeSinceEnteredAbility });
        }
        foreach (var ctl in U.FindObjectsOfType<SceneBoundArrowController>(true))
        {
            var arrows = Field<SpriteRenderer[]>(ctl, "SceneBoundsArrows");
            if (arrows != null) for (int i = 0; i < arrows.Length; ++i) Add(arrows[i], "edge", i, -1, true);
        }
        foreach (var obj in Updater.updatables)
        {
            if (!(obj is SlimeController slime) || !slime || slime.IsDestroyed) continue;
            int i = row.players.FindIndex(p => p.id == slime.playerNumber);
            if (i < 0) continue;
            Add(slime.GetPlayerSprite(), "slime", i);
            var icons = slime.AbilityReadyIndicators;
            if (icons != null) for (int k = 0; k < icons.Length; ++k)
            {
                var icon = icons[k];
                if (!icon) continue;
                var sr = icon.GetSpriteRen();
                if (sr) Add(sr, "indicator", i, k, true, icon.GetPrimarySprite());
                Tree(icon, "indicatorChild", i, k, true);
            }
            var abilities = slime.abilities;
            if (abilities != null) for (int k = 0; k < abilities.Count; ++k)
            {
                var a = abilities[k];
                if (!a) continue;
                if (a.gameObject.activeInHierarchy) row.players[i].activeAbilities.Add(k + ":" + a.name);
                var drill = a.GetComponent<Drill>();
                if (drill)
                {
                    foreach (var key in new[] { "slimeTrail_dark", "slimeTrail_medium", "slimeTrail_light" })
                        Add(Field<SpriteRenderer>(drill, key), key, i, k);
                    Tree(Field<ParticleSystem>(drill, "burrowParticle"), "burrowParticle", i, k);
                    var boxes = drill.GetComponent<HitboxCombo>()?.HitboxesList();
                    if (boxes != null) for (int j = 0; j < boxes.Count; ++j)
                    {
                        var box = boxes[j];
                        if (!box) continue;
                        var pos = new Vector3((float)box.position.x, (float)box.position.y, 0);
                        row.drillBoxes.Add(new Box { seat = i, slot = k, index = j,
                            layer = box.gameObject.layer, active = box.gameObject.activeInHierarchy,
                            position = pos, screen = Project(main, pos) });
                        Tree(box, "drillBox", i, k);
                    }
                }
                Tree(a, "ability", i, k);
            }
            Tree(slime, "slimeChild", i, -1);
        }
        foreach (var r in U.FindObjectsOfType<Renderer>()) Add(r, "scene");
        foreach (var g in U.FindObjectsOfType<Graphic>())
        {
            var v = Describe(g, main, "ui", -1, -1);
            v.enabled = g.enabled;
            v.alpha = g.color.a;
            v.canvasAlpha = g.canvasRenderer.GetAlpha();
            v.culled = g.canvasRenderer.cull;
            if (g is Image image && image.sprite) v.sprite = image.sprite.name;
            row.hud.Add(v);
        }
    }

    static void Capture(Record row, string dir, Camera main)
    {
        if (!main || !main.isActiveAndEnabled || main.targetTexture || main.targetDisplay != 0 || RenderTexture.active)
            throw new InvalidOperationException("No direct main camera / default backbuffer");
        var tex = new Texture2D(row.width, row.height, TextureFormat.RGB24, false);
        try
        {
            tex.ReadPixels(new Rect(0, 0, row.width, row.height), 0, 0, false);
            tex.Apply(false);
            byte[] bytes = tex.EncodeToPNG();
            string file = $"s{row.caster}_{(row.hidden ? "hidden" : "visible")}_{row.tick}_{row.frame}.png";
            using (var sha = SHA256.Create())
                row.sha256 = BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
            using (var stream = new FileStream(Path.Combine(dir, file), FileMode.CreateNew, FileAccess.Write))
                stream.Write(bytes, 0, bytes.Length);
            row.png = file;
        }
        finally { U.Destroy(tex); }
    }

    static void Write(Record row, string dir)
    {
        var main = Camera.main;
        try { Inspect(row, main); }
        catch (Exception ex) { row.error = "metadata: " + ex; }
        if (row.phase == "end")
        {
            if (row.frame != row.requestedFrame || row.simTick != row.requestedSimTick)
                row.error += " capture not aligned to requested tick/frame";
            try { Capture(row, dir, main); }
            catch (Exception ex) { row.error += " capture: " + ex; }
        }
        File.AppendAllText(Path.Combine(dir, "witness.jsonl"), JsonUtility.ToJson(row) + "\n");
    }
    static Record NewRow(int tick, int caster, bool hidden, string phase, int frame, int simTick) =>
        new Record { tick = tick, caster = caster, hidden = hidden, phase = phase,
            requestedFrame = frame, requestedSimTick = simTick, frame = Time.frameCount,
            simTick = Updater.SimulationTicks, width = Screen.width, height = Screen.height,
            graphics = RlHeadless.Render, online = GameLobby.isOnlineGame };

    static IEnumerator End(Record request, string dir)
    {
        yield return new WaitForEndOfFrame();
        Write(NewRow(request.tick, request.caster, request.hidden, "end", request.frame, request.simTick), dir);
    }

    public static void Sample(int episodeTick, int casterSeat, bool hidden)
    {
        string dir = Environment.GetEnvironmentVariable("BOPL_RENDER_WITNESS");
        if (string.IsNullOrEmpty(dir)) return;
        if (!Path.IsPathRooted(dir) || casterSeat < 0 || casterSeat > 1)
            throw new ArgumentException("Absolute private witness directory and caster seat 0 or 1 required");
        Directory.CreateDirectory(dir);
        var tick = NewRow(episodeTick, casterSeat, hidden, "tick", Time.frameCount, Updater.SimulationTicks);
        if (tick.graphics)
        {
            var host = U.FindObjectOfType<PerfHud>();
            if (host) host.StartCoroutine(End(tick, dir));
            else tick.error = "No PerfHud host for end-of-frame callback";
        }
        Write(tick, dir);
    }
}
