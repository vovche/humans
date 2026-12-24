import bpy, numpy as np


def cloth(body_v, body_f, items, frames=36):
    "items: {name:(verts,faces,pinmask,stiff)} -> simulated verts"
    out = {}
    for n, (v, f, pin, st) in items.items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        S = bpy.context.scene
        S.frame_start = 1
        S.frame_end = frames

        def mk(name, v, f):
            me = bpy.data.meshes.new(name)
            me.from_pydata(v.tolist(), [], f.tolist())
            me.update()
            o = bpy.data.objects.new(name, me)
            S.collection.objects.link(o)
            return o

        b = mk("body", body_v * 2, body_f)
        b.modifiers.new("c", "COLLISION")
        b.collision.thickness_outer = 0.004
        b.collision.cloth_friction = 12
        o = mk("g", v * 2, f)
        g = o.vertex_groups.new(name="pin")
        for i in np.where(pin > 0)[0]:
            g.add([int(i)], float(pin[i]), "REPLACE")
        c = o.modifiers.new("cl", "CLOTH")
        s = c.settings
        s.quality = 6
        s.mass = 0.25
        s.tension_stiffness = s.compression_stiffness = st
        s.shear_stiffness = st * 0.6
        s.bending_stiffness = 0.4 if st < 30 else 2.5
        s.tension_damping = s.compression_damping = 8
        s.air_damping = 2
        s.vertex_group_mass = "pin"
        s.pin_stiffness = 1
        s.shrink_min = -0.03
        c.collision_settings.distance_min = 0.004
        c.collision_settings.collision_quality = 3
        c.collision_settings.use_self_collision = False
        c.point_cache.frame_end = frames
        for fr in range(1, frames + 1):
            S.frame_set(fr)
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        q = np.empty(len(v) * 3, "f4")
        e.data.vertices.foreach_get("co", q)
        out[n] = q.reshape(-1, 3) / 2
    return out
