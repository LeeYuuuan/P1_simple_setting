
# viz.py
import numpy as np
import matplotlib.pyplot as plt

def viz_users_with_lambda(
        scene,
        ax = None,
        show_heatmap: bool = True,
        show_labels: bool = False,
        show_pkts: bool = True, # True: pkts num, False: lambda
        label_fmt: str = "{lam:.2f}",
        cmap: str = "viridis",
        user_size: int = 20
):

    """Plot users (x,y) and annotate their lambda."""
    user_pts = scene.users_array()          # (N,2)
    N = user_pts.shape[0]
    if show_pkts:
        lams = scene.buffer_array()
    else:
        lams = scene.lam_array()

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure


    if N > 0:
        if show_heatmap:
            sc = ax.scatter(user_pts[:, 0], user_pts[:, 1], s=user_size, c=lams, cmap=cmap, alpha=0.9)
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label("lambda (packets/s)")
        else:
            ax.scatter(user_pts[:, 0], user_pts[:, 1], s=user_size, c="tab:blue", alpha=0.7)

        if show_labels:

            dx, dy = 2.0, 2.0
            for (x, y), lam in zip(user_pts, lams):
                ax.text(x + dx, y + dy, label_fmt.format(lam=float(lam)),
                        fontsize=8, color="black", ha="left", va="bottom")


    uav_pts = scene.uavs_array()
    if uav_pts.size > 0:
        ax.scatter(uav_pts[:, 0], uav_pts[:, 1], s=120, c="red", marker="*", edgecolors="k", label="UAVs")

        for (ux, uy) in uav_pts:
            circ = plt.Circle((ux, uy), scene.uavs[0].cov_radius, color="red", alpha=0.12, linestyle="--")
            ax.add_patch(circ)


    W, H = scene.gridcfg.world_size
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Users with lambda")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc="upper right", fontsize=8) if uav_pts.size > 0 else None
    fig.tight_layout()
    return ax

def render_env_scene(env, show_users: bool = True, show_heatmap: bool = True):

    import matplotlib.pyplot as plt
    import numpy as np

    scene = env.scene
    fig, ax = plt.subplots(figsize=(6, 6))

    # ---- user ----
    if show_users and scene.users:
        user_pts = scene.users_array()
        if show_heatmap:
            vals = scene.buffer_array().astype(float)
            sc = ax.scatter(user_pts[:, 0], user_pts[:, 1],
                            c=vals, cmap="viridis", s=25, alpha=0.9)
            fig.colorbar(sc, ax=ax).set_label("Queue length (pkts)")
        else:
            ax.scatter(user_pts[:, 0], user_pts[:, 1],
                       c="tab:blue", s=25, alpha=0.7)

    # ---- UAV traj ----
    colors = ["tab:red", "tab:orange", "tab:green", "tab:blue", "tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"]
    for j, path in enumerate(env.paths):
        if not path:
            continue
        arr = np.stack(path, axis=0)
        c = colors[j % len(colors)]
        ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=2, label=f"UAV{j+1} path")
        ax.scatter(arr[0, 0], arr[0, 1], facecolors="none",
                   edgecolors=c, s=100, lw=2)
        ax.scatter(arr[-1, 0], arr[-1, 1], color=c,
                   marker="*", s=140, edgecolors="k")
        circ = plt.Circle((arr[-1, 0], arr[-1, 1]),
                          float(scene.uavs[j].cov_radius),
                          color=c, alpha=0.15, linestyle="--")
        ax.add_patch(circ)

    W, H = scene.gridcfg.world_size
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"UAV trajectories and coverage (t={scene.now:.1f}s)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    
    return ax
