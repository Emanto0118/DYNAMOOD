# all_subjects.py

from pathlib import Path
import pickle
import matplotlib.pyplot as plt

from one_subject import find_best_hyperparameters
# Replace with the real module name


def get_subject_ids(folder):
    folder = Path(folder)
    return sorted(p.stem for p in folder.glob("*.csv"))


def interleave_jobs(respond_ids, resist_ids):
    """
    Build execution order:
    respond_1, resist_1, respond_2, resist_2, ...
    If one list is longer, append the remaining subjects at the end.
    """
    jobs = []
    n = max(len(respond_ids), len(resist_ids))

    for i in range(n):
        if i < len(respond_ids):
            jobs.append(("merged_respond", "respond", respond_ids[i], "green"))
        if i < len(resist_ids):
            jobs.append(("merged_resist", "resist", resist_ids[i], "red"))

    return jobs


def update_plot(results, fig, ax, save_path=None):
    """
    Redraw the current LLE plot with all accumulated results.
    """
    ax.clear()

    x_vals = list(range(len(results)))
    y_vals = [r["lle"] for r in results]
    colors = [r["color"] for r in results]
    labels = [f'{r["group"]}:{r["subject_id"]}' for r in results]

    ax.scatter(x_vals, y_vals, c=colors, s=50)
    if len(results) > 1:
        ax.plot(x_vals, y_vals, alpha=0.3, linewidth=1, color="gray")

    ax.set_xticks(x_vals)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel("Largest Lyapunov Exponent")
    ax.set_xlabel("Subjects in execution order")
    ax.set_title("Largest Lyapunov Exponents Across Subjects")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")


def main():
    respond_ids = get_subject_ids("merged_respond")
    resist_ids = get_subject_ids("merged_resist")

    jobs = interleave_jobs(respond_ids, resist_ids)

    print(f"Found {len(respond_ids)} respond subjects")
    print(f"Found {len(resist_ids)} resist subjects")
    print(f"Total scheduled jobs: {len(jobs)}\n")

    results = []

    plt.ion()
    fig, ax = plt.subplots(figsize=(16, 6))

    for idx, (folder, group, subject_id, color) in enumerate(jobs):
        try:
            print(f"Running {group} subject {subject_id} from {folder}...")

            best_result, all_results, lle = find_best_hyperparameters(
                folder_ID=folder,
                subject_ID=subject_id,
            )

            results.append({
                "subject_id": subject_id,
                "folder": folder,
                "group": group,
                "color": color,
                "best_result": best_result,
                "all_results": all_results,
                "lle": lle,
            })

            print(f"Done: {group} {subject_id}, LLE={lle:.6f}\n")

            # Update/show plot every 2 computed subjects
            if len(results) % 2 == 0:
                update_plot(results, fig, ax, save_path="all_subjects_lle.png")

        except Exception as e:
            print(f"Failed for {group} {subject_id}: {e}\n")

    # Final update in case total number of subjects is odd
    if len(results) > 0:
        update_plot(results, fig, ax, save_path="all_subjects_lle.png")

    plt.ioff()
    plt.show()

    with open("all_subjects_results.pkl", "wb") as f:
        pickle.dump(results, f)

    print("Saved final plot to all_subjects_lle.png")
    print("Saved results to all_subjects_results.pkl")


if __name__ == "__main__":
    main()