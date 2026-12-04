#!/usr/bin/env python3
"""Make disjoint FineART Parquet lists for independent batch runs."""

import argparse
from collections import Counter
from pathlib import Path

from build_fineart_event_manifest import episode_catalog, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    frames_by_file = Counter()
    for episode in episode_catalog(root).values():
        path = Path(episode["source"]["data_path"]).relative_to(root).as_posix()
        frames_by_file[path] += episode["expected_frames"]
    if not 1 <= args.groups <= len(frames_by_file):
        parser.error(f"Choose between 1 and {len(frames_by_file)} groups")

    files_per_group, extra_files = divmod(len(frames_by_file), args.groups)
    capacity = [files_per_group + (group < extra_files) for group in range(args.groups)]
    files = [[] for _ in range(args.groups)]
    frames = [0] * args.groups
    for path, weight in sorted(
        frames_by_file.items(), key=lambda item: (-item[1], item[0])
    ):
        available = (
            group for group, limit in enumerate(capacity) if len(files[group]) < limit
        )
        group = min(available, key=frames.__getitem__)
        files[group].append(path)
        frames[group] += weight

    args.out.mkdir(parents=True)
    index = []
    for group, paths in enumerate(files):
        filename = f"group-{group}.txt"
        (args.out / filename).write_text(
            "\n".join(sorted(paths)) + "\n", encoding="utf-8"
        )
        index.append(
            {
                "group": group,
                "list": filename,
                "files": len(paths),
                "frames": frames[group],
            }
        )
        print(f"Group {group}: {len(paths)} Parquet files, {frames[group]:,} frames")
    write_json(args.out / "groups.json", {"groups": index})
    print(f"File lists: {args.out.resolve()}")


if __name__ == "__main__":
    main()
