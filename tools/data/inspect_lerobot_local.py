#!/usr/bin/env python3
"""Read-only, bounded LeRobot v3 probe while a snapshot may still be downloading."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def first_rows(path, count=1, columns=None):
    file = pq.ParquetFile(path)
    rows = []
    for batch in file.iter_batches(batch_size=count, columns=columns):
        rows.extend(batch.to_pylist())
        if len(rows) >= count:
            break
    return rows[:count]


def inspect(root, samples, decode):
    info = json.loads((root / 'meta/info.json').read_text())
    cameras = [k for k, v in info['features'].items() if v['dtype'] == 'video']
    report = {'root': str(root), 'checked_at': datetime.now(timezone.utc).isoformat(),
              'scope': 'bounded local sample; not a completeness or checksum audit',
              'codebase_version': info.get('codebase_version'), 'fps': info['fps'],
              'declared_episodes': info['total_episodes'], 'cameras': cameras,
              'state_feature': info['features'].get('observation.state'),
              'episodes': []}
    metadata_files = sorted((root / 'meta/episodes').glob('*/*.parquet'))
    if not metadata_files:
        report['error'] = 'No completed episode metadata parquet found'
        return report
    report['metadata_schema'] = pq.ParquetFile(metadata_files[0]).schema_arrow.names
    selected = []
    for path in metadata_files:
        cols = [c for c in pq.ParquetFile(path).schema_arrow.names if not c.startswith('stats/')]
        selected.extend(first_rows(path, samples - len(selected), cols))
        if len(selected) >= samples:
            break
    for episode in selected:
        data_path = root / info['data_path'].format(
            chunk_index=episode['data/chunk_index'], file_index=episode['data/file_index'])
        entry = {'episode_index': episode['episode_index'], 'tasks': episode.get('tasks'),
                 'length': episode['length'], 'data_path': str(data_path), 'videos': {}}
        try:
            file = pq.ParquetFile(data_path)
            entry['data_schema'] = str(file.schema_arrow)
            # Predicate filtering avoids loading all language/action rows in a large shard.
            table = pq.read_table(data_path, columns=['episode_index', 'timestamp', 'frame_index',
                'observation.state', 'action', 'language_persistent'],
                filters=[('episode_index', '=', episode['episode_index'])])
            entry['observed_rows'] = table.num_rows
            entry['row_count_matches'] = table.num_rows == episode['length']
            if table.num_rows:
                entry['first_frame'] = table.slice(0, 1).to_pylist()[0]
                entry['last_timestamp'] = table['timestamp'][-1].as_py()
                if table.num_rows > 1:
                    states = np.asarray(table['observation.state'].to_pylist())
                    actions = np.asarray(table['action'].to_pylist())
                    entry['action_alignment'] = {
                        'mean_abs_action_minus_state_t': float(np.abs(actions - states).mean()),
                        'mean_abs_action_minus_state_tplus1': float(np.abs(actions[:-1] - states[1:]).mean()),
                        'scope': 'this episode only; exclude last action for the shifted comparison',
                    }
        except Exception as exc:
            entry['data_error'] = f'{type(exc).__name__}: {exc}'
        for camera in cameras:
            prefix = f'videos/{camera}'
            video_path = root / info['video_path'].format(video_key=camera,
                chunk_index=episode[f'{prefix}/chunk_index'],
                file_index=episode[f'{prefix}/file_index'])
            video = {'path': str(video_path), 'exists': video_path.is_file(),
                     'from_timestamp': episode[f'{prefix}/from_timestamp'],
                     'to_timestamp': episode[f'{prefix}/to_timestamp']}
            if video['exists']:
                video['bytes_at_check'] = video_path.stat().st_size
            if decode and video['exists']:
                try:
                    import av
                    with av.open(str(video_path)) as container:
                        stream = container.streams.video[0]
                        start = video['from_timestamp']
                        container.seek(int(start / stream.time_base), stream=stream)
                        for frame in container.decode(stream):
                            if frame.time is not None and frame.time + 1 / info['fps'] >= start:
                                video['decoded_start_frame'] = {
                                    'timestamp': frame.time, 'width': frame.width, 'height': frame.height}
                                break
                        else:
                            raise ValueError('No frame decoded near the episode start')
                except Exception as exc:
                    video['decode_error'] = f'{type(exc).__name__}: {exc}'
            entry['videos'][camera] = video
        report['episodes'].append(entry)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--sample-episodes', type=int, default=3)
    parser.add_argument('--decode', action='store_true', help='Decode one start frame per camera')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.sample_episodes < 1:
        parser.error('--sample-episodes must be positive')
    report = inspect(args.root.resolve(), args.sample_episodes, args.decode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f'Wrote {args.output}; inspected {len(report["episodes"])} episode(s).')


if __name__ == '__main__':
    main()
