#!/usr/bin/env python3
"""Select a local FineART review pool; never download or label data automatically."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq


TASK_IDS = [51, 9, 13, 92, 96, 146, 22, 15, 12, 1]
SEED = 1130


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def active_subtask(timeline, timestamp):
    eligible = [x for x in timeline if x.get('style') == 'subtask'
                and x.get('content') and float(x['timestamp']) <= timestamp]
    return max(eligible, key=lambda x: x['timestamp']) if eligible else None


def pick_indices(timestamps, count, horizon_frames, fps):
    """Fixed fractions independent of future task boundaries; keep a full target chunk."""
    ts = np.asarray(timestamps)
    if len(ts) <= horizon_frames + count or np.any(np.diff(ts) <= 0):
        raise ValueError('Insufficient rows or non-increasing timestamps')
    last = len(ts) - horizon_frames - 1
    targets = np.linspace(ts[0] + (ts[last] - ts[0]) * .1,
                          ts[0] + (ts[last] - ts[0]) * .9, count)
    indices = [int(np.abs(ts[:last + 1] - t).argmin()) for t in targets]
    if len(set(indices)) != count:
        raise ValueError('Duplicate decision frames')
    if np.max(np.diff(ts)) > 1.5 / fps:
        raise ValueError('Timestamp gap exceeds 1.5 nominal frames')
    return indices


def nearest_frame(container, timestamp, tolerance):
    stream = container.streams.video[0]
    container.seek(max(0, int(timestamp / stream.time_base)), stream=stream, backward=True)
    best, error = None, float('inf')
    for frame in container.decode(stream):
        if frame.time is None:
            continue
        distance = abs(frame.time - timestamp)
        if distance < error:
            best, error = frame, distance
        if frame.time >= timestamp:
            break
    if best is None or error > tolerance:
        raise ValueError(f'No frame near {timestamp:.6f}; nearest error={error}')
    return best, error


def file_record(root, path, revision):
    marker = root / '.cache/huggingface/download' / (str(path.relative_to(root)) + '.metadata')
    if not path.is_file() or not marker.is_file():
        raise ValueError('Missing completed local file or Hugging Face completion marker')
    lines = marker.read_text().splitlines()
    if len(lines) < 2 or lines[0] != revision:
        raise ValueError('Missing or inconsistent source revision')
    stat = path.stat()
    return {'path': str(path), 'relative_path': str(path.relative_to(root)),
            'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'revision': lines[0],
            'source_etag': lines[1], 'content_hash_verified': False}


def prepare_episode(root, info, ep, revision, out, count):
    import av

    fps = info['fps']
    cameras = [k for k, v in info['features'].items() if v['dtype'] == 'video']
    data = root / info['data_path'].format(chunk_index=ep['data/chunk_index'],
                                         file_index=ep['data/file_index'])
    paths = {'data': data}
    for cam in cameras:
        prefix = 'videos/' + cam
        paths[cam] = root / info['video_path'].format(video_key=cam,
            chunk_index=ep[prefix + '/chunk_index'], file_index=ep[prefix + '/file_index'])
    files = {k: file_record(root, p, revision) for k, p in paths.items()}
    table = pq.read_table(data, filters=[('episode_index', '=', ep['episode_index'])])
    if table.num_rows != ep['length']:
        raise ValueError('Episode row count mismatch')
    ts = np.asarray(table['timestamp'].to_pylist())
    frames = np.asarray(table['frame_index'].to_pylist())
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError('Frame indices are not complete and consecutive')
    states = np.asarray(table['observation.state'].to_pylist())
    actions = np.asarray(table['action'].to_pylist())
    if states.shape != (len(ts), 14) or actions.shape != states.shape:
        raise ValueError('Unexpected state/action shape')
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError('Non-finite state/action')
    indices = pick_indices(ts, count, fps, fps)
    camera_checks = {}
    for cam in cameras:
        prefix = 'videos/' + cam
        with av.open(str(paths[cam])) as container:
            tail = float(ep[prefix + '/to_timestamp']) - 1 / fps
            frame, error = nearest_frame(container, tail, 1.1 / fps)
            camera_checks[cam] = {'episode_tail_decode_pts': frame.time,
                                 'tail_error_seconds': error}
    samples = []
    for idx in indices:
        sample_id = f'ep{ep["episode_index"]:05d}_f{int(frames[idx]):06d}'
        sample_dir = out / 'samples' / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        row = table.slice(idx, 1).to_pylist()[0]
        subtask = active_subtask(row['language_persistent'], float(ts[idx]))
        future_idx = idx + fps
        sample = {'sample_id': sample_id, 'episode_index': ep['episode_index'],
            'task': ep['tasks'][0], 'task_index': int(row['task_index']),
            'split': 'pilot_review_only', 'frame_index': int(frames[idx]),
            'timestamp': float(ts[idx]), 'observation_state': row['observation.state'],
            'active_subtask': subtask, 'language_events_current': row['language_events'],
            'current_images': [], 'future_evidence': {'frame_index': int(frames[future_idx]),
                'timestamp': float(ts[future_idx]), 'images': []},
            'source': {'revision': revision, 'data_path': str(data)},
            'action_target': {'kind': 'source_action_chunk', 'semantics': 'dataset_action_as_recorded',
                'controller_executable_verified': False, 'fps': fps,
                'source_frame_indices': frames[idx:future_idx].tolist(),
                'source_timestamps': ts[idx:future_idx].tolist(),
                'values': actions[idx:future_idx].tolist()},
            'annotation_status': 'not_model_annotated', 'human_review': 'pending'}
        for cam in cameras:
            prefix = 'videos/' + cam
            origin = float(ep[prefix + '/from_timestamp'])
            for label, frame_idx in [('current', idx), ('future', future_idx)]:
                # Use episode timestamp + file offset, not the episode's index as a video offset.
                target = origin + float(ts[frame_idx])
                with av.open(str(paths[cam])) as container:
                    frame, error = nearest_frame(container, target, .51 / fps)
                    destination = sample_dir / f'{label}_{cam.rsplit(".", 1)[-1]}.jpg'
                    frame.to_image().save(destination, quality=92)
                item = {'camera': cam, 'path': str(destination), 'video_path': str(paths[cam]),
                        'video_origin_seconds': origin, 'requested_pts': target,
                        'decoded_pts': frame.time, 'error_seconds': error,
                        'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
                if label == 'current': sample['current_images'].append(item)
                else: sample['future_evidence']['images'].append(item)
        dump(sample_dir / 'sample.json', sample)
        samples.append(sample)
    for key, path in paths.items():
        current = path.stat()
        if (current.st_size, current.st_mtime_ns) != (files[key]['bytes'], files[key]['mtime_ns']):
            raise ValueError('Source file changed during extraction')
    report = {'episode_index': ep['episode_index'], 'task': ep['tasks'][0], 'frames': len(ts),
        'last_timestamp': float(ts[-1]), 'source_files': files,
        'video_checks': camera_checks, 'sample_ids': [s['sample_id'] for s in samples],
        'mean_abs_action_minus_state': float(np.abs(actions - states).mean()),
        'mean_abs_action_minus_next_state': float(np.abs(actions[:-1] - states[1:]).mean()),
        'max_timestamp_minus_nominal_seconds': float(np.max(np.abs(ts - frames / fps)))}
    return samples, report


def build(root, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / 'meta/info.json').read_text())
    revision = (root / '.cache/huggingface/download/meta/info.json.metadata').read_text().splitlines()[0]
    tasks = {r['task_index']: r['task'] for r in pq.read_table(root / 'meta/tasks.parquet').to_pylist()}
    episodes = []
    for path in sorted((root / 'meta/episodes').glob('*/*.parquet')):
        cols = [c for c in pq.ParquetFile(path).schema_arrow.names if not c.startswith('stats/')]
        episodes.extend(pq.read_table(path, columns=cols).to_pylist())
    samples, reports, skipped = [], [], []
    for tid in TASK_IDS:
        candidates = [ep for ep in episodes if tasks[tid] in ep['tasks']]
        random.Random(SEED + tid).shuffle(candidates)
        accepted = 0
        for ep in candidates:
            try:
                batch, report = prepare_episode(root, info, ep, revision, out, 5)
            except Exception as exc:
                skipped.append({'episode_index': ep['episode_index'], 'error': f'{type(exc).__name__}: {exc}'})
                continue
            samples.extend(batch); reports.append(report); accepted += 1
            print(f'Accepted episode {ep["episode_index"]}: {tasks[tid]}, total {len(samples)} samples', flush=True)
            if accepted == 2:
                break
        if accepted != 2:
            raise RuntimeError(f'Not enough complete episodes for {tasks[tid]}')
    assert len(samples) == 100 and len({s['sample_id'] for s in samples}) == 100
    with (out / 'manifest.jsonl').open('w') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + '\n')
    dump(out / 'selection.json', {'created_at': datetime.now(timezone.utc).isoformat(),
        'root': str(root), 'revision': revision, 'seed': SEED,
        'scope': '100 candidate windows, 20 episodes, 10 task names; review only, no model labels or training',
        'selection': 'Two complete episodes per chosen task; five fixed 10%-90% time positions per episode',
        'not_claimed': ['full snapshot integrity', 'representative dataset frequencies', 'controller executable actions', 'training/evaluation split'],
        'action_names': info['features']['action']['names'], 'fps': info['fps'],
        'sample_count': len(samples), 'episode_count': len(reports), 'task_count': len(TASK_IDS),
        'episodes': reports, 'skipped_candidates': skipped})
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    samples = build(args.root.resolve(), args.out.resolve())
    print(f'Wrote {len(samples)} review candidates to {args.out}')


if __name__ == '__main__':
    main()
