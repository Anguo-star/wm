#!/usr/bin/env python3
"""Audit one local FineART window using official FK and independent URDF chains.

Creates numerical diagnostics and projection figures, never training labels.
Requires the separate geometry environment (pin, pandas, pyarrow, OpenCV,
matplotlib). Camera calibration is nominal; no pixel ground truth is assumed.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def independent_fk(root, values):
    """URDF origin Rz(yaw) Ry(pitch) Rx(roll), then joint-local motion."""
    poses = {'world': np.eye(4)}
    pending = list(root.findall('joint'))
    while pending:
        progress = False
        for joint in pending[:]:
            parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
            if parent not in poses:
                continue
            origin = joint.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            transform = np.eye(4)
            transform[:3, 3] = xyz
            transform[:3, :3] = rotation([0, 0, 1], rpy[2]) @ rotation([0, 1, 0], rpy[1]) @ rotation([1, 0, 0], rpy[0])
            motion = np.eye(4)
            kind = joint.get('type')
            if kind != 'fixed':
                axis_node = joint.find('axis')
                axis = np.fromstring(axis_node.get('xyz', '1 0 0'), sep=' ') if axis_node is not None else np.array([1., 0., 0.])
                value = values[joint.get('name')]
                if kind in ('revolute', 'continuous'):
                    motion[:3, :3] = rotation(axis, value)
                elif kind == 'prismatic':
                    motion[:3, 3] = axis * value
                else:
                    raise ValueError(f'Unsupported joint type: {kind}')
            poses[child] = poses[parent] @ transform @ motion
            pending.remove(joint)
            progress = True
        if not progress:
            raise ValueError('Unresolved URDF tree')
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    for item in lock['files']:
        assert sha(args.assets / item['path']) == item['sha256'], item['path']
    sample_path = args.pilot / 'representative_sample.json'
    sample = json.loads(sample_path.read_text())
    mapping = json.loads((args.assets / 'joint_mapping.json').read_text())
    intrinsics = json.loads((args.assets / 'cameras/intrinsics.json').read_text())
    root = ET.parse(args.assets / 'trossen_dual_arm_SA.urdf').getroot()
    joints = {j.get('name'): j for j in root.findall('joint')}
    spec = importlib.util.spec_from_file_location('fineart_official_fk', args.assets / 'examples/compute_ee_poses.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    fk = official.FineArtFK(args.assets)
    for name in [*mapping['mapping'].values(), *mapping['mirror_joints']]:
        assert name in joints and fk.model.existJointName(name), name
    frame_names = [link.get('name') for link in root.findall('link')]
    for name in frame_names:
        assert fk.model.existFrame(name), name

    q0 = np.asarray(sample['observation_state'], dtype=float)
    targets = np.asarray(sample['action_target']['values'], dtype=float)
    assert q0.shape == (14,) and targets.shape == (30, 14)
    states = np.vstack([q0, targets])
    assert np.isfinite(states).all()
    selection = json.loads((args.pilot / 'selection.json').read_text())
    assert selection['action_names'] == mapping['order']
    episode = next(e for e in selection['episodes'] if e['episode_index'] == sample['episode_index'])
    data_path = Path(episode['source_files']['data']['path'])
    frame = sample['frame_index']
    df = pd.read_parquet(data_path, columns=['episode_index', 'frame_index', 'observation.state', 'action'],
                         filters=[('episode_index', '==', sample['episode_index']), ('frame_index', '>=', frame), ('frame_index', '<=', frame + 30)])
    df = df.sort_values('frame_index')
    assert df.frame_index.tolist() == list(range(frame, frame + 31))
    assert np.array_equal(states, np.stack(df['observation.state']))
    assert np.array_equal(targets, np.stack(df['action'])[:30])

    bounds = np.array([[float(joints[mapping['mapping'][name]].find('limit').get(k)) for k in ('lower', 'upper')] for name in mapping['order']])
    rng = np.random.default_rng(1130)
    random_states = rng.uniform(bounds[:, 0], bounds[:, 1], (64, 14))
    max_position, max_rotation, max_mirror = 0., 0., 0.
    for state in np.vstack([states, random_states]):
        values = dict(zip(mapping['mapping'].values(), state))
        values.update({name: values[source] for name, source in mapping['mirror_joints'].items()})
        independent = independent_fk(root, values)
        q = fk.q_from_state(state)
        for name, source in mapping['mirror_joints'].items():
            a, b = [fk.model.joints[fk.model.getJointId(n)].idx_q for n in (name, source)]
            max_mirror = max(max_mirror, abs(float(q[a] - q[b])))
        for name in frame_names:
            actual, expected = fk.frame_pose(q, name), independent[name]
            max_position = max(max_position, float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])))
            max_rotation = max(max_rotation, float(np.max(np.abs(actual[:3, :3] - expected[:3, :3]))))
    assert max_position < 1e-10 and max_rotation < 1e-10 and max_mirror == 0

    args.out.mkdir(parents=True, exist_ok=True)
    trajectories = {side: [fk.frame_pose(fk.q_from_state(s), name).copy() for s in states] for side, name in mapping['end_effector_links'].items()}
    rows = []
    for i, state in enumerate(states):
        poses = fk.ee_poses(state)
        row = {'frame_index': frame + i, 'seconds_from_current': i / selection['fps']}
        for side, (position, quaternion) in poses.items():
            row.update({f'{side}_{axis}_m': float(v) for axis, v in zip('xyz', position)})
            row.update({f'{side}_q{axis}': float(v) for axis, v in zip('xyzw', quaternion)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out / 'ee_poses.csv', index=False)

    # Diagnostic overlays: present-frame EEF crosses; future measured EEF path
    # in the present camera frame. These future points are never student input.
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8), dpi=150)
    projections = {}
    for ax, image_info in zip(axes.flat, sample['current_images']):
        image_path = Path(image_info['path'])
        assert sha(image_path) == image_info['sha256']
        camera = image_info['camera'].split('.')[-1]
        params = intrinsics['cameras'][camera]
        image = cv2.imread(str(image_path))
        assert image is not None and image.shape[:2] == (360, 640)
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        camera_pose = fk.frame_pose(fk.q_from_state(q0), params['urdf_frame']).copy()
        camera_inverse = np.linalg.inv(camera_pose)
        projections[camera] = {}
        for side, color in [('left', '#13cddd'), ('right', '#ff54c8')]:
            positions = np.array([pose[:3, 3] for pose in trajectories[side]])
            camera_points = (camera_inverse @ np.column_stack([positions, np.ones(len(positions))]).T).T[:, :3]
            in_front = camera_points[:, 2] > 0
            uv = np.full((len(camera_points), 2), np.nan)
            if in_front.any():
                uv[in_front] = cv2.projectPoints(camera_points[in_front], np.zeros(3), np.zeros(3), np.asarray(params['K'], float), np.asarray(params['D'], float))[0].reshape(-1, 2)
            visible = in_front & (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 360)
            projected = np.where(visible[:, None], uv, np.nan)
            ax.plot(projected[:, 0], projected[:, 1], color=color, linewidth=1, alpha=.8)
            if visible[0]:
                ax.scatter(*uv[0], marker='+', s=180, linewidths=2, color=color)
                ax.annotate(side + ' EE', uv[0], xytext=(7, -14), textcoords='offset points', color=color, fontsize=9,
                            bbox={'facecolor': 'black', 'alpha': .55, 'pad': 1, 'edgecolor': 'none'})
            projections[camera][side] = {'current_pixel_uv': uv[0].tolist() if in_front[0] else None,
                                         'depth_m': float(camera_points[0, 2]), 'in_image': bool(visible[0])}
        ax.set_title(camera, fontsize=10)
        ax.set_xlim(0, 640)
        ax.set_ylim(360, 0)
        ax.axis('off')
    fig.suptitle(f'FineART {sample["sample_id"]} | nominal calibration | cross: current EE | line: next 1 s (audit only)', fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out / 'projection_current.png', bbox_inches='tight')
    plt.close(fig)
    summary = {
        'status': 'offline_fk_crosscheck_passed; nominal_projections_generated_not_calibrated',
        'sample_id': sample['sample_id'], 'sample_sha256': sha(sample_path),
        'geometry_lock_sha256_at_run': sha(args.lock),
        'geometry_assets': {item['path']: item['sha256'] for item in lock['files']},
        'source_parquet': str(data_path), 'source_dataset_revision': selection['revision'],
        'checker_sha256': sha(__file__),
        'environment': {'pinocchio': official.pin.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__},
        'checks': {'real_frames': 31, 'random_configurations': 64, 'seed': 1130, 'links_per_configuration': len(frame_names),
                   'channel_order_matches': True, 'source_states_and_actions_match': True, 'mirrored_carriages_equal': True,
                   'independent_vs_official_max_position_error_m': max_position,
                   'independent_vs_official_max_rotation_element_error': max_rotation,
                   'nominal_joint_limit_violations_in_real_frames': int(np.sum((states < bounds[:, 0]) | (states > bounds[:, 1])))},
        'end_effectors': {side: {'current_world_xyz_m': trajectory[0][:3, 3].tolist(),
                                'path_length_over_1s_m': float(np.linalg.norm(np.diff(np.array([x[:3, 3] for x in trajectory]), axis=0), axis=1).sum())}
                          for side, trajectory in trajectories.items()},
        'projection_at_current_frame': projections,
        'visual_review': 'pending; projections alone do not measure calibration error or confirm contact',
        'not_verified': ['per-episode camera calibration / pixel ground truth', 'gripper 0..1 normalization',
                         'semantic primitive fit', 'IK/controller replay', 'task success', 'policy latency'],
        'artifacts': {name: str((args.out / name).resolve()) for name in ['ee_poses.csv', 'projection_current.png']},
        'new_training_rows_generated': 0,
    }
    dump(args.out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
