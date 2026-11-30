#!/usr/bin/env python3
"""Make a standalone inspection page for one candidate; no model annotation calls."""
import argparse
import base64
import html
import json
from pathlib import Path

import av
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from build_fineart_pilot import dump, nearest_frame


def make(pilot, sample_id):
    sample_dir = pilot / 'samples' / sample_id
    sample = json.loads((sample_dir / 'sample.json').read_text())
    selection = json.loads((pilot / 'selection.json').read_text())
    episode = next(e for e in selection['episodes'] if e['episode_index'] == sample['episode_index'])
    raw = pq.read_table(sample['source']['data_path'],
        filters=[('episode_index', '=', sample['episode_index']), ('frame_index', '=', sample['frame_index'])]).to_pylist()[0]
    dump(pilot / 'representative_raw_row.json', raw)
    dump(pilot / 'representative_sample.json', sample)
    previous = []
    for current in sample['current_images']:
        timestamp = max(current['video_origin_seconds'], current['requested_pts'] - 1.0)
        with av.open(current['video_path']) as video:
            frame, _ = nearest_frame(video, timestamp, .51 / selection['fps'])
            destination = sample_dir / ('previous_' + current['camera'].rsplit('.', 1)[-1] + '.jpg')
            frame.to_image().save(destination, quality=92)
        previous.append({'camera': current['camera'], 'path': str(destination), 'decoded_pts': frame.time})
    # Contact sheets are inspection artifacts; source images remain unchanged.
    for phase, views in [('current', sample['current_images']), ('previous', previous),
                         ('future', sample['future_evidence']['images'])]:
        canvas = Image.new('RGB', (1280, 780), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, view in enumerate(views):
            x, y = (i % 2) * 640, (i // 2) * 390
            draw.text((x + 12, y + 6), f'{phase} | {view["camera"].rsplit(".", 1)[-1]} | PTS={view["decoded_pts"]:.3f}s', fill='black')
            canvas.paste(Image.open(view['path']), (x, y + 30))
        canvas.save(pilot / f'representative_{phase}.jpg', quality=93)

    def esc(value):
        return html.escape(str(value))

    def code(value):
        return '<pre>' + esc(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre>'

    def photo(path, caption):
        encoded = base64.b64encode(Path(path).read_bytes()).decode()
        return f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="{esc(caption)}"><figcaption>{esc(caption)}</figcaption></figure>'

    names = selection['action_names']
    table = ''.join(f'<tr><td>{i}</td><td>{esc(name)}</td><td>{sample["observation_state"][i]:.6f}</td><td>{sample["action_target"]["values"][0][i]:.6f}</td><td>{sample["action_target"]["values"][0][i]-sample["observation_state"][i]:+.6f}</td></tr>' for i,name in enumerate(names))
    subtask = sample['active_subtask']
    draft = {
        'input': {'images': [v['camera'] + ' @ current time' for v in sample['current_images']],
                  'task': sample['task'], 'observation_state': sample['observation_state']},
        'target': {'subtask_from_dataset': subtask['content'] if subtask else None,
                   'visual_progress': None,
                   'action_chunk_shape': [len(sample['action_target']['values']), len(names)],
                   'action_values_source': 'representative_sample.json → action_target.values'},
        'status': 'inspection_only_not_training_ready',
        'visual_progress_source': 'not generated; decide the label format after inspecting this example'}
    dump(pilot / 'representative_target_design.json', draft)
    visual_note = ''
    if sample_id == 'ep08365_f000253':
        visual_note = '''<div class="callout"><b>用本例理解新增标注可以做什么</b><p>当前高位图中，右侧夹爪接近桌面右侧的一块蓝色积木；右腕画面也能看到近处的蓝色积木。结合前 1 秒的画面，可以尝试描述为：“右夹爪从黄色盒子附近移向桌面右侧的蓝色积木，当前尚不能确认已经夹住。”</p><p>这是当前会话看图后的说明性草稿，尚未作为训练标签写入；它与原始“把蓝色积木放进黄色盒子”的意图标注不同。抓取成功、接触稳定等事实需要更明确证据，不能只从任务文字推断。</p></div>'''
    tasks = {}
    for ep in selection['episodes']:
        tasks.setdefault(ep['task'], []).append(ep['episode_index'])
    pool = ''.join(f'<tr><td>{esc(task)}</td><td>{esc(", ".join(map(str,eps)))}</td><td>10</td></tr>' for task,eps in tasks.items())
    rows = ''.join(f'<tr><td>{s["timestamp"]:.3f} s</td><td>{esc(s["content"])}</td><td>{"截至当前已出现" if s["timestamp"] <= sample["timestamp"] else "未来标注，不进入当前输入"}</td></tr>' for s in raw['language_persistent'] if s.get('style')=='subtask')
    body = f'''<header><div class="eyebrow">FINEART / 数据样本拆解</div><h1>先看懂一条轨迹，再决定如何打标</h1><p>100 条候选样本已选好；当前只解释一条原始轨迹样例，没有批量调用大模型、没有开始训练。</p></header>
<nav><a href="#example">代表样本</a><a href="#labels">文字标注</a><a href="#action">状态与动作</a><a href="#build">样本构造</a><a href="#pool">100 条候选池</a></nav>
<section id="example"><h2>1. 一条样本，是轨迹中的一个决策时刻</h2><p><b>任务：</b>{esc(sample['task'])}{'（按颜色分拣积木）' if sample['task_index'] == 96 else ''}</p><p><b>Episode：</b>{sample['episode_index']} · <b>帧：</b>{sample['frame_index']} · <b>当前时间：</b>{sample['timestamp']:.3f} s · <b>整条轨迹：</b>{episode['frames']} 帧 / {episode['last_timestamp']:.2f} s / {selection['fps']} FPS</p>
<p>四张图是同一时刻的四个视角，合起来算一个样本。cam_high / cam_low 是外部视角，另外两路是左、右腕部视角。文件中图像尺寸均为 640 × 360。</p>
{photo(pilot/'representative_current.jpg','当前时刻：四路同步画面，可作为策略输入')}
<details><summary>展开：前 1 秒的四视角（历史输入可用）</summary>{photo(pilot/'representative_previous.jpg','前 1 秒：用于辅助判断运动阶段，属于已发生历史')}</details>
<details><summary>展开：后 1 秒的四视角（核验依据，不进入当前输入）</summary>{photo(pilot/'representative_future.jpg','后 1 秒：已发生的真实后果，只用于后果标签与审核')}</details></section>
<section id="labels"><h2>2. 数据里已经有任务与子任务文字</h2><div class="callout"><b>当前生效的原始子任务（不是大模型新生成）：</b><p>{esc(subtask['content'] if subtask else '当前还没有子任务标注')}</p><p>开始时间：{subtask['timestamp'] if subtask else '—'} s。它描述当前要做什么，并不直接证明已经抓住、放稳或完成。</p></div>
<p><code>language_persistent</code> 在这一行里存有整条轨迹的子任务时间轴。因此读取一行不代表只能看到过去，必须按当前时刻筛选。<code>language_events</code> 是另一类事件字段；本样例当前值为 <code>{esc(json.dumps(raw['language_events'],ensure_ascii=False))}</code>。</p>
<details><summary>展开：原始子任务时间轴（仅供人审，未来条目不可塞进模型当前输入）</summary><div class="scroll"><table><thead><tr><th>开始时间</th><th>原始文字</th><th>当前可用性</th></tr></thead><tbody>{rows}</tbody></table></div></details></section>
<section id="action"><h2>3. 状态与动作都是 14 个数，但含义不同</h2><p><code>observation.state</code> 是当前记录状态；<code>action</code> 是该时刻的数据集动作标签。下表逐通道对照当前状态与第一个动作值，最后一列仅为算术差值，不能直接当作控制指令。</p>
<div class="scroll"><table><thead><tr><th>通道</th><th>原始名称</th><th>当前 state</th><th>第一个 action</th><th>action − state</th></tr></thead><tbody>{table}</tbody></table></div>
<p>显示值保留六位小数，JSON 保存原始 float32 数值。左右各 7 个通道，具体名称照数据集 schema 保留；不能一律称为“7 个关节角”，也不凭这些字段推算厘米级末端移动。</p>
<p>整条 episode 内 <code>action[t]</code> 与 <code>state[t+1]</code> 的平均绝对差为 <b>{episode['mean_abs_action_minus_next_state']:.9g}</b>。这是所选轨迹的观察结果，不证明原始控制器命令的含义，也不代表全库都如此。</p>
<p>本次从当前帧起保留连续 <b>30 × 14</b> 个原始动作值，约 1 秒。它保留过程中每步的变化；只取最终状态会丢掉中间动作。是否转换为 joint-relative 或末端动作，后续单独验证。</p></section>
<section id="build"><h2>4. 先分清“已有标签”和“需要补的标签”</h2><div class="scroll"><table><thead><tr><th>内容</th><th>来源</th><th>现在如何用</th></tr></thead><tbody>
<tr><td>当前四视角、state、任务</td><td>原始数据</td><td>构成模型输入；历史帧可另做对照</td></tr>
<tr><td>当前子任务文字</td><td>原始 language_persistent</td><td>按时间筛选后作为监督目标，保留不含 progress 的对照</td></tr>
<tr><td>未来一段动作数值</td><td>原始 action 序列</td><td>直接读取，不让大模型编造</td></tr>
<tr><td>当前可见状态与操作阶段</td><td>拟由 VLM 看当前/历史图像补充</td><td>先在本例讨论标签定义；看不清时明确 unknown</td></tr>
<tr><td>执行后的可见变化</td><td>真实未来图像与状态</td><td>保留证据，后续另做 D2 标签；不混入当前输入</td></tr>
<tr><td>未执行候选动作的结果</td><td>本轨迹没有提供</td><td>不能凭一次示范合成已验证的反事实真值</td></tr></tbody></table></div>
<p>建议先看“原始子任务 + 动作”能表达多少，再判断是否需要短句 <code>visual_progress</code>。FAST 样本不需要长推理过程。下面是字段设计稿，<code>null</code> 表示尚未生成，不是训练标签。</p>{code(draft)}
{visual_note}
<p><a href="representative_raw_row.json">原始 Parquet 行 JSON</a> · <a href="representative_sample.json">已抽取样本与完整动作序列</a> · <a href="representative_target_design.json">输入/目标字段设计</a></p></section>
<section id="pool"><h2>5. 已选好的 100 条候选</h2><p>10 类任务 × 每类 2 个完整 episode × 每条 5 个时刻。使用固定 seed 和时间分位点；这是便于理解与检查的覆盖样本，不代表全库任务频率。所有样本暂标 <code>pilot_review_only</code>，没有据此划定训练/验证集。</p><div class="scroll"><table><thead><tr><th>任务</th><th>Episode ID</th><th>候选数</th></tr></thead><tbody>{pool}</tbody></table></div>
<p>检查了下载完成标记、revision、episode 行数、连续帧号、有限动作值、四路视频末尾覆盖与所取帧的解码时间。完整原始文件的内容哈希尚未重新核验；完成标记与可读性不等于全库完整性审计。</p><p><a href="manifest.jsonl">100 条样本清单</a> · <a href="selection.json">抽样与检查记录</a></p></section>
<footer>FineART 样本审阅产物 · 不替代统一方案文档 · 尚未批量大模型标注或训练</footer>'''
    css = '''*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#203148;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1160px;margin:auto;padding:28px 24px 70px}header{background:#17283e;color:white;padding:36px;border-radius:18px}h1{font-size:32px;margin:10px 0}h2{font-size:24px;line-height:1.5}.eyebrow{color:#9bdace;font-size:13px;letter-spacing:2px}nav{display:flex;gap:18px;flex-wrap:wrap;margin:24px 0}a{color:#2465a8}section{padding:26px;margin:20px 0;background:#fff;border:1px solid #dce5ee;border-radius:14px;scroll-margin-top:20px}p{overflow-wrap:anywhere}figure{margin:20px 0}img{max-width:100%;height:auto;border-radius:8px}figcaption{color:#627489;font-size:14px}details{border-top:1px solid #e2e8ee;padding:16px 0}summary{cursor:pointer;color:#24556e;font-weight:600}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #e1e7ef}th{background:#edf3f7}td{min-width:80px}code{background:#edf2f5;padding:2px 4px;border-radius:4px;font-size:.9em}pre{background:#13263a;color:#dfebf5;padding:20px;border-radius:10px;overflow:auto;font:13px/1.7 monospace}.callout{background:#eaf7f2;padding:20px;border-radius:10px}footer{font-size:13px;color:#738599}@media(max-width:700px){main{padding:16px 12px}header,section{padding:20px}h1{font-size:26px}h2{font-size:21px}table{min-width:650px}}'''
    (pilot / 'review.html').write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FineART｜100 条候选与一条样本拆解</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>')
    print(f'Review: {pilot / "review.html"}; sample: {sample_id}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--sample', required=True)
    args = parser.parse_args()
    make(args.pilot.resolve(), args.sample)
