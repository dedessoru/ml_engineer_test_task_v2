FPS = 5
IMGSZ = 1920
CONF = 0.05
CLIP_NAME = 'eval_ADD_forward_highway'
VEHICLE_CLASSES = ('car', 'bus', 'truck')

from pathlib import Path
import csv
import hashlib
import json
import shlex
import shutil
import statistics
import subprocess
import zipfile
import math


def main():
    import torch
    import ultralytics
    from ultralytics import YOLO
    video = Path('data/ADD.mp4')
    assert video.is_file() and video.stat().st_size > 1_000_000
    assert not video.open('rb').read(150).startswith(b'version https://git-lfs')
    weights = next(Path('.').glob('**/yolo26x.pt'))
    assert not weights.open('rb').read(150).startswith(b'version https://git-lfs')
    for tool in ('ffmpeg', 'ffprobe'):
        assert shutil.which(tool), tool
    commands = []
    def run(cmd, **kwargs):
        commands.append(shlex.join(cmd))
        print('COMMAND:', commands[-1], flush=True)
        return subprocess.run(cmd, check=True, **kwargs)
    probe = json.loads(run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(video)], capture_output=True, text=True).stdout)
    stream = next(s for s in probe['streams'] if s['codec_type'] == 'video')
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print('PREFLIGHT:', video.stat().st_size, weights, 'torch', torch.__version__, 'ultralytics', ultralytics.__version__, 'device', device, flush=True)
    images = Path('data/images') / CLIP_NAME
    run_dir = Path('data/predictions') / f'{CLIP_NAME}_imgsz1920_conf005'
    labels = run_dir / 'labels'
    frozen = run_dir.with_name(run_dir.name + '_FROZEN')
    confidence_csv = run_dir.with_name(run_dir.name + '_confidences.csv')
    manifest = run_dir.with_name(run_dir.name + '_FROZEN_sha256.txt')
    archive = Path('data/cvat/ADD_cvat_conf005.zip')
    for p in (images, run_dir, frozen, confidence_csv, manifest, archive):
        if p.exists():
            raise FileExistsError(f'Refusing to overwrite: {p}')
    images.mkdir()
    labels.mkdir(parents=True)
    run(['ffmpeg', '-nostdin', '-n', '-i', str(video), '-map', '0:v:0', '-vf', f'fps={FPS}', '-c:v', 'png', '-start_number', '1', str(images / 'frame_%06d.png')])
    frames = sorted(images.glob('*.png'))
    assert frames
    with (run_dir / 'frames.csv').open('x', newline='') as f:
        writer = csv.writer(f); writer.writerow(['frame_file', 'time_sec'])
        writer.writerows((p.name, f'{i / FPS:.6f}') for i, p in enumerate(frames))
    model = YOLO(str(weights))
    ids = [k for k, v in model.names.items() if v in VEHICLE_CLASSES]
    assert len(ids) == len(VEHICLE_CLASSES)
    counts = []
    with confidence_csv.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame_file','x1','y1','x2','y2','conf','original_class'])
        for i, p in enumerate(frames):
            try:
                result = model.predict(str(p), imgsz=IMGSZ, conf=CONF, classes=ids, device=device, save=False, verbose=False)[0]
            except Exception as e:
                if device != 'mps': raise
                print('MPS failed; falling back to CPU:', repr(e), flush=True)
                device = 'cpu'
                model = YOLO(str(weights))
                result = model.predict(str(p), imgsz=IMGSZ, conf=CONF, classes=ids, device=device, save=False, verbose=False)[0]
            assert result.orig_shape == (stream['height'], stream['width'])
            lines = []
            for box in result.boxes:
                cls = int(box.cls.item())
                if cls not in ids: continue
                values = box.xywhn[0].cpu().tolist()
                assert all(math.isfinite(v) and 0 <= v <= 1 for v in values)
                lines.append('0 ' + ' '.join(f'{v:.9f}' for v in values))
                writer.writerow([p.name, *box.xyxy[0].cpu().tolist(), float(box.conf.item()), model.names[cls]])
            (labels / p.with_suffix('.txt').name).write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
            counts.append(len(lines))
            print(f'Frame {i+1}/{len(frames)}: {len(lines)} boxes ({device})', flush=True)
    txts = sorted(labels.glob('*.txt'))
    assert [p.stem for p in frames] == [p.stem for p in txts]
    for p in txts:
        for line in p.read_text().splitlines():
            parts = line.split()
            assert len(parts) == 5 and parts[0] == '0'
            assert all(math.isfinite(float(v)) and 0 <= float(v) <= 1 for v in parts[1:])
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('data.yaml', 'path: ./\ntrain: train.txt\nnames: {0: vehicle}\n')
        z.writestr('train.txt', ''.join(f'images/train/{p.name}\n' for p in frames))
        for p in frames: z.write(p, f'images/train/{p.name}')
        for p in txts: z.write(p, f'labels/train/{p.name}')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith('.png')]) == len(txts)
        for p in txts: assert z.read(f'labels/train/{p.name}') == p.read_bytes()
    frozen.mkdir()
    hashes = []
    for p in txts:
        target = frozen / p.name
        shutil.copyfile(p, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == hashlib.sha256(p.read_bytes()).hexdigest()
        hashes.append(f'{digest}  {target.as_posix()}\n')
        target.chmod(0o444)
    manifest.write_text(''.join(hashes), encoding='utf-8')
    manifest.chmod(0o444)
    frozen.chmod(0o555)
    report = dict(zip_path=str(archive), frames=len(frames), boxes=sum(counts), boxes_per_frame=dict(min=min(counts), median=statistics.median(counts), max=max(counts)), fraction_empty_frames=counts.count(0)/len(counts), resolution=[stream['width'], stream['height']], source_fps=stream['avg_frame_rate'], extracted_fps=FPS, video_duration_sec=float(stream['duration']), container_duration_sec=float(probe['format']['duration']), device=device, vehicle_classes=VEHICLE_CLASSES, commands=['python3 -m venv .venv_ADD', '.venv_ADD/bin/python -m pip install torch ultralytics', '.venv_ADD/bin/python scripts/prepare_ADD_cvat.py', *commands], note='Labels are auto-generated and not reviewed. No training or evaluation metrics computed.', layout='Existing layout matched: frame_%06d.png and run/labels/*.txt; frames.csv in run root.')
    (run_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()
