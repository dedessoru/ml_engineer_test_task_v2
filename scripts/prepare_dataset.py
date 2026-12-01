CONFIG = {
    'clips': {'A': 'train_A_highway_interchange', 'B': 'train_B_rural_highway_light_traffic',
              'C': 'train_C_simple_highway_top-down', 'D': 'train_D_urban_intersection'},
    'sampling_fps': 1,  # Confirmed by user; time=(frame_idx-1)/fps, not recovered PTS.
    'horizontal_fov_deg': 84, 'L_real_m': 2.85, 'scaled_width': 1920,
    'bands_m': [200, 400], 'tiny_side_px': 3, 'huge_frame_fraction': 0.25,
    'visual_samples': 8, 'image_copy': 'byte-for-byte copy, no resize',
    'missing_labels': 'empty TXT only when absence is unambiguous',
    'fixes': 'none; preserve invalid boxes and duplicates, report only',
    'distance_invalid_sizes': 'exclude nonpositive sizes from distance statistics; report count',
    'percentiles': 'linear interpolation', 'band_boundaries': '[0,200], (200,400], (400,infinity)',
    'portrait_policy': 'no portrait transformation chosen; native and width-scaled scenarios only',
    'time_origin': 'first extracted frame assumed t=0; original PTS not recovered',
    'xml_dimensions': 'must equal actual PNG dimensions; otherwise stop',
    'class_mapping': 'all source classes collapse to 0=vehicle',
    'test_clips': ['eval_original', 'ADD'], 'visual_output': 'JPEG at original resolution, quality 92',
}

from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw, ImageFont

OUT = Path('data/prepared')
COMMANDS = ['.venv_ADD/bin/python scripts/prepare_dataset.py']


def write_csv(path, fields, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def percentile(values, q):
    a = sorted(values)
    if not a: return ''
    i = (len(a)-1)*q; lo = int(i); hi = math.ceil(i)
    return a[lo] + (a[hi]-a[lo])*(i-lo)


def band(d):
    return 0 if d <= 200 else 1 if d <= 400 else 2


def measures(box, width, height, scale=1):
    _, _, w, h = box
    if w <= 0 or h <= 0: return None
    length = math.sqrt((w*width*scale)*(h*height*scale))
    focal = (width*scale/2)/math.tan(math.radians(CONFIG['horizontal_fov_deg']/2))
    return length, focal*CONFIG['L_real_m']/length


def main():
    if OUT.exists(): raise FileExistsError('Refusing to overwrite existing data/prepared')
    records = {}; structures = {}; issues = []; classes = {}; sanity = {}
    # Complete read-only preflight before creating any output.
    for clip, folder in CONFIG['clips'].items():
        archive = Path('data/hand')/f'{clip}.zip'
        if not archive.is_file() or archive.open('rb').read(150).startswith(b'version https://git-lfs'):
            raise ValueError(f'Missing archive or LFS pointer: {archive}')
        paths = sorted((Path('data/images')/folder).glob('*.png'))
        if not paths: raise ValueError(f'No PNGs: {folder}')
        image_map = {}
        for path in paths:
            if path.open('rb').read(8) != b'\x89PNG\r\n\x1a\n': raise ValueError(f'Not real PNG: {path}')
            with Image.open(path) as im:
                assert im.format == 'PNG'; size = im.size; im.verify()
            if path.stem in image_map: raise ValueError(f'Duplicate image stem: {path}')
            image_map[path.stem] = (path, size)
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            if len(names) != len(set(names)): raise ValueError(f'Duplicate ZIP members: {archive}')
            for name in names:
                if Path(name).is_absolute() or '..' in Path(name).parts: raise ValueError('Unsafe ZIP path')
            yaml = {n:z.read(n).decode() for n in names if n.endswith(('.yaml','.yml'))}
            xmls = [n for n in names if n.endswith('.xml')]
            label_map = {}; counter = Counter()
            if xmls:
                assert len(xmls) == 1
                root = ET.fromstring(z.read(xmls[0])); nodes = root.findall('image')
                ordered = [int(re.search(r'(\d+)$',Path(n.attrib['name']).stem)[1]) for n in nodes]
                if clip == 'C' and ordered != sorted(ordered):
                    issues.append(dict(clip=clip,frame_file='',issue='C frame order incorrect',line=json.dumps(ordered)))
                for node in nodes:
                    stem = Path(node.attrib['name']).stem
                    if stem in label_map: raise ValueError(f'Duplicate annotation name {stem}')
                    if stem not in image_map: raise ValueError(f'Unmatched XML image {stem}')
                    width,height = image_map[stem][1]
                    if (int(node.attrib['width']),int(node.attrib['height'])) != (width,height): raise ValueError('XML/PNG dimensions differ')
                    boxes=[]
                    if any(child.tag != 'box' for child in node): raise ValueError('Unsupported non-box shape')
                    for j,b in enumerate(node.findall('box'),1):
                        x1,y1,x2,y2=[float(b.attrib[k]) for k in ('xtl','ytl','xbr','ybr')]
                        box=((x1+x2)/2/width,(y1+y2)/2/height,(x2-x1)/width,(y2-y1)/height)
                        counter[b.attrib['label']]+=1
                        boxes.append((box,f'box {j}: '+ET.tostring(b,encoding='unicode').strip()))
                    label_map[stem]=boxes
                fmt='CVAT XML'
                declared=[n.text for n in root.findall('./meta/job/labels/label/name')]
            else:
                fmt='YOLO TXT'; declared=['vehicle (class 0, from data.yaml)']
                for name in names:
                    if not name.startswith('labels/') or not name.endswith('.txt'): continue
                    stem=Path(name).stem
                    if stem in label_map: raise ValueError(f'Duplicate annotation name {stem}')
                    boxes=[]
                    for j,line in enumerate(z.read(name).decode().splitlines(),1):
                        if not line.strip(): continue
                        fields=line.split()
                        if len(fields)!=5: raise ValueError(f'Expected 5 columns: {name}:{j}')
                        cls=int(fields[0]); box=tuple(map(float,fields[1:]))
                        counter[f'{cls}:vehicle' if cls==0 else str(cls)]+=1
                        boxes.append((box,f'{j}: {line}'))
                    label_map[stem]=boxes
            missing=sorted(set(image_map)-set(label_map)); extra=sorted(set(label_map)-set(image_map))
            if extra: raise ValueError(f'Labels without images: {extra}')
            # Confirm exact basename identity, never map by archive order.
            structures[clip]=dict(format=fmt,files=sum(not n.endswith('/') for n in names),folders=sorted({str(Path(n).parent) for n in names}),yaml=yaml,classes=declared)
            sanity[clip]=dict(images_without_labels=missing,labels_without_images=extra,name_mismatches=[],duplicates=[],sizes=sorted(set(s for _,s in image_map.values())))
            classes[clip]=dict(counter)
            entries=[]
            for stem,(path,(width,height)) in image_map.items():
                idx=int(re.search(r'(\d+)$',stem)[1]); boxes=label_map.get(stem,[])
                seen=set()
                for box,line in boxes:
                    if not all(math.isfinite(v) for v in box): raise ValueError(f'Nonfinite value: {clip}/{stem}: {line}')
                    x,y,w,h=box; flags=[]
                    if any(v<0 or v>1 for v in box): flags.append('value_outside_0_1')
                    if w<=0 or h<=0: flags.append('nonpositive_size')
                    if x-w/2<0 or y-h/2<0 or x+w/2>1 or y+h/2>1: flags.append('box_extends_beyond_image')
                    if box in seen: flags.append('exact_duplicate_box')
                    seen.add(box)
                    if w>0 and h>0 and min(w*width,h*height)<CONFIG['tiny_side_px']: flags.append('tiny_side_below_3px')
                    if w*h>CONFIG['huge_frame_fraction'] and w>0 and h>0: flags.append('huge_area_above_25pct')
                    for flag in flags: issues.append(dict(clip=clip,frame_file=f'{clip}_{idx:06d}.png',issue=flag,line=line))
                entries.append(dict(path=path,width=width,height=height,idx=idx,boxes=boxes))
            records[clip]=sorted(entries,key=lambda r:r['idx'])
        print(clip,json.dumps(structures[clip],ensure_ascii=False), 'MATCH',sanity[clip],flush=True)
    eval_path=Path('data/hand/eval.zip')
    eval_count=None
    if eval_path.is_file():
        with zipfile.ZipFile(eval_path) as z: eval_count=sum(not n.is_dir() for n in z.infolist())
    OUT.mkdir()
    for clip in CONFIG['clips']:
        target=OUT/'_unzipped'/clip; target.mkdir(parents=True)
        with zipfile.ZipFile(Path('data/hand')/f'{clip}.zip') as z: z.extractall(target)
    manifest=[]; stats=[]; summaries={}
    for clip,entries in records.items():
        image_dir=OUT/'images'/clip; label_dir=OUT/'labels'/clip
        image_dir.mkdir(parents=True); label_dir.mkdir(parents=True)
        for entry in entries:
            name=f"{clip}_{entry['idx']:06d}.png"; target=image_dir/name
            shutil.copyfile(entry['path'],target)
            assert hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(entry['path'].read_bytes()).digest()
            # repr preserves source numeric precision; no clipping, deduplication, or rounding fixes.
            (label_dir/Path(name).with_suffix('.txt')).write_text(''.join('0 '+' '.join(repr(v) for v in box)+'\n' for box,_ in entry['boxes']))
            manifest.append(dict(clip=clip,frame_file=name,source_file=str(entry['path']),frame_idx=entry['idx'],time_sec=(entry['idx']-1)/CONFIG['sampling_fps'],W_px=entry['width'],H_px=entry['height'],n_boxes=len(entry['boxes'])))
        for scenario in ['native','width_1920']:
            ls=[]; ds=[]; bands=Counter(); invalid=0
            for entry in entries:
                scale=1 if scenario=='native' else CONFIG['scaled_width']/entry['width']
                for box,_ in entry['boxes']:
                    result=measures(box,entry['width'],entry['height'],scale)
                    if result is None: invalid+=1; continue
                    length,distance=result; ls.append(length); ds.append(distance); bands[band(distance)]+=1
            row=dict(clip=clip,scenario=scenario,frames=len(entries),boxes=sum(len(e['boxes']) for e in entries),invalid_distance_boxes=invalid,band_0_200=bands[0],band_200_400=bands[1],band_gt400=bands[2])
            for prefix,values in [('L_px',ls),('D_m',ds)]:
                for name,q in [('median',.5),('p10',.1),('p90',.9)]: row[f'{prefix}_{name}']=percentile(values,q)
            stats.append(row)
        summaries[clip]=dict(images=len(entries),boxes=sum(len(e['boxes']) for e in entries),classes_collapsed=classes[clip])
    write_csv(OUT/'manifest.csv',list(manifest[0]),manifest)
    write_csv(OUT/'label_issues.csv',['clip','frame_file','issue','line'],issues)
    write_csv(OUT/'band_stats_train.csv',list(stats[0]),stats)
    folds={}
    for held in CONFIG['clips']:
        def items(clips): return [dict(image=str(OUT/'images'/c/f"{c}_{e['idx']:06d}.png"),label=str(OUT/'labels'/c/f"{c}_{e['idx']:06d}.txt")) for c in clips for e in records[c]]
        train=[c for c in CONFIG['clips'] if c!=held]
        folds[f'fold_{held}']=dict(train_clips=train,val_clips=[held],train=items(train),val=items([held]))
    (OUT/'splits.json').write_text(json.dumps(dict(folds=folds,test_clips=CONFIG['test_clips'],test_policy='untouchable; names only, no file lists'),indent=2)+'\n')
    for clip,entries in records.items():
        check=OUT/'check'/clip; check.mkdir(parents=True)
        font=ImageFont.load_default(size=16 if entries[0]['width']<3000 else 24)
        def draw(entry,path):
            with Image.open(entry['path']) as source: im=source.convert('RGB')
            painter=ImageDraw.Draw(im)
            for box,_ in entry['boxes']:
                x,y,w,h=box; result=measures(box,entry['width'],entry['height'])
                if result is None: continue
                _,distance=result; color=['#00dd00','#ff9900','#ff3030'][band(distance)]
                corners=((x-w/2)*im.width,(y-h/2)*im.height,(x+w/2)*im.width,(y+h/2)*im.height)
                painter.rectangle(corners,outline=color,width=3)
                painter.text((corners[0],corners[1]),f'{distance:.1f}m',font=font,fill=color,stroke_width=1,stroke_fill='black')
            im.save(path,quality=92)
        indices=[round(i*(len(entries)-1)/7) for i in range(8)]
        for i in indices:
            e=entries[i]; draw(e,check/f"even_{clip}_{e['idx']:06d}.jpg")
        if clip=='A':
            def middle(e): return sum(1 for b,_ in e['boxes'] if (m:=measures(b,e['width'],e['height'])) and band(m[1])==1)
            top=sorted(entries,key=lambda e:(-middle(e),e['idx']))[:8]
            for rank,e in enumerate(top,1): draw(e,check/f"top200_400_{rank:02d}_{clip}_{e['idx']:06d}.jpg")
    issue_counts=dict(Counter(i['issue'] for i in issues))
    proposals=[]
    if issue_counts.get('box_extends_beyond_image'): proposals.append('PROPOSED: clip out-of-bounds boxes to image; NOT APPLIED')
    if issue_counts.get('exact_duplicate_box'): proposals.append('PROPOSED: drop exact duplicate boxes; NOT APPLIED')
    questions=[]
    if proposals: questions.append('Approve or reject proposed clipping/deduplication; output currently preserves all boxes.')
    if issue_counts.get('tiny_side_below_3px') or issue_counts.get('huge_area_above_25pct'): questions.append('Review flagged tiny/huge boxes; all retained.')
    for c,s in sanity.items():
        if any(h>w for w,h in s['sizes']): questions.append(f'{c}: choose native or width-scaled portrait handling; neither applied.')
        if len(s['sizes'])>1: questions.append(f'{c}: mixed image dimensions; review before training.')
    report=dict(config=CONFIG,structures=structures,sanity=sanity,summary=summaries,eval_file_count_only=eval_count,issues=issue_counts,proposed=proposals,band_table=stats,open_questions=questions,outputs=['data/prepared/_unzipped/','data/prepared/images/','data/prepared/labels/','data/prepared/manifest.csv','data/prepared/label_issues.csv','data/prepared/band_stats_train.csv','data/prepared/splits.json','data/prepared/check/','data/prepared/report.json','scripts/prepare_dataset.py'],commands_run=COMMANDS,notes=['No models, training, or evaluation metrics. Requested geometric distance summaries only.','Original PTS not recovered; timestamps estimated from user-confirmed 1 fps and frame index.','Width scaling changes L_px but cancels in D when focal length scales consistently.','Original PNG bytes copied and hash-verified. All source files untouched.'])
    (OUT/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
