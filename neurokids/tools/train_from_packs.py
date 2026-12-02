"""Progressively retrain the NeuroKids model from research-export training packs.

A training pack is the zip that the tool's Research export makes when "Include the CT and the edited label"
is ticked: ct.nii.gz (HU), label.nii.gz (hand-edited ventricles, 1 = ventricular CSF), training.json, record.csv.

    # put every pack you have (zips or unzipped folders) in one PRIVATE folder, never in this repo
    python tools/train_from_packs.py --packs ~/neurokids-packs

Each run:
  1. loads every pack plus the 4 original public sample slices,
  2. holds out about 20% of the cases (at least 1, once there are 3 or more) to measure accuracy honestly,
  3. fine-tunes from the current weights (models/neurokids-lite.pth), so learning accumulates run after run,
  4. scores the held-out cases (Dice and volume error against the hand-edited label) and the
     previous model on the same cases, so you can see whether the new version is better,
  5. writes models/neurokids-lite-vN.onnx + a model card (models/neurokids-lite-vN.json), updates the
     warm-start checkpoint and adds the new version to lib/models.js (unvalidated until you mark it).

Add --final to retrain on every case (no hold-out) once you are happy with the held-out numbers.
The packs contain patient images: keep them out of this public repository.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import math
import random
import re
import sys
import zipfile
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neurokids_model as nm  # noqa: E402
from export_onnx import export  # noqa: E402
from preprocess import postprocess, window_equalise, load_dcm, load_mask  # noqa: E402
from train import augment, generalized_dice_loss  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'models'
SIZE = nm.INPUT_SIZE
HU_GATE = (-30, 50)


# ---------------- loading packs ----------------
def _nii_from_bytes(b):
    return nib.Nifti1Image.from_bytes(__import__('gzip').decompress(b))


def load_pack(path):
    """Return dict(case, ct [z][y][x] float HU, label [z][y][x] uint8, spacing, meta) from a zip or folder."""
    path = Path(path)
    if path.suffix == '.zip':
        z = zipfile.ZipFile(path)
        names = {Path(n).name: n for n in z.namelist()}
        if 'ct.nii.gz' not in names or 'label.nii.gz' not in names:
            return None
        ct, lab = _nii_from_bytes(z.read(names['ct.nii.gz'])), _nii_from_bytes(z.read(names['label.nii.gz']))
        meta = json.loads(z.read(names['training.json'])) if 'training.json' in names else {}
    else:
        if not (path / 'ct.nii.gz').exists() or not (path / 'label.nii.gz').exists():
            return None
        ct, lab = nib.load(path / 'ct.nii.gz'), nib.load(path / 'label.nii.gz')
        meta = json.loads((path / 'training.json').read_text()) if (path / 'training.json').exists() else {}
    if ct.shape != lab.shape:
        raise ValueError(f'{path.name}: CT {ct.shape} and label {lab.shape} differ')
    # NeuroKids writes voxels LPS-ordered (x->L, y->P, z->S); the axial plane the model sees is rows=y, cols=x
    c = np.asarray(ct.dataobj, dtype=np.float32).transpose(2, 1, 0)
    l = (np.asarray(lab.dataobj) > 0).astype(np.uint8).transpose(2, 1, 0)
    case = meta.get('subject_id') or meta.get('record_id') or path.stem
    scan = meta.get('record_id', '')[:8]
    return dict(case=f'{case}', key=f'{case}|{scan}', ct=c, label=l, spacing=[float(s) for s in ct.header.get_zooms()[:3]], meta=meta, file=path.name)


def find_packs(folder):
    out = []
    for p in sorted(Path(folder).expanduser().iterdir()):
        if p.suffix == '.zip' or p.is_dir():
            try:
                pk = load_pack(p)
            except Exception as e:  # noqa: BLE001
                print(f'  skipped {p.name}: {e}')
                continue
            if pk is None:
                print(f'  skipped {p.name}: no ct.nii.gz + label.nii.gz (tick "Include the CT and the edited label" when exporting)')
                continue
            out.append(pk)
    return out


# ---------------- slices ----------------
def prep(hu):
    a = window_equalise(hu).astype(np.float32)
    if a.shape != (SIZE, SIZE):
        a = np.round(cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR))
    return a / 255.0


def prep_label(m):
    if m.shape != (SIZE, SIZE):
        m = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    return m.astype(np.float32)


def case_slices(pk, neg_ratio, rng, skip_gaps=True):
    """All slices with ventricle in the label, plus some without (inside the head) so the model learns to say no.

    When the label was edited by hand, slices lying between edited slices that were not edited themselves are
    left out (they are probably not fully corrected yet), as are the 3 slices just beyond the edited range,
    which are not used as negatives either."""
    nz = pk['label'].shape[0]
    edited = sorted(pk['meta'].get('label', {}).get('edited_slices', []) or [])
    skip = set()
    if skip_gaps and edited:
        skip = {z for z in range(edited[0], edited[-1] + 1) if z not in edited}
        skip |= {z for z in range(max(0, edited[0] - 3), edited[0])} | {z for z in range(edited[-1] + 1, min(nz, edited[-1] + 4))}
        skip -= {z for z in skip if pk['label'][z].any() and z not in range(edited[0], edited[-1] + 1)}
        pk['skipped'] = sorted(skip)
    pos = [z for z in range(nz) if pk['label'][z].any() and z not in skip]
    head = [z for z in range(pk['ct'].shape[0]) if (pk['ct'][z] > -200).mean() > 0.05 and z not in pos and z not in skip]
    rng.shuffle(head)
    neg = head[:int(math.ceil(neg_ratio * len(pos)))] if pos else head[:4]
    return sorted(pos + neg)


def sample_slices():
    """The 4 public sample slices from fast-radiology/hydrocephalus (MIT), as in the first pipeline-test model."""
    xs, ys = [], []
    for f in sorted((ROOT / 'samples' / 'ct').glob('*.dcm')):
        xs.append(prep(load_dcm(f)))
        ys.append(prep_label(load_mask(ROOT / 'samples' / 'label' / f.name)))
    return xs, ys


# ---------------- evaluation ----------------
@torch.no_grad()
def predict_case(model, ct, dev, bs=4):
    nz, ny, nx = ct.shape
    out = np.zeros(ct.shape, np.uint8)
    for z0 in range(0, nz, bs):
        x = torch.tensor(np.stack([prep(ct[z]) for z in range(z0, min(nz, z0 + bs))]))[:, None].to(dev)
        p = model(x).cpu().numpy()[:, 0]
        for j, pz in enumerate(p):
            if pz.shape != (ny, nx):
                pz = cv2.resize(pz, (nx, ny), interpolation=cv2.INTER_LINEAR)
            out[z0 + j] = pz > 0.5
    out = postprocess(out)
    return out & ((ct >= HU_GATE[0]) & (ct <= HU_GATE[1]))   # same CSF-density gate as the browser (lib/hydro.js)


def score(pred, lab, spacing):
    inter, s = int((pred & lab).sum()), int(pred.sum() + lab.sum())
    vox = spacing[0] * spacing[1] * spacing[2] / 1000
    return dict(dice=round(2 * inter / s, 4) if s else 1.0, vol_pred_ml=round(float(pred.sum()) * vox, 2), vol_label_ml=round(float(lab.sum()) * vox, 2),
                vol_err_ml=round((float(pred.sum()) - float(lab.sum())) * vox, 2))


def load_model(arch, ckpt, dev):
    net = nm.build(arch, pretrained=(arch == 'resnet34_sa' and not ckpt))
    if ckpt and Path(ckpt).exists():
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        if ck.get('arch', arch) != arch:
            raise SystemExit(f'{ckpt} is a {ck.get("arch")} checkpoint, not {arch}')
        net.load_state_dict(ck['state_dict'])
    return net.to(dev), nm.BrowserWrapper(net).to(dev)


# ---------------- registry ----------------
def next_version(arch):
    vs = [int(m.group(1)) for p in MODELS.glob(f'neurokids-{arch}-v*.json') if (m := re.search(r'-v(\d+)\.json$', p.name))]
    return max(vs, default=0) + 1


def register(entry):
    """Insert the new model at the top of lib/models.js (between the NEUROKIDS-MODELS markers)."""
    js = (ROOT / 'lib' / 'models.js').read_text()
    item = '  ' + json.dumps(entry, ensure_ascii=False) + ',\n'
    if '// NEUROKIDS-MODELS-START' not in js:
        js = js.replace('export const MODELS = [\n', 'export const MODELS = [\n  // NEUROKIDS-MODELS-START (train_from_packs.py adds new versions here)\n', 1)
    js = js.replace('  // NEUROKIDS-MODELS-START (train_from_packs.py adds new versions here)\n', '  // NEUROKIDS-MODELS-START (train_from_packs.py adds new versions here)\n' + item, 1)
    (ROOT / 'lib' / 'models.js').write_text(js)


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--packs', required=True, help='folder of training-pack zips or unzipped folders (keep it private)')
    ap.add_argument('--arch', default='lite', choices=['lite', 'resnet34_sa'], help='lite runs on a laptop CPU; resnet34_sa is the paper model (GPU)')
    ap.add_argument('--init', default='', help='checkpoint to start from (default: models/neurokids-<arch>.pth when it exists)')
    ap.add_argument('--holdout', type=float, default=0.2, help='fraction of cases held out for scoring (at least 1 once there are 3 cases)')
    ap.add_argument('--final', action='store_true', help='train on every case, no hold-out (after the held-out scores look good)')
    ap.add_argument('--no-samples', action='store_true', help='leave out the 4 public sample slices')
    ap.add_argument('--edited-weight', type=float, default=6.0, help='how much more often hand-edited slices are sampled')
    ap.add_argument('--ce-weight', type=float, default=0.5, help='weight of the cross-entropy term added to the generalised Dice loss')
    ap.add_argument('--keep-gaps', action='store_true', help='also train on unedited slices between hand-edited ones')
    ap.add_argument('--check', default='', help='folder of unlabelled NIfTI scans to report predicted volumes on (sanity check)')
    ap.add_argument('--neg-ratio', type=float, default=0.3, help='slices without ventricle per slice with ventricle')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--steps-per-epoch', type=int, default=0, help='0 = one pass over the training slices')
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out-dir', default=str(MODELS), help='where the ONNX, checkpoint and model card go')
    ap.add_argument('--no-register', action='store_true', help='do not touch lib/models.js or the warm-start checkpoint (dry run)')
    ap.add_argument('--fp16', action='store_true')
    ap.add_argument('--from-ckpt', default='', help='skip training: score, export and register an already-trained checkpoint (e.g. after an interrupted run)')
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    warm = Path(a.init) if a.init else MODELS / f'neurokids-{a.arch}.pth'

    print(f'Loading training packs from {a.packs}')
    packs = find_packs(a.packs)
    if not packs:
        raise SystemExit('No training packs found. Export them from the tool with "Include the CT and the edited label" ticked.')
    cases = sorted({p['case'] for p in packs})
    print(f'  {len(packs)} scan(s) from {len(cases)} case(s): {", ".join(cases)}')

    # split by case, deterministic: the same case always lands on the same side
    val_cases = set()
    if not a.final and len(cases) >= 3:
        k = max(1, round(a.holdout * len(cases)))
        val_cases = set(sorted(cases, key=lambda c: hashlib.sha256(f'{a.seed}{c}'.encode()).hexdigest())[:k])
    tr_p, va_p = [p for p in packs if p['case'] not in val_cases], [p for p in packs if p['case'] in val_cases]
    print(f'  training on {len(tr_p)} scan(s); held out for scoring: {", ".join(sorted(val_cases)) or "none (fewer than 3 cases, or --final)"}')

    xs, ys, ws, per_case = [], [], [], {}
    for p in tr_p:
        zs = case_slices(p, a.neg_ratio, rng, not a.keep_gaps)
        per_case[p['key']] = len(zs)
        if p.get('skipped'):
            print(f"  {p['case']}: left out slices {[z + 1 for z in p['skipped']]} (unedited slices inside or just beyond the hand-edited range)")
        edited = set(p['meta'].get('label', {}).get('edited_slices', []) or [])
        amax = max(1, int(p['label'].sum((1, 2)).max()))
        for z in zs:
            xs.append(prep(p['ct'][z])); ys.append(prep_label(p['label'][z]))
            area = int(p['label'][z].sum())
            # hand-corrected slices teach the most; small ventricles are rarer and easy to drown out
            ws.append(a.edited_weight if z in edited else 3.0 if 0 < area < 0.2 * amax else 1.0)
    if not a.no_samples:
        sx, sy = sample_slices(); xs += sx; ys += sy; ws += [1.0] * len(sx); per_case['public-sample-slices'] = len(sx)
    X, Y = torch.tensor(np.stack(xs))[:, None], torch.tensor(np.stack(ys))[:, None]
    W = torch.tensor(ws, dtype=torch.float)
    print(f'  {len(X)} training slices ({int(sum(y.any() for y in ys))} with ventricle)')

    net, model = load_model(a.arch, str(warm) if warm.exists() else '', dev)
    print(f'  starting from {"checkpoint " + warm.name if warm.exists() else "scratch" if a.arch == "lite" else "ImageNet ResNet-34"} on {dev}')

    # previous model on the held-out cases, for comparison
    before = {}
    if va_p and warm.exists():
        model.eval()
        before = {p['key']: score(predict_case(model, p['ct'], dev), p['label'], p['spacing']) for p in va_p}

    if a.from_ckpt:
        net.load_state_dict(torch.load(a.from_ckpt, map_location='cpu', weights_only=False)['state_dict']); a.epochs = 0
        print(f'  using the trained weights in {a.from_ckpt} (no training)')
    steps = a.steps_per_epoch or max(1, math.ceil(len(X) / a.bs))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, a.epochs * steps), pct_start=0.3)
    for ep in range(a.epochs):
        net.train(); tot = 0.0
        for _ in range(steps):
            idx = torch.multinomial(W, min(a.bs, len(X)), replacement=True)
            x, y = augment(X[idx], Y[idx])
            x, y = x.to(dev), y.to(dev)
            logits = net((x.repeat(1, 3, 1, 1) - model.mean) / model.std)
            # generalised Dice (as in the paper) + weighted cross-entropy, so small ventricles on low slices still count
            loss = generalized_dice_loss(logits, y) + a.ce_weight * F.cross_entropy(logits, y[:, 0].long(), weight=torch.tensor([1.0, 3.0], device=dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        print(f'  epoch {ep + 1}/{a.epochs}  loss {tot / steps:.4f}', flush=True)

    model.eval()
    after = {p['key']: score(predict_case(model, p['ct'], dev), p['label'], p['spacing']) for p in va_p}
    fit = {p['key']: score(predict_case(model, p['ct'], dev), p['label'], p['spacing']) for p in tr_p[:3]}
    mean = lambda d: round(float(np.mean([v['dice'] for v in d.values()])), 4) if d else None  # noqa: E731

    sanity = {}
    if a.check:
        for f in sorted(Path(a.check).expanduser().glob('*.nii*')):
            im = nib.load(f)
            arr = np.asarray(im.dataobj, dtype=np.float32)
            ax = nib.aff2axcodes(im.affine)
            # reorient to the tool's convention: axes (z=S, y=P, x=L)
            order = [ax.index(c) if c in ax else ax.index({'L': 'R', 'P': 'A', 'S': 'I'}[c]) for c in 'SPL']
            arr = arr.transpose(order)
            for k, c in enumerate('SPL'):
                if c not in ax:
                    arr = arr[::-1] if k == 0 else arr[:, ::-1] if k == 1 else arr[:, :, ::-1]
            zooms = [im.header.get_zooms()[i] for i in order][::-1]
            pred = predict_case(model, np.ascontiguousarray(arr), dev)
            sanity[f.name] = round(float(pred.sum()) * float(zooms[0]) * float(zooms[1]) * float(zooms[2]) / 1000, 1)
        print('  sanity check volumes (unlabelled scans):', sanity)

    ver = next_version(a.arch)
    name = f'NeuroKids {a.arch} v{ver}'
    stem = out_dir / f'neurokids-{a.arch}-v{ver}'
    ck = {'arch': a.arch, 'state_dict': {k: v.cpu() for k, v in net.state_dict().items()}, 'args': vars(a), 'version': ver}
    torch.save(ck, f'{stem}.pth')
    card = {
        'name': name, 'version': ver, 'arch': a.arch, 'created': dt.date.today().isoformat(), 'parent': warm.name if warm.exists() else None,
        'training_cases': sorted({p['case'] for p in tr_p}), 'training_scans': len(tr_p), 'training_slices': len(X), 'slices_per_scan': per_case,
        'heldout_cases': sorted(val_cases), 'heldout_dice_mean': mean(after), 'heldout_dice_previous_model': mean(before),
        'heldout': after, 'heldout_previous_model': before, 'training_fit': fit, 'sanity_check_ml': sanity,
        'left_out_slices': {p['case']: [z + 1 for z in p.get('skipped', [])] for p in tr_p if p.get('skipped')},
        'validated': False, 'final': a.final,
        'note': ('Held-out Dice compares the model with hand-edited labels on cases it never saw in training.' if va_p else
                 'No held-out cases yet (fewer than 3, or --final): the numbers below are training fit only and say nothing about new patients.'),
        'privacy': 'Trained on de-identified CT slices; the training packs are not distributed with the weights.',
    }
    (Path(f'{stem}.json')).write_text(json.dumps(card, indent=2, default=float))
    export(ck, f'{stem}.onnx', a.fp16, name, extra_meta={'version': ver, 'heldout_dice_mean': card['heldout_dice_mean'], 'training_cases': len(card['training_cases'])})

    print('\nResult')
    for k, v in after.items():
        b = before.get(k)
        print(f'  held-out {k}: Dice {v["dice"]:.3f}' + (f' (previous {b["dice"]:.3f})' if b else '') + f', volume {v["vol_pred_ml"]} vs {v["vol_label_ml"]} mL')
    for k, v in fit.items():
        print(f'  training fit {k}: Dice {v["dice"]:.3f}, volume {v["vol_pred_ml"]} vs {v["vol_label_ml"]} mL')
    print(f'  wrote {stem}.onnx, {stem}.json, {stem}.pth')

    if not a.no_register:
        torch.save(ck, warm if not a.init else MODELS / f'neurokids-{a.arch}.pth')   # next run starts here
        hd = card['heldout_dice_mean']
        register({'id': f'{a.arch}-v{ver}', 'name': f'{name} ({len(card["training_cases"])} case{"s" if len(card["training_cases"]) != 1 else ""}' + (f', held-out Dice {hd:.2f})' if hd is not None else ', not yet scored on held-out cases)'),
                  'url': f'models/{stem.name}.onnx', 'card': f'models/{stem.name}.json', 'validated': False,
                  'note': f'Retrained on {len(card["training_cases"])} hand-corrected case(s) ({card["training_slices"]} slices) on {card["created"]}. ' +
                          (f'Mean Dice on {len(val_cases)} held-out case(s): {hd:.2f}. ' if hd is not None else 'No held-out cases yet, so accuracy on new patients is unknown. ') +
                          'Check the masks slice by slice; set validated: true in lib/models.js only after your own validation.'})
        print('  added to lib/models.js (validated: false) and updated the warm-start checkpoint')
    print('\nNext: open the tool locally (python3 -m http.server), pick the new model, check it on a few scans, then commit and push.')


if __name__ == '__main__':
    main()
