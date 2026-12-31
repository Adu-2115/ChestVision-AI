"""
Config-driven, reproducible training for ChestVision models.

One script replaces train.py / train_mobilenet.py. Every run writes to
runs/<run-name>/ : config.json, metrics.jsonl, best.pth, calibrated.pth,
training_history.png, summary.json.  The TEST split is never touched here:
model selection uses val only; run src/evaluate.py on test once at the end.

Examples (repo root, torch_gpu env active):
  # baseline re-run on the patient-level split, 25% of train patients, 8 epochs
  python -m src.train_exp --run-name a0_baseline --train-frac 0.25 --epochs 8
  # does age/sex help?  (image only)
  python -m src.train_exp --run-name a1_image_only --demo none --train-frac 0.25 --epochs 8
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval_metrics import safe_auc, ece_binary                      # noqa: E402
from src.exp_data import LABEL_SETS, hard_labels, make_loader          # noqa: E402
from src.splits import load_split_df                                   # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(name, num_classes):
    if name == 'efficientnet':
        from src.models.densenet import get_model
    elif name == 'mobilenet':
        from src.models.mobilenet import get_model
    else:
        raise ValueError(name)
    return get_model(num_classes=num_classes)


def pos_weights(train_df, cols, device, cap):
    y = hard_labels(train_df, cols)
    pos = y.sum(0)
    neg = len(y) - pos
    w = np.minimum(neg / np.maximum(pos, 1.0), cap)
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def collect_logits(model, loader, device, use_amp):
    model.eval()
    logits, labels = [], []
    for images, y, demo in loader:
        images, demo = images.to(device), demo.to(device)
        with torch.autocast(device_type='cuda', enabled=use_amp):
            out = model(images, demo)
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def mean_auc(logits, labels):
    p = 1.0 / (1.0 + np.exp(-logits))
    aucs = [safe_auc(labels[:, j], p[:, j]) for j in range(labels.shape[1])]
    return float(np.nanmean(aucs)), aucs


def fit_temperature(logits, labels):
    """Grid-search a single global temperature minimising BCE on val logits.
    (The legacy LBFGS call used lr=0.01 for 50 iterations, which may stop short
    of the optimum; a grid search is deterministic and cheap.)"""
    z, y = logits.astype(np.float64), labels.astype(np.float64)

    def bce(T):
        s = z / T
        return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))

    grid = np.linspace(0.5, 3.0, 251)
    return float(grid[int(np.argmin([bce(T) for T in grid]))])


def mean_ece(logits, labels, T=1.0):
    p = 1.0 / (1.0 + np.exp(-logits / T))
    return float(np.mean([ece_binary(labels[:, j], p[:, j]) for j in range(labels.shape[1])]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--model', choices=['efficientnet', 'mobilenet'], default='efficientnet')
    ap.add_argument('--labels', choices=list(LABEL_SETS), default='five')
    ap.add_argument('--img-size', type=int, default=224)
    ap.add_argument('--demo', choices=['full', 'none', 'dropout'], default='full')
    ap.add_argument('--demo-dropout', type=float, default=0.25)
    ap.add_argument('--label-policy', choices=['ones_zeros', 'smooth'], default='ones_zeros')
    ap.add_argument('--clahe', choices=['orig', 'fixed'], default='orig',
                    help="orig = p=0.5 in train (original behaviour); fixed = p=1.0 like val/inference")
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--freeze-epochs', type=int, default=2)
    ap.add_argument('--patience', type=int, default=4, help='early stop after N epochs without val-AUC gain')
    ap.add_argument('--max-pos-weight', type=float, default=30.0)
    ap.add_argument('--train-frac', type=float, default=1.0,
                    help='use this fraction of TRAIN PATIENTS (fast ablations)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--dataset-root', default=r'D:\Datasets\CheXpert-v1.0-small')
    ap.add_argument('--splits-dir', default='splits')
    ap.add_argument('--out-dir', default='runs')
    ap.add_argument('--limit', type=int, default=0, help='debug: use only N train images')
    ap.add_argument('--resume', action='store_true',
                    help='continue an interrupted run from runs/<name>/last.pth (or, if absent, from best.pth weights)')
    args = ap.parse_args()

    set_seed(args.seed)
    cols = LABEL_SETS[args.labels]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    train_df = load_split_df(args.dataset_root, 'train', args.splits_dir)
    val_df = load_split_df(args.dataset_root, 'val', args.splits_dir)
    if args.train_frac < 1.0:
        pats = train_df['patient_id'].drop_duplicates().sample(frac=args.train_frac, random_state=args.seed)
        train_df = train_df[train_df['patient_id'].isin(set(pats))]
    if args.limit:
        train_df = train_df.sample(n=min(args.limit, len(train_df)), random_state=args.seed)
        val_df = val_df.sample(n=min(args.limit, len(val_df)), random_state=args.seed)
    print(f'device={device} train_images={len(train_df)} val_images={len(val_df)} classes={len(cols)}')

    common = dict(img_size=args.img_size, clahe=args.clahe)
    train_loader, _ = make_loader(train_df, cols, args.dataset_root, args.batch_size, True, args.num_workers,
                                  train=True, label_policy=args.label_policy, demo_mode=args.demo,
                                  demo_dropout=args.demo_dropout, **common)
    # Validation always: hard labels, real demographics (or zeros for the image-only run)
    val_demo = 'none' if args.demo == 'none' else 'full'
    val_loader, _ = make_loader(val_df, cols, args.dataset_root, args.batch_size, False, args.num_workers,
                                train=False, label_policy='ones_zeros', demo_mode=val_demo, **common)

    model = build_model(args.model, len(cols)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights(train_df, cols, device, args.max_pos_weight))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_auc, best_epoch, bad = -1.0, 0, 0
    history = {'train_loss': [], 'val_auc': []}
    t_start = time.time()
    start_epoch = 1

    last_path = os.path.join(run_dir, 'last.pth')
    best_path = os.path.join(run_dir, 'best.pth')
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        best_auc, best_epoch, bad = ck['best_auc'], ck['best_epoch'], ck['bad']
        history = ck['history']
        start_epoch = ck['epoch'] + 1
        print(f'resumed from last.pth: continuing at epoch {start_epoch} (best so far {best_auc:.4f} at epoch {best_epoch})')
    elif args.resume and os.path.exists(best_path):
        # Fallback for a run that crashed before last.pth existed: weights only. Adam moments restart from zero;
        # the cosine schedule is advanced to the right epoch. Disclose this in the write-up.
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        best_auc, best_epoch = ck['val_auc'], ck['epoch']
        start_epoch = best_epoch + 1
        for _ in range(best_epoch):
            scheduler.step()
        mfile = os.path.join(run_dir, 'metrics.jsonl')
        if os.path.exists(mfile):
            recs = [json.loads(l) for l in open(mfile) if l.strip()]
            history = {'train_loss': [r['train_loss'] for r in recs if r['epoch'] <= best_epoch],
                       'val_auc': [r['val_mean_auc'] for r in recs if r['epoch'] <= best_epoch]}
            bad = len([r for r in recs if r['epoch'] > best_epoch])
        print(f'resumed from best.pth weights (optimizer state lost): continuing at epoch {start_epoch}, '
              f'best {best_auc:.4f} at epoch {best_epoch}, bad={bad}')

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        frozen = epoch <= args.freeze_epochs
        for p in model.backbone.parameters():
            p.requires_grad = not frozen

        model.train()
        total = 0.0
        for images, y, demo in train_loader:
            images, y, demo = images.to(device), y.to(device), demo.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', enabled=use_amp):
                loss = criterion(model(images, demo), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
        scheduler.step()

        logits, labels = collect_logits(model, val_loader, device, use_amp)
        v_auc, aucs = mean_auc(logits, labels)
        train_loss = total / len(train_loader)
        history['train_loss'].append(train_loss)
        history['val_auc'].append(v_auc)

        rec = {'epoch': epoch, 'train_loss': train_loss, 'val_mean_auc': v_auc,
               'val_auc': dict(zip(cols, aucs)), 'backbone_frozen': frozen,
               'seconds': round(time.time() - t0, 1)}
        with open(os.path.join(run_dir, 'metrics.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(f"epoch {epoch:02d}  loss={train_loss:.4f}  val_auc={v_auc:.4f}  ({rec['seconds']}s)")

        if v_auc > best_auc + 1e-4:
            best_auc, best_epoch, bad = v_auc, epoch, 0
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'val_auc': v_auc,
                        'disease_cols': cols, 'model_type': args.model, 'config': vars(args),
                        'inputs': ['image'] if args.demo == 'none' else ['image', 'age', 'sex']},
                       os.path.join(run_dir, 'best.pth'))
        elif not frozen:
            bad += 1
            if bad >= args.patience:
                print(f'early stop: no val-AUC gain for {args.patience} epochs')
                break

        # full training state so a crash costs at most one epoch (atomic write)
        tmp = last_path + '.tmp'
        torch.save({'model_state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                    'epoch': epoch, 'best_auc': best_auc, 'best_epoch': best_epoch, 'bad': bad,
                    'history': history}, tmp)
        os.replace(tmp, last_path)

    # ── Calibrate on VAL using the best checkpoint ───────────────────────────
    ckpt = torch.load(os.path.join(run_dir, 'best.pth'), map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    logits, labels = collect_logits(model, val_loader, device, use_amp)
    T = fit_temperature(logits, labels)
    ece_before, ece_after = mean_ece(logits, labels, 1.0), mean_ece(logits, labels, T)
    with torch.no_grad():
        model.temperature.fill_(T)
    torch.save({**ckpt, 'model_state_dict': model.state_dict(), 'temperature': T},
               os.path.join(run_dir, 'calibrated.pth'))

    _, final_aucs = mean_auc(logits, labels)
    summary = {'run': args.run_name, 'best_epoch': best_epoch, 'best_val_mean_auc': best_auc,
               'val_auc_per_class': dict(zip(cols, final_aucs)), 'temperature': T,
               'val_ece_before': ece_before, 'val_ece_after': ece_after,
               'minutes': round((time.time() - t_start) / 60, 1)}
    with open(os.path.join(run_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(history['train_loss']); ax[0].set_title('Train loss'); ax[0].set_xlabel('Epoch')
        ax[1].plot(history['val_auc']); ax[1].set_title('Val mean AUC'); ax[1].set_xlabel('Epoch')
        fig.tight_layout(); fig.savefig(os.path.join(run_dir, 'training_history.png'), dpi=100)
    except Exception as e:  # plotting must never kill a finished run
        print('plot skipped:', e)


if __name__ == '__main__':
    main()
