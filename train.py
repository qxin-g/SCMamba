import os, random, argparse, yaml
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets.imagefolder import ImageFolderDataset
from models.scmamba import SCMamba
from utils.metrics import accuracy, macro_prf

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default=None)
    p.add_argument('--data-root', type=str, default='./data')
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--num-classes', type=int, default=None)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)

    # model hparams
    p.add_argument('--patch-size', type=int, default=16)
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--n-total-layers', type=int, default=12)
    p.add_argument('--bifpn-channels', type=int, default=512)
    p.add_argument('--vit-embed-dim', type=int, default=512)
    p.add_argument('--num-heads', type=int, default=8)
    p.add_argument('--drop-rate', type=float, default=0.1)
    p.add_argument('--dropblock-block-size', type=int, default=7)
    p.add_argument('--dropblock-drop-prob', type=float, default=0.1)

    # tricks
    p.add_argument('--use-amp', action='store_true')
    p.add_argument('--mixup', action='store_true')
    p.add_argument('--cutmix', action='store_true')
    return p.parse_args()

def load_config(args):
    if args.config and os.path.isfile(args.config):
        with open(args.config, 'r') as f:
            cfg = yaml.safe_load(f)
        for k, v in cfg.items():
            if hasattr(args, k):
                setattr(args, k, v)
    return args

def main():
    args = load_config(parse_args())
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # transforms
    tf_train = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    # datasets
    train_set = ImageFolderDataset(os.path.join(args.data_root, 'train'), tf_train)
    val_set   = ImageFolderDataset(os.path.join(args.data_root, 'val'), tf_val)

    num_classes = args.num_classes or len(train_set.class_to_idx)

    # loaders
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # model
    model = SCMamba(
        num_classes=num_classes,
        in_channels=3,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_total_layers=args.n_total_layers,
        bifpn_channels=args.bifpn_channels,
        vit_embed_dim=args.vit_embed_dim,
        num_heads=args.num_heads,
        drop_rate=args.drop_rate,
        dropblock_block_size=args.dropblock_block_size,
        dropblock_drop_prob=args.dropblock_drop_prob
    ).to(device)

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # opt/loss/sched
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    best_acc = 0.0
    os.makedirs('checkpoints', exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, ncols=100, desc=f"Epoch {epoch}/{args.epochs}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.use_amp):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running += loss.item()
            pbar.set_postfix(loss=running / (pbar.n + 1))

        scheduler.step()

        # eval
        model.eval()
        preds_all, labels_all = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                logits = model(imgs)
                preds = logits.argmax(1).cpu().numpy()
                preds_all.extend(preds)
                labels_all.extend(labels.numpy())
        preds_all = np.array(preds_all); labels_all = np.array(labels_all)
        acc = accuracy(preds_all, labels_all)
        p, r, f = macro_prf(preds_all, labels_all)

        print(f"[Val] Acc: {acc*100:.2f}%  P:{p:.4f} R:{r:.4f} F1:{f:.4f}")

        if acc > best_acc:
            best_acc = acc
            path = f'checkpoints/best_epoch{epoch}_acc{best_acc*100:.2f}.pth'
            torch.save(model.state_dict(), path)
            print("  -> saved:", path)

    print("Training done. Best Acc = {:.2f}%".format(best_acc*100))

if __name__ == "__main__":
    main()
