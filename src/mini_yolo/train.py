import torch
import time
from torch.utils.data import DataLoader
from torch.optim import AdamW
from pathlib import Path
import argparse

from src.mini_yolo.data import CarDataset, encode, decode, encode_batch, decode_batch, collate_fn
from src.mini_yolo.model import MiniYOLO
from src.mini_yolo.loss import yolo_loss

def parse_args():
    p = argparse.ArgumentParser(description="Trening mini-YOLO")
    p.add_argument("--name")
    p.add_argument("--data", default="data/yolo/data.yaml", help="path to data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--S", type=int, default=8, help="rozmiar siatki")
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    return p.parse_args()

def main():
    args = parse_args()
    # siatka wynika z architektury (5 warstw ze stride 2 => 32x mniejsza mapa)
    assert args.S == args.imgsz // 32, f"--S musi być równe imgsz // 32 = {args.imgsz // 32}"
    print(f"Using {args.device} device")
    generator = torch.Generator().manual_seed(0)
    dataloader = DataLoader(CarDataset(args.data, 'train', imgsz=args.imgsz), args.batch, shuffle=True, generator=generator, collate_fn=collate_fn, drop_last=True)
    dataloader_val = DataLoader(CarDataset(args.data, 'val', imgsz=args.imgsz), args.batch, collate_fn=collate_fn)

    model = MiniYOLO().to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    logs = {}

    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        model.train()

        loss_sum_train = 0
        n_train = 0

        loss_sum_val = 0
        n_val = 0

        n_batches = len(dataloader)

        for i, (X, Y) in enumerate(dataloader):
            filled = (i + 1) * 40 // n_batches   # pasek o stałej szerokości 30 znaków
            print(f"\r{'*' * filled + '-' * (40 - filled)}   {i * args.batch}/{n_batches * args.batch}", end='', flush=True)
            optimizer.zero_grad()
            X = X.to(args.device)
            n_train += len(Y)
            target = encode_batch(Y, S=args.S).to(args.device)
            pred = model(X)

            loss = yolo_loss(pred, target)
            loss_sum_train += loss.item() * len(Y)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            model.eval()
            for X, Y in dataloader_val:
                X = X.to(args.device)
                n_val += len(Y)
                target = encode_batch(Y, S=args.S).to(args.device)
                pred = model(X)

                loss = yolo_loss(pred, target)
                loss_sum_val += loss.item() * len(Y)

        loss_train = loss_sum_train / n_train
        loss_val = loss_sum_val / n_val
        logs[f'epoch {epoch}'] = {"Loss train": loss_train, "Loss val": loss_val}
        print(f"\r\033[Kepoch {epoch}/{args.epochs - 1}     loss train: {loss_train:.5f}     loss val: {loss_val:.5f}     time: {(time.perf_counter() - t0):.2f}s")
    return logs




    

if __name__ == "__main__":
    main()