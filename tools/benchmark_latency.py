import argparse, time, torch
from models.scmamba import SCMamba

def main()
    ap = argparse.ArgumentParser()
    ap.add_argument('--img-size', type=int, default=256)
    ap.add_argument('--num-classes', type=int, default=1000)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--warmup', type=int, default=30)
    ap.add_argument('--iters', type=int, default=200)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = SCMamba(num_classes=args.num_classes).to(device).eval()

    x = torch.randn(args.batch, 3, args.img_size, args.img_size, device=device)

    # warmup
    with torch.no_grad()
        for _ in range(args.warmup)
            _ = model(x)

    # timing
    torch.cuda.synchronize() if device.type == 'cuda' else None
    t0 = time.time()
    with torch.no_grad()
        for _ in range(args.iters)
            _ = model(x)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    t1 = time.time()

    avg_ms = (t1 - t0)  1000.0  args.iters
    print(fLatency {avg_ms.3f} ms  batch={args.batch}  (per image ≈ {avg_msargs.batch.3f} ms) on {device})

if __name__ == __main__
    main()
