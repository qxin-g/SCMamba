import argparse
import torch
from ptflops import get_model_complexity_info
from models.scmamba import SCMamba

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img-size', type=int, default=256)
    ap.add_argument('--num-classes', type=int, default=1000)
    args = ap.parse_args()

    model = SCMamba(num_classes=args.num_classes)
    model.eval()

    with torch.no_grad():
        macs, params = get_model_complexity_info(
            model, (3, args.img_size, args.img_size),
            as_strings=True, print_per_layer_stat=False, verbose=False
        )
    print(f"Input: 3x{args.img_size}x{args.img_size}")
    print(f"Params: {params}")
    print(f"MACs:   {macs}   (FLOPs ≈ 2×MACs for conv/linear)")
    print("Note: ptflops reports MACs; many papers report FLOPs ~ 2*MACs.")

if __name__ == "__main__":
    main()
