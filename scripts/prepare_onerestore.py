"""Package official pretrained OneRestore weights once for detector experiments."""
from pathlib import Path
import sys

# Allow both direct script execution and python -m scripts.<command>.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os
import torch
from src.utils import PROJECT_ROOT


class FrameRestoration(torch.nn.Module):
    def __init__(self, embedder, restorer):
        super().__init__()
        self.embedder = embedder
        self.restorer = restorer
        self.register_buffer("scenes", embedder.mlp(embedder.embedder(embedder.train_type)).detach())

    def forward(self, frame, thumbnail):
        features = self.embedder.contrast_loss_forward(thumbnail)
        index = self.embedder.classifier(features, self.scenes).argmax(dim=1)
        return self.restorer(frame, self.scenes.index_select(0, index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Official OneRestore checkout with its ckpts and embeddings")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "pretrained_weights/onerestore.pt")
    args = parser.parse_args()
    output = args.output.resolve()
    checkout = args.checkout.resolve()
    # Upstream imports utils by name and resolves word embeddings from its working directory.
    project = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != project]
    os.chdir(checkout)
    sys.path.insert(0, str(checkout))
    from utils.utils import load_embedder_ckpt, load_restore_ckpt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embedder = load_embedder_ckpt(device, True, "ckpts/embedder_model.tar").eval()
    restorer = load_restore_ckpt(device, True, "ckpts/onerestore_cdd-11.tar").eval()
    with torch.no_grad():
        model = FrameRestoration(embedder, restorer).eval()
        thumbnail = torch.rand(1, 3, 224, 224, device=device)
        frame = torch.rand(1, 3, 64, 96, device=device)
        traced = torch.jit.trace(model, (frame, thumbnail), check_trace=False)
        for h, w in [(64, 96), (96, 128)]:
            frame = torch.rand(1, 3, h, w, device=device)
            thumbnail = torch.rand_like(thumbnail)
            embedding, _, _ = embedder(thumbnail, "image_encoder")
            torch.testing.assert_close(traced(frame, thumbnail), restorer(frame, embedding))
    output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output))
    print(f"Saved OneRestore to {output}")


if __name__ == "__main__":
    main()
